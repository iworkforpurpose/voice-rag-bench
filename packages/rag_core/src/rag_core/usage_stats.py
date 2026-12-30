"""Privacy-preserving unique talked-user telemetry shared across voice runtimes."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import logging
import queue
import re
import threading
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

from rag_core.upstash_http import KeepAliveJsonClient

if TYPE_CHECKING:
    from rag_core.config import Settings

logger = logging.getLogger(__name__)

DEFAULT_TALKED_USERS_KEY = "vrb:stats:talked_users"
_USER_HASH_RE = re.compile(r"^[0-9a-f]{16,64}$", re.IGNORECASE)
_WRITE_QUEUE_MAXSIZE = 64
_LOCAL_SEEN_MAX = 4096


def compute_anonymous_user_hash(identifier: str, *, secret: str) -> str:
    """Compute a 24-char HMAC-SHA256 hex token without storing raw identifiers."""
    cleaned_id = identifier.strip()
    cleaned_secret = secret.strip()
    if not cleaned_id:
        raise ValueError("identifier must not be empty")
    if not cleaned_secret:
        raise ValueError("secret must not be empty")
    return hmac.new(
        cleaned_secret.encode("utf-8"),
        cleaned_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:24]


def extract_user_hash_from_metadata(
    metadata: str | None,
    *,
    fallback_identity: str = "",
    secret: str = "",
) -> str | None:
    """Extract a validated user_hash from participant metadata or hash fallback_identity."""
    if metadata and metadata.strip():
        try:
            parsed = json.loads(metadata)
            if isinstance(parsed, Mapping):
                raw_hash = parsed.get("user_hash")
                if isinstance(raw_hash, str):
                    candidate = raw_hash.strip().lower()
                    if _USER_HASH_RE.match(candidate):
                        return candidate
        except Exception:
            logger.debug("Ignoring malformed participant metadata JSON", exc_info=True)

    cleaned_fallback = fallback_identity.strip()
    cleaned_secret = secret.strip()
    if cleaned_fallback and cleaned_secret:
        return compute_anonymous_user_hash(cleaned_fallback, secret=cleaned_secret)
    return None


class UsageStatsBackend(Protocol):
    """Backend interface for recording unique callers who spoke with the agent."""

    def add_talked_user(self, user_hash: str) -> None: ...

    def flush(self, timeout_s: float = 2.0) -> bool: ...

    def close(self) -> None: ...


class UpstashUsageStatsBackend:
    """Non-blocking Upstash Redis REST backend using atomic SADD for unique callers."""

    def __init__(
        self,
        *,
        rest_url: str,
        rest_token: str,
        key: str = DEFAULT_TALKED_USERS_KEY,
        write_timeout_s: float = 3.0,
        async_writes: bool = True,
    ) -> None:
        cleaned_url = rest_url.strip().rstrip("/")
        cleaned_token = rest_token.strip()
        cleaned_key = key.strip()
        if not cleaned_url or not cleaned_token:
            raise ValueError("Upstash REST URL and token must not be empty")
        if not cleaned_key:
            raise ValueError("Redis key must not be empty")
        if write_timeout_s <= 0:
            raise ValueError("write_timeout_s must be positive")

        self._key = cleaned_key
        self._write_timeout_s = float(write_timeout_s)
        self._async_writes = async_writes
        self._client = KeepAliveJsonClient(
            rest_url=cleaned_url, rest_token=cleaned_token
        )
        self._state_lock = threading.Lock()
        self._write_queue: queue.Queue[str | None] = queue.Queue(
            maxsize=_WRITE_QUEUE_MAXSIZE
        )
        self._worker: threading.Thread | None = None
        self._closed = False

    def warmup(self, timeout_s: float = 2.0) -> bool:
        """Pre-establish TLS keep-alive socket during worker prewarm."""
        try:
            self._client.post_command(["PING"], timeout_s=timeout_s)
            return True
        except Exception as exc:
            logger.warning(
                "Upstash usage stats warmup PING failed (err=%s, status=%s)",
                type(exc).__name__,
                getattr(exc, "code", None),
            )
            return False

    def _ensure_worker(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._write_loop,
                    name="upstash-usage-writer",
                    daemon=True,
                )
                self._worker.start()

    def _execute_sadd(self, user_hash: str) -> None:
        self._client.post_command(
            ["SADD", self._key, user_hash],
            timeout_s=self._write_timeout_s,
        )

    def _write_loop(self) -> None:
        while True:
            item = self._write_queue.get()
            try:
                if item is None:
                    return
                try:
                    self._execute_sadd(item)
                except Exception as exc:
                    logger.warning(
                        "Upstash usage stats SADD failed (err=%s, status=%s)",
                        type(exc).__name__,
                        getattr(exc, "code", None),
                    )
            finally:
                self._write_queue.task_done()

    def add_talked_user(self, user_hash: str) -> None:
        """Enqueue an idempotent SADD for user_hash without blocking the caller."""
        if self._closed or not _USER_HASH_RE.match(user_hash.strip()):
            return
        normalized = user_hash.strip().lower()
        if not self._async_writes:
            try:
                self._execute_sadd(normalized)
            except Exception as exc:
                logger.warning(
                    "Upstash usage stats SADD failed (err=%s, status=%s)",
                    type(exc).__name__,
                    getattr(exc, "code", None),
                )
            return

        self._ensure_worker()
        try:
            self._write_queue.put_nowait(normalized)
        except queue.Full:
            logger.warning("Upstash usage stats write queue full; dropping SADD")

    def flush(self, timeout_s: float = 2.0) -> bool:
        """Wait up to timeout_s for pending background SADD writes to finish."""
        if not self._async_writes:
            return True
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._write_queue.all_tasks_done:
            while self._write_queue.unfinished_tasks > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._write_queue.all_tasks_done.wait(timeout=remaining)
        return True

    def close(self) -> None:
        """Stop background writer thread and close the HTTP(S) client."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            worker = self._worker
        if worker is not None and worker.is_alive():
            with contextlib.suppress(queue.Full):
                self._write_queue.put_nowait(None)
            worker.join(timeout=0.5)
        self._client.close()


class UsageStatsRecorder:
    """Process-safe recorder deduplicating talked-user writes before hitting Redis."""

    def __init__(self, backend: UsageStatsBackend | None = None) -> None:
        self._backend = backend
        self._lock = threading.Lock()
        self._seen_hashes: OrderedDict[str, None] = OrderedDict()

    @classmethod
    def from_settings(cls, settings: Settings) -> UsageStatsRecorder | None:
        """Create a recorder from runtime Settings, or None when disabled/unconfigured."""
        if not settings.ENABLE_USAGE_STATS:
            return None
        url = settings.UPSTASH_REDIS_REST_URL
        token = settings.UPSTASH_REDIS_REST_TOKEN
        if not url or not token:
            return None
        try:
            backend = UpstashUsageStatsBackend(rest_url=url, rest_token=token)
        except ValueError:
            parsed = urllib.parse.urlsplit(url.strip().strip("\"'"))
            logger.warning(
                "Invalid UPSTASH_REDIS_REST_URL for usage stats (scheme=%r, has_netloc=%s)",
                parsed.scheme,
                bool(parsed.netloc),
            )
            return None
        return cls(backend=backend)

    @property
    def backend(self) -> UsageStatsBackend | None:
        return self._backend

    def record_user(self, user_hash: str) -> bool:
        """Record a unique talked user hash once per process cache window."""
        cleaned = user_hash.strip().lower()
        if not _USER_HASH_RE.match(cleaned):
            return False

        with self._lock:
            if cleaned in self._seen_hashes:
                self._seen_hashes.move_to_end(cleaned)
                return False
            self._seen_hashes[cleaned] = None
            while len(self._seen_hashes) > _LOCAL_SEEN_MAX:
                self._seen_hashes.popitem(last=False)

        if self._backend is not None:
            self._backend.add_talked_user(cleaned)
        return True

    def flush(self, timeout_s: float = 2.0) -> bool:
        """Flush queued writes on process/session shutdown."""
        if self._backend is None:
            return True
        return self._backend.flush(timeout_s=timeout_s)

    def close(self) -> None:
        """Close underlying backend resources."""
        if self._backend is not None:
            self._backend.close()

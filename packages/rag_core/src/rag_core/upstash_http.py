"""Shared thread-safe HTTP(S) keep-alive client for Upstash Redis REST commands."""

from __future__ import annotations

import contextlib
import http.client
import json
import ssl
import threading
import urllib.error
import urllib.parse
from collections.abc import Mapping
from typing import Any


class KeepAliveJsonClient:
    """Thread-safe persistent HTTP(S) client for Upstash REST commands."""

    def __init__(self, *, rest_url: str, rest_token: str) -> None:
        cleaned = rest_url.strip().rstrip("/")
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
            cleaned = cleaned[1:-1].strip().rstrip("/")
        if "://" not in cleaned and "." in cleaned and " " not in cleaned:
            cleaned = f"https://{cleaned}"
        parsed = urllib.parse.urlsplit(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("Upstash REST URL must be a valid http(s) URL")
        self._scheme = parsed.scheme
        self._host = parsed.hostname or ""
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._path = parsed.path or "/"
        if parsed.query:
            self._path = f"{self._path}?{parsed.query}"
        self._headers = {
            "Authorization": f"Bearer {rest_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        self._ssl_ctx = (
            ssl.create_default_context() if self._scheme == "https" else None
        )
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    def _new_conn(self, timeout_s: float) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(
                self._host,
                self._port,
                timeout=timeout_s,
                context=self._ssl_ctx,
            )
        return http.client.HTTPConnection(
            self._host,
            self._port,
            timeout=timeout_s,
        )

    def _close_conn_locked(self) -> None:
        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.close()
            self._conn = None

    def post_command(self, command: list[Any], *, timeout_s: float) -> Any:
        """Execute one Upstash REST JSON command over a persistent keep-alive socket."""
        body = json.dumps(command, separators=(",", ":")).encode("utf-8")
        with self._lock:
            for attempt in range(2):
                reused = self._conn is not None
                if self._conn is None:
                    self._conn = self._new_conn(timeout_s)
                else:
                    self._conn.timeout = timeout_s
                    if self._conn.sock is not None:
                        self._conn.sock.settimeout(timeout_s)
                try:
                    self._conn.request(
                        "POST", self._path, body=body, headers=self._headers
                    )
                    resp = self._conn.getresponse()
                    status = int(resp.status)
                    raw = resp.read()
                    if resp.will_close:
                        self._close_conn_locked()
                    break
                except (
                    http.client.RemoteDisconnected,
                    BrokenPipeError,
                    ConnectionResetError,
                ):
                    self._close_conn_locked()
                    if reused and attempt == 0:
                        continue
                    raise
                except Exception:
                    self._close_conn_locked()
                    raise

        if status < 200 or status >= 300:
            raise urllib.error.HTTPError(
                "https://redacted.upstash.invalid",
                status,
                f"HTTP {status}",
                http.client.HTTPMessage(),
                None,
            )
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, Mapping):
            raise ValueError("Unexpected Upstash REST response format")
        if parsed.get("error"):
            raise RuntimeError(f"Upstash REST command error: {parsed['error']}")
        return parsed.get("result")

    def close(self) -> None:
        """Close the underlying HTTP(S) connection."""
        with self._lock:
            self._close_conn_locked()

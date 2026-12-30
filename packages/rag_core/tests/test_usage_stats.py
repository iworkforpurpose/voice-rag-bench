"""Unit tests for anonymous talked-user hashing, metadata extraction, and Upstash SADD."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from rag_core.config import Settings
from rag_core.usage_stats import (
    DEFAULT_TALKED_USERS_KEY,
    UpstashUsageStatsBackend,
    UsageStatsRecorder,
    compute_anonymous_user_hash,
    extract_user_hash_from_metadata,
)


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "LIVEKIT_URL": "wss://test.livekit.cloud",
        "LIVEKIT_API_KEY": "lk_test",
        "LIVEKIT_API_SECRET": "lk_secret",
        "DEEPGRAM_API_KEY": "dg_test",
        "GEMINI_API_KEY": "gem_test",
        "ELEVEN_API_KEY": "el_test",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def test_user_hash_is_deterministic_opaque_and_extracts_safely() -> None:
    h1 = compute_anonymous_user_hash("cookie-uuid-1234", secret="top-secret")
    h2 = compute_anonymous_user_hash("cookie-uuid-1234", secret="top-secret")
    h3 = compute_anonymous_user_hash("cookie-uuid-5678", secret="top-secret")

    assert h1 == h2
    assert h1 != h3
    assert len(h1) == 24
    assert "cookie-uuid" not in h1

    assert extract_user_hash_from_metadata(json.dumps({"user_hash": h1.upper()})) == h1

    # Reject forged / invalid format metadata and fall back to HMAC of identity.
    fallback = extract_user_hash_from_metadata(
        json.dumps({"user_hash": "not-valid-hex!!"}),
        fallback_identity="cli-user-9",
        secret="top-secret",
    )
    assert fallback == compute_anonymous_user_hash("cli-user-9", secret="top-secret")

    assert extract_user_hash_from_metadata("{bad json") is None


def test_upstash_usage_stats_backend_sends_sadd_and_deduplicates_per_recorder() -> None:
    commands: list[list[Any]] = []
    auth_headers: list[str | None] = []
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            cmd = json.loads(raw.decode("utf-8"))
            with lock:
                auth_headers.append(self.headers.get("Authorization"))
                commands.append(cmd)
            body = json.dumps({"result": "PONG" if cmd[0] == "PING" else 1}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        backend = UpstashUsageStatsBackend(
            rest_url=base_url,
            rest_token="tok_stats",
            async_writes=True,
        )
        assert backend.warmup(timeout_s=1.0) is True

        recorder = UsageStatsRecorder(backend=backend)
        user_hash = compute_anonymous_user_hash("u-1", secret="sec")
        assert recorder.record_user(user_hash) is True
        # Duplicate user within process is skipped without issuing a second SADD.
        assert recorder.record_user(user_hash) is False
        # Invalid hashes are rejected cleanly.
        assert recorder.record_user("bad") is False

        assert recorder.flush(timeout_s=2.0) is True
        recorder.close()

        assert commands == [
            ["PING"],
            ["SADD", DEFAULT_TALKED_USERS_KEY, user_hash],
        ]
        assert auth_headers == ["Bearer tok_stats", "Bearer tok_stats"]
    finally:
        server.shutdown()
        server.server_close()


def test_usage_stats_recorder_from_settings_handles_unconfigured_and_disabled() -> None:
    assert UsageStatsRecorder.from_settings(_make_settings()) is None

    disabled = _make_settings(
        ENABLE_USAGE_STATS=False,
        UPSTASH_REDIS_REST_URL="https://redis.example.upstash.io",
        UPSTASH_REDIS_REST_TOKEN="tok",
    )
    assert UsageStatsRecorder.from_settings(disabled) is None

    configured = _make_settings(
        UPSTASH_REDIS_REST_URL="https://redis.example.upstash.io",
        UPSTASH_REDIS_REST_TOKEN="tok",
    )
    recorder = UsageStatsRecorder.from_settings(configured)
    assert recorder is not None
    recorder.close()

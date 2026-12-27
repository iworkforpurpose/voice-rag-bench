"""Unit tests for pre-synthesized static audio clips, away shutdown, and TTS wiring."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest
from livekit.agents import UserInputTranscribedEvent, UserStateChangedEvent, tts
from livekit.agents.utils.audio import audio_frames_from_file
from livekit.plugins import elevenlabs
from rag_core.config import Settings

import agent as agent_module
from agent import (
    AWAY_CHECKIN_SPEECH,
    RATE_LIMIT_FALLBACK_SPEECH,
    STARTUP_GREETING_SPEECH,
    TIMEOUT_CLOSING_SPEECH,
    TIMEOUT_WARNING_SPEECH,
    AwayShutdownController,
    build_elevenlabs_tts,
    run_session_timeout_guard,
)
from static_audio import (
    STATIC_AUDIO_DIR,
    STATIC_CLIPS,
    resolve_static_audio_path,
    say_with_static_audio,
)
from telemetry_bridge import TurnTelemetryTracker


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "LIVEKIT_URL": "wss://test.livekit.cloud",
        "LIVEKIT_API_KEY": "lk_key",
        "LIVEKIT_API_SECRET": "lk_secret",
        "DEEPGRAM_API_KEY": "dg_key",
        "GEMINI_API_KEY": "gem_key",
        "ELEVEN_API_KEY": "el_key",
        "ELEVEN_VOICE_ID": None,
        "ELEVEN_TTS_MODEL": "eleven_v4_turbo",
        "GEMINI_MODEL": "gemini-3.5-flash-lite",
        "KNOWLEDGE_PACK_PATH": Path("data/packs/pacific_crest_uni"),
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


async def test_static_audio_assets_exist_and_decode_cleanly() -> None:
    assert STATIC_AUDIO_DIR.is_dir()
    for clip in STATIC_CLIPS:
        clip_path = resolve_static_audio_path(clip.text)
        assert clip_path is not None
        assert clip_path.name == clip.filename
        assert clip_path.stat().st_size > 0

        frames = 0
        duration = 0.0
        async for frame in audio_frames_from_file(str(clip_path)):
            frames += 1
            duration += frame.duration
        assert frames > 0
        assert duration > 0.5


async def test_say_with_static_audio_and_missing_file_fallback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class SpySession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def say(self, text: str, **kwargs: Any) -> str:
            self.calls.append((text, kwargs))
            return "handle-1"

    # 1. Present static clip uses pre-synthesized audio frames with zero live TTS.
    session_present = SpySession()
    greeting_path = resolve_static_audio_path(STARTUP_GREETING_SPEECH)
    assert greeting_path is not None
    res = say_with_static_audio(
        session_present,
        STARTUP_GREETING_SPEECH,
        allow_interruptions=True,
    )
    assert res == "handle-1"
    assert len(session_present.calls) == 1
    spoken_text, spoken_kwargs = session_present.calls[0]
    assert spoken_text == STARTUP_GREETING_SPEECH
    assert spoken_kwargs["allow_interruptions"] is True
    assert "audio" in spoken_kwargs
    decoded_frames = [frame async for frame in spoken_kwargs["audio"]]
    assert len(decoded_frames) > 0

    # 2. Missing static clip directory falls back cleanly to normal session.say without audio=.
    session_missing = SpySession()
    with caplog.at_level(logging.WARNING, logger="agent.static_audio"):
        say_with_static_audio(
            session_missing,
            RATE_LIMIT_FALLBACK_SPEECH,
            audio_dir=tmp_path,
            allow_interruptions=True,
            add_to_chat_ctx=False,
        )
    assert len(session_missing.calls) == 1
    fallback_text, fallback_kwargs = session_missing.calls[0]
    assert fallback_text == RATE_LIMIT_FALLBACK_SPEECH
    assert "audio" not in fallback_kwargs
    assert fallback_kwargs == {
        "allow_interruptions": True,
        "add_to_chat_ctx": False,
    }
    assert any("falling back to live TTS" in rec.message for rec in caplog.records)

    # 3. FileNotFoundError during audio loader falls back cleanly to live TTS.
    session_race = SpySession()

    def failing_loader(_path: str) -> Any:
        raise FileNotFoundError("removed after stat")

    say_with_static_audio(
        session_race,
        AWAY_CHECKIN_SPEECH,
        audio_loader=failing_loader,
    )
    assert len(session_race.calls) == 1
    assert "audio" not in session_race.calls[0][1]


async def test_timeout_guard_falls_back_cleanly_when_clips_missing(
    tmp_path: Path,
) -> None:
    class FallbackSpySession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []
            self.closed = False

        def say(self, text: str, **kwargs: Any) -> None:
            self.calls.append((text, kwargs))

        async def aclose(self) -> None:
            self.closed = True

    session = FallbackSpySession()
    await run_session_timeout_guard(
        session=session,
        max_session_seconds=0.04,
        warning_lead_seconds=0.02,
        audio_dir=tmp_path,
    )
    assert session.closed is True
    assert len(session.calls) == 2
    assert session.calls[0][0] == TIMEOUT_WARNING_SPEECH
    assert "audio" not in session.calls[0][1]
    assert session.calls[1][0] == TIMEOUT_CLOSING_SPEECH
    assert "audio" not in session.calls[1][1]


async def test_away_shutdown_plays_checkin_and_shuts_down_when_still_away() -> None:
    class FakeAwayHandle:
        id = "away-checkin-01"

        def __await__(self) -> Any:
            async def _done() -> FakeAwayHandle:
                return self

            return _done().__await__()

    class FakeAwaySession:
        def __init__(self) -> None:
            self.user_state = "listening"
            self.spoken: list[tuple[str, dict[str, Any]]] = []
            self.shutdown_calls = 0

        def say(self, text: str, **kwargs: Any) -> FakeAwayHandle:
            self.spoken.append((text, kwargs))
            return FakeAwayHandle()

        def shutdown(self, *, drain: bool = True) -> None:
            _ = drain
            self.shutdown_calls += 1

    session = FakeAwaySession()
    tracker = TurnTelemetryTracker(
        provider_stack={
            "stt": "deepgram-nova-3-multi",
            "llm": "gemini-flash",
            "tts": "elevenlabs-v4-turbo",
            "runtime": "livekit-cloud",
        }
    )
    controller = AwayShutdownController(
        session=session,
        grace_seconds=0.04,
        telemetry_tracker=tracker,
    )

    session.user_state = "away"
    controller.on_user_state_changed(
        UserStateChangedEvent(old_state="listening", new_state="away")
    )
    await asyncio.sleep(0.01)
    assert len(session.spoken) == 1
    assert session.spoken[0][0] == AWAY_CHECKIN_SPEECH
    assert "audio" in session.spoken[0][1]
    assert session.spoken[0][1]["allow_interruptions"] is True
    assert "away-checkin-01" in tracker._ignored_speech_ids
    assert session.shutdown_calls == 0

    await asyncio.sleep(0.06)
    assert session.shutdown_calls == 1


@pytest.mark.parametrize(
    "activity_mode",
    ["voice_speaking", "typed_text_turn", "interim_transcript"],
)
async def test_away_shutdown_cancels_on_user_activity(activity_mode: str) -> None:
    class FakeAwayHandle:
        id = "away-checkin-02"

        def __await__(self) -> Any:
            async def _done() -> FakeAwayHandle:
                return self

            return _done().__await__()

    class FakeAwaySession:
        def __init__(self) -> None:
            self.user_state = "listening"
            self.spoken: list[tuple[str, dict[str, Any]]] = []
            self.shutdown_calls = 0

        def say(self, text: str, **kwargs: Any) -> FakeAwayHandle:
            self.spoken.append((text, kwargs))
            return FakeAwayHandle()

        def shutdown(self, *, drain: bool = True) -> None:
            _ = drain
            self.shutdown_calls += 1

    session = FakeAwaySession()
    controller = AwayShutdownController(
        session=session,
        grace_seconds=0.06,
    )

    session.user_state = "away"
    controller.on_user_state_changed(
        UserStateChangedEvent(old_state="listening", new_state="away")
    )
    await asyncio.sleep(0.01)
    assert len(session.spoken) == 1
    assert controller.shutdown_task is not None

    if activity_mode == "voice_speaking":
        session.user_state = "speaking"
        controller.on_user_state_changed(
            UserStateChangedEvent(old_state="away", new_state="speaking")
        )
    elif activity_mode == "typed_text_turn":
        # Mirrors RoomIO _default_text_input_cb -> _claim_user_turn() transitions.
        session.user_state = "speaking"
        controller.on_user_state_changed(
            UserStateChangedEvent(old_state="away", new_state="speaking")
        )
        session.user_state = "listening"
        controller.on_user_state_changed(
            UserStateChangedEvent(old_state="speaking", new_state="listening")
        )
    else:
        controller.on_user_input_transcribed(
            UserInputTranscribedEvent(transcript="Hello?", is_final=False)
        )

    await asyncio.sleep(0.09)
    assert session.shutdown_calls == 0
    assert controller.shutdown_task is None


async def test_entrypoint_wires_user_away_timeout_and_close_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_session_kwargs: dict[str, Any] = {}
    registered_handlers: dict[str, list[Any]] = {}

    class FakeHandle:
        id = "greeting-01"

        def __await__(self) -> Any:
            async def _done() -> FakeHandle:
                return self

            return _done().__await__()

    class FakeSession:
        def __init__(self, **kwargs: Any) -> None:
            captured_session_kwargs.update(kwargs)
            self.user_state = "listening"
            self.shutdown_calls = 0

        def on(self, event_name: str, fn: Any) -> None:
            registered_handlers.setdefault(event_name, []).append(fn)

        async def start(self, **_kwargs: Any) -> None:
            return None

        def say(self, *_args: Any, **_kwargs: Any) -> FakeHandle:
            return FakeHandle()

        def shutdown(self, *, drain: bool = True) -> None:
            _ = drain
            self.shutdown_calls += 1

    class FakeRoom:
        name = "away-wiring-room"

    class FakeProc:
        def __init__(self) -> None:
            self.userdata: dict[str, Any] = {}

    class FakeCtx:
        def __init__(self) -> None:
            self.proc = FakeProc()
            self.proc.userdata = {
                "settings": _make_settings(
                    USER_AWAY_TIMEOUT_SECONDS=35.0,
                    AWAY_SHUTDOWN_GRACE_SECONDS=0.05,
                ),
                "vad": object(),
                "retriever": object(),
            }
            self.room = FakeRoom()
            self.log_context_fields: dict[str, Any] = {}

        async def connect(self) -> None:
            return None

        def shutdown(self, reason: str = "") -> None:
            _ = reason

    async def fake_timeout_guard(**_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(agent_module, "AgentSession", FakeSession)
    monkeypatch.setattr(agent_module, "run_session_timeout_guard", fake_timeout_guard)
    monkeypatch.setattr(agent_module.deepgram, "STT", lambda **_kw: object())
    monkeypatch.setattr(agent_module, "build_google_llm", lambda _s: object())
    monkeypatch.setattr(agent_module, "build_elevenlabs_tts", lambda _s: object())
    monkeypatch.setattr(agent_module.noise_cancellation, "BVC", lambda: object())

    await agent_module.entrypoint(FakeCtx())  # type: ignore[arg-type]
    assert captured_session_kwargs["user_away_timeout"] == pytest.approx(35.0)
    assert "user_state_changed" in registered_handlers
    assert "user_input_transcribed" in registered_handlers
    assert "close" in registered_handlers


def test_eleven_v4_turbo_leaves_stream_adapter_off_to_preserve_dialogue_streaming() -> (
    None
):
    tts_instance = build_elevenlabs_tts(
        _make_settings(ELEVEN_TTS_MODEL="eleven_v4_turbo")
    )
    assert isinstance(tts_instance, elevenlabs.TTS)
    assert not isinstance(tts_instance, tts.StreamAdapter)
    assert tts_instance.capabilities.streaming is True
    assert tts_instance.capabilities.aligned_transcript is True

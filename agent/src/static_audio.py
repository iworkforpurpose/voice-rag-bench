"""Static spoken phrase definitions and pre-synthesized audio playback helpers."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from livekit import rtc
from livekit.agents.utils.audio import audio_frames_from_file

logger = logging.getLogger("agent.static_audio")

AGENT_DIR = Path(__file__).resolve().parents[1]
STATIC_AUDIO_DIR = AGENT_DIR / "assets" / "audio"

STARTUP_GREETING_SPEECH = (
    "Hello! I'm the Pacific Crest University admissions voice assistant, "
    "and I can help you in English, Hindi, or Hinglish—what would you like to know?"
)
AWAY_CHECKIN_SPEECH = (
    "Are you still there? I will wrap up this call shortly if you are done."
)
TIMEOUT_WARNING_SPEECH = (
    "We have about fifteen seconds left in this session, so let me know "
    "if you have one final quick question."
)
TIMEOUT_CLOSING_SPEECH = (
    "Our session time limit has been reached. Thank you for speaking with "
    "Pacific Crest University admissions, and goodbye."
)
RATE_LIMIT_FALLBACK_SPEECH = (
    "I'm experiencing temporary rate limits with our response service right now. "
    "Please pause a moment and try your question again."
)

ENGLISH_BRIDGE_PHRASES: tuple[str, ...] = (
    "Let me check that for you.",
    "One second, let me pull up those details.",
    "Sure, let me look that up right now.",
    "Give me just a second to check our records.",
)

HINGLISH_BRIDGE_PHRASES: tuple[str, ...] = (
    "Ek second, main check karta hoon.",
    "Bas ek second, main abhi dekh leta hoon.",
    "Bilkul, ek pal mein check karke batata hoon.",
)

HINDI_BRIDGE_PHRASES: tuple[str, ...] = (
    "एक सेकंड, मैं चेक करता हूँ।",
    "बस एक सेकंड, मैं अभी देख लेता हूँ।",
    "बिल्कुल, एक पल में देखकर बताता हूँ।",
)

DEFAULT_FILLER_PHRASE = ENGLISH_BRIDGE_PHRASES[0]


@dataclass(frozen=True)
class StaticClipSpec:
    """Metadata for a pre-synthesized spoken clip."""

    clip_id: str
    filename: str
    text: str


STATIC_CLIPS: tuple[StaticClipSpec, ...] = (
    StaticClipSpec(
        clip_id="startup_greeting",
        filename="startup_greeting.mp3",
        text=STARTUP_GREETING_SPEECH,
    ),
    StaticClipSpec(
        clip_id="away_checkin",
        filename="away_checkin.mp3",
        text=AWAY_CHECKIN_SPEECH,
    ),
    StaticClipSpec(
        clip_id="timeout_warning",
        filename="timeout_warning.mp3",
        text=TIMEOUT_WARNING_SPEECH,
    ),
    StaticClipSpec(
        clip_id="timeout_closing",
        filename="timeout_closing.mp3",
        text=TIMEOUT_CLOSING_SPEECH,
    ),
    StaticClipSpec(
        clip_id="rate_limit_fallback",
        filename="rate_limit_fallback.mp3",
        text=RATE_LIMIT_FALLBACK_SPEECH,
    ),
    *(
        StaticClipSpec(
            clip_id=f"bridge_en_{idx}",
            filename=f"bridge_en_{idx}.mp3",
            text=phrase,
        )
        for idx, phrase in enumerate(ENGLISH_BRIDGE_PHRASES)
    ),
    *(
        StaticClipSpec(
            clip_id=f"bridge_hinglish_{idx}",
            filename=f"bridge_hinglish_{idx}",
            text=phrase,
        )
        for idx, phrase in enumerate(HINGLISH_BRIDGE_PHRASES)
    ),
    *(
        StaticClipSpec(
            clip_id=f"bridge_hi_{idx}",
            filename=f"bridge_hi_{idx}",
            text=phrase,
        )
        for idx, phrase in enumerate(HINDI_BRIDGE_PHRASES)
    ),
)

PHRASE_TO_FILENAME: dict[str, str] = {clip.text: clip.filename for clip in STATIC_CLIPS}


def resolve_static_audio_path(
    text: str,
    *,
    audio_dir: Path | None = None,
) -> Path | None:
    """Return the pre-synthesized clip path for text if present on disk."""
    filename = PHRASE_TO_FILENAME.get(text)
    if filename is None:
        return None
    base_dir = STATIC_AUDIO_DIR if audio_dir is None else audio_dir
    candidate = base_dir / filename
    if candidate.is_file():
        return candidate
    logger.warning(
        "Static audio clip missing at %s; falling back to live TTS",
        candidate,
    )
    return None


def say_with_static_audio(
    session: Any,
    text: str,
    *,
    audio_dir: Path | None = None,
    allow_interruptions: bool | None = None,
    add_to_chat_ctx: bool = True,
    audio_loader: Callable[[str], AsyncIterable[rtc.AudioFrame]] = (
        audio_frames_from_file
    ),
) -> Any:
    """Speak static text via pre-synthesized audio when available, else fall back to TTS."""
    say_kwargs: dict[str, Any] = {}
    if allow_interruptions is not None:
        say_kwargs["allow_interruptions"] = allow_interruptions
    if not add_to_chat_ctx:
        say_kwargs["add_to_chat_ctx"] = False

    clip_path = resolve_static_audio_path(text, audio_dir=audio_dir)
    if clip_path is not None:
        try:
            audio_stream = audio_loader(str(clip_path))
            return session.say(text, audio=audio_stream, **say_kwargs)
        except FileNotFoundError:
            logger.warning(
                "Static audio clip disappeared before playback (%s); falling back to live TTS",
                clip_path,
            )

    return session.say(text, **say_kwargs)

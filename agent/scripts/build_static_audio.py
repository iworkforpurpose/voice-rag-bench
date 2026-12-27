"""Synthesize pre-recorded static audio clips for zero-cost agent prompts.

Usage (from agent/ or repo root):
    uv run --project agent python agent/scripts/build_static_audio.py
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

import aiohttp
from dotenv import load_dotenv
from livekit.agents.utils.audio import audio_frames_from_file
from livekit.plugins import elevenlabs
from livekit.plugins.elevenlabs.models import TTSEncoding
from livekit.plugins.elevenlabs.tts import (
    AUTHORIZATION_HEADER,
    _build_dialogue_synthesize_body,
    _dialogue_synthesize_url,
)

AGENT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = AGENT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from static_audio import STATIC_AUDIO_DIR, STATIC_CLIPS  # noqa: E402

ALEXANDRA_VOICE_ID = "kdmDKE6EkgrWrrykO9Qt"
DEFAULT_MODEL = "eleven_v4_turbo"
DEFAULT_ENCODING: TTSEncoding = "mp3_22050_32"


def _load_env() -> None:
    repo_root = AGENT_DIR.parent
    for env_path in (
        AGENT_DIR / ".env.local",
        AGENT_DIR / ".env",
        repo_root / ".env.local",
        repo_root / ".env",
    ):
        if env_path.is_file():
            load_dotenv(env_path, override=False)


async def _verify_clip(path: Path) -> tuple[int, float]:
    """Decode an audio file with LiveKit's audio_frames_from_file and return stats."""
    frame_count = 0
    total_duration = 0.0
    async for frame in audio_frames_from_file(str(path)):
        frame_count += 1
        total_duration += frame.duration
    if frame_count == 0 or total_duration <= 0.0:
        raise RuntimeError(f"Decoded zero audio frames from {path}")
    return frame_count, total_duration


async def _synthesize_clip(
    http_session: aiohttp.ClientSession,
    *,
    api_key: str,
    voice_id: str,
    text: str,
    out_path: Path,
) -> None:
    tts_client = elevenlabs.TTS(
        model=DEFAULT_MODEL,
        voice_id=voice_id,
        encoding=DEFAULT_ENCODING,
        api_key=api_key,
        voice_settings=elevenlabs.VoiceSettings(
            stability=0.45,
            similarity_boost=0.75,
        ),
        http_session=http_session,
    )
    try:
        url = _dialogue_synthesize_url(tts_client._opts)
        body = _build_dialogue_synthesize_body(tts_client._opts, text)
        async with http_session.post(
            url,
            headers={AUTHORIZATION_HEADER: api_key},
            json=body,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as resp:
            resp.raise_for_status()
            payload = await resp.read()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(payload)
    finally:
        await tts_client.aclose()


async def build_all(*, output_dir: Path, force: bool, verify_only: bool) -> None:
    _load_env()
    output_dir.mkdir(parents=True, exist_ok=True)

    api_key = os.environ.get("ELEVEN_API_KEY", "").strip()
    voice_id = os.environ.get("ELEVEN_VOICE_ID", "").strip() or ALEXANDRA_VOICE_ID

    if not verify_only:
        missing_targets = [
            clip
            for clip in STATIC_CLIPS
            if force or not (output_dir / clip.filename).is_file()
        ]
        if missing_targets and not api_key:
            raise RuntimeError(
                "ELEVEN_API_KEY is required to synthesize missing static audio clips."
            )

        if missing_targets:
            async with aiohttp.ClientSession() as http_session:
                for clip in missing_targets:
                    out_path = output_dir / clip.filename
                    await _synthesize_clip(
                        http_session,
                        api_key=api_key,
                        voice_id=voice_id,
                        text=clip.text,
                        out_path=out_path,
                    )

    total_bytes = 0
    total_chars = 0
    for clip in STATIC_CLIPS:
        clip_path = output_dir / clip.filename
        if not clip_path.is_file():
            raise FileNotFoundError(f"Expected static audio clip at {clip_path}")
        frames, duration = await _verify_clip(clip_path)
        size_bytes = clip_path.stat().st_size
        total_bytes += size_bytes
        total_chars += len(clip.text)
        print(
            f"{clip.filename:24s} | chars={len(clip.text):3d} | "
            f"bytes={size_bytes:6d} | frames={frames:3d} | dur={duration:.2f}s"
        )

    print(
        f"Total: {len(STATIC_CLIPS)} clips | chars={total_chars} | "
        f"bytes={total_bytes} ({total_bytes / 1024:.1f} KiB)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=STATIC_AUDIO_DIR,
        help="Target directory for synthesized MP3 files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-synthesize all clips even if already present on disk.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing clips decode cleanly without calling ElevenLabs.",
    )
    args = parser.parse_args()
    asyncio.run(
        build_all(
            output_dir=args.output_dir,
            force=args.force,
            verify_only=args.verify_only,
        )
    )


if __name__ == "__main__":
    main()

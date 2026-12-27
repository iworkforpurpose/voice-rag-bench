"""In-memory Opus compression and LiveKit AudioStreamDecoder playback helpers."""

from __future__ import annotations

import io
import time
from collections.abc import AsyncGenerator, Callable, Sequence

import av
import numpy as np
from livekit import rtc
from livekit.agents.utils.codecs import AudioStreamDecoder
from livekit.agents.utils.codecs.decoder import _mime_to_av_format


def encode_audio_frames_opus(
    frames: Sequence[rtc.AudioFrame],
    *,
    bit_rate: int = 24000,
) -> tuple[bytes, float]:
    """Compress raw PCM AudioFrames into an in-memory Ogg/Opus byte buffer."""
    if not frames:
        return b"", 0.0

    total_duration_s = sum(frame.duration for frame in frames)
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=48000, layout="mono")
        stream.cctx.bit_rate = bit_rate
        resampler = av.AudioResampler(format="s16", layout="mono", rate=48000)

        for frame in frames:
            pcm = np.frombuffer(bytes(frame.data), dtype=np.int16)
            if frame.num_channels > 1:
                pcm = pcm.reshape(-1, frame.num_channels).mean(axis=1).astype(np.int16)
            arr = pcm.reshape(1, -1)
            av_frame = av.AudioFrame.from_ndarray(arr, format="s16", layout="mono")
            av_frame.sample_rate = frame.sample_rate
            for resampled in resampler.resample(av_frame):
                for pkt in stream.encode(resampled):
                    container.mux(pkt)

        for resampled in resampler.resample(None):
            for pkt in stream.encode(resampled):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)

    return buf.getvalue(), round(total_duration_s, 4)


async def audio_frames_from_bytes(
    audio_bytes: bytes,
    *,
    sample_rate: int = 48000,
    num_channels: int = 1,
    mime_type: str = "audio/ogg",
    on_first_frame_ms: Callable[[float], None] | None = None,
) -> AsyncGenerator[rtc.AudioFrame, None]:
    """Decode an in-memory compressed audio buffer into rtc.AudioFrame instances."""
    started_at = time.perf_counter()
    decoder = AudioStreamDecoder(
        sample_rate=sample_rate,
        num_channels=num_channels,
        format=_mime_to_av_format(mime_type),
    )
    chunk_size = 4096
    for offset in range(0, len(audio_bytes), chunk_size):
        decoder.push(audio_bytes[offset : offset + chunk_size])
    decoder.end_input()

    first_emitted = False
    try:
        async for frame in decoder:
            if not first_emitted:
                first_emitted = True
                if on_first_frame_ms is not None:
                    on_first_frame_ms(
                        round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 3)
                    )
            yield frame
    finally:
        await decoder.aclose()

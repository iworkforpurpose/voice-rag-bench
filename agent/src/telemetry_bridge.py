"""Per-turn telemetry aggregation and WebRTC DataChannel publishing helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from livekit.agents import metrics
from rag_core.models import TurnTelemetry
from rag_core.telemetry import build_turn_telemetry

logger = logging.getLogger("agent.telemetry")

CITATIONS_TOPIC = "rag.citations"
TELEMETRY_TOPIC = "rag.telemetry"


def map_elevenlabs_tts_key(model_name: str) -> str:
    """Map an ElevenLabs TTS model ID to the rag_core pricing table key."""
    normalized = model_name.strip().lower()
    if normalized.startswith("eleven_v4_turbo"):
        return "elevenlabs-v4-turbo"
    if normalized.startswith("eleven_turbo_v2_5"):
        return "elevenlabs-turbo-v2.5"
    if normalized.startswith("eleven_v4") or normalized.startswith("eleven_v3"):
        return "elevenlabs-v4"
    return "elevenlabs-flash-v2.5"


async def publish_data_json(room: Any, topic: str, payload_json: str) -> bool:
    """Publish a reliable JSON payload over the LiveKit room DataChannel."""
    if room is None:
        return False
    local_participant = getattr(room, "local_participant", None)
    if local_participant is None:
        return False
    try:
        await local_participant.publish_data(
            payload_json,
            reliable=True,
            topic=topic,
        )
        return True
    except Exception:
        logger.warning(
            "Failed to publish DataChannel payload on topic=%s", topic, exc_info=True
        )
        return False


async def publish_turn_telemetry(room: Any, telemetry: TurnTelemetry) -> bool:
    """Log one structured JSON telemetry line and publish it on rag.telemetry."""
    payload_json = telemetry.model_dump_json()
    logger.info("turn_telemetry %s", payload_json)
    return await publish_data_json(room, TELEMETRY_TOPIC, payload_json)


@dataclass
class _TurnAccum:
    eot_ms: float = 0.0
    asr_ms: float = 0.0
    rag_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    audio_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class TurnTelemetryTracker:
    """Aggregates per-hop SDK metrics keyed by speech_id into TurnTelemetry."""

    def __init__(self, *, provider_stack: dict[str, str]) -> None:
        self.provider_stack = dict(provider_stack)
        self._turn_counter = 0
        self._turns: dict[str, _TurnAccum] = {}
        self._ignored_speech_ids: set[str] = set()
        self._active_speech_id: str | None = None
        self._pending_audio_seconds = 0.0
        self._pending_asr_ms = 0.0
        self._pending_rag_ms = 0.0

    def _current_bucket(self) -> _TurnAccum | None:
        if self._active_speech_id is not None:
            return self._turns.get(self._active_speech_id)
        return None

    @property
    def eot_ms(self) -> float:
        bucket = self._current_bucket()
        return bucket.eot_ms if bucket is not None else 0.0

    @property
    def asr_ms(self) -> float:
        bucket = self._current_bucket()
        return bucket.asr_ms if bucket is not None else self._pending_asr_ms

    @property
    def rag_ms(self) -> float:
        bucket = self._current_bucket()
        return bucket.rag_ms if bucket is not None else self._pending_rag_ms

    @property
    def llm_ttft_ms(self) -> float:
        bucket = self._current_bucket()
        return bucket.llm_ttft_ms if bucket is not None else 0.0

    @property
    def audio_seconds(self) -> float:
        bucket = self._current_bucket()
        return (
            bucket.audio_seconds if bucket is not None else self._pending_audio_seconds
        )

    @property
    def input_tokens(self) -> int:
        bucket = self._current_bucket()
        return bucket.input_tokens if bucket is not None else 0

    @property
    def output_tokens(self) -> int:
        bucket = self._current_bucket()
        return bucket.output_tokens if bucket is not None else 0

    def ignore_speech(self, speech_id: str | None) -> None:
        """Exclude non-answer speeches (greetings, fillers, timeout prompts) from telemetry."""
        if not speech_id:
            return
        self._ignored_speech_ids.add(speech_id)
        self._turns.pop(speech_id, None)
        if self._active_speech_id == speech_id:
            self._active_speech_id = next(reversed(self._turns), None)

    def record_rag_ms(
        self,
        latency_ms: float,
        *,
        speech_id: str | None = None,
    ) -> None:
        """Record the latest hybrid RAG retrieval duration (ms) for the active turn."""
        value = round(max(0.0, float(latency_ms)), 3)
        target_id = speech_id or self._active_speech_id
        if (
            target_id is not None
            and target_id not in self._ignored_speech_ids
            and target_id in self._turns
        ):
            self._turns[target_id].rag_ms = value
            return
        self._pending_rag_ms = value

    def reset_turn(self) -> None:
        """Reset per-turn hop accumulators."""
        self._turns.clear()
        self._active_speech_id = None
        self._pending_audio_seconds = 0.0
        self._pending_asr_ms = 0.0
        self._pending_rag_ms = 0.0

    def build_cache_hit_telemetry(
        self,
        *,
        turn_id: str,
        lookup_ms: float,
        decode_ttfb_ms: float,
        eot_ms: float = 0.0,
    ) -> TurnTelemetry:
        """Build zero-LLM/zero-TTS TurnTelemetry for a semantic audio cache hit."""
        audio_secs = self._pending_audio_seconds
        asr_ms = self._pending_asr_ms
        self._pending_audio_seconds = 0.0
        self._pending_asr_ms = 0.0
        self._pending_rag_ms = 0.0

        had_stt_audio = audio_secs > 0.0
        allowed_keys = ("stt", "runtime") if had_stt_audio else ("runtime",)
        hit_provider_stack = {
            k: v for k, v in self.provider_stack.items() if k in allowed_keys
        }
        hit_provider_stack["cache"] = "semantic-audio-cache"

        return build_turn_telemetry(
            turn_id=turn_id,
            eot_ms=round(max(0.0, eot_ms), 3),
            asr_ms=asr_ms,
            rag_ms=round(max(0.0, lookup_ms), 3),
            llm_ttft_ms=0.0,
            tts_ttfb_ms=round(max(0.0, decode_ttfb_ms), 3),
            audio_seconds=audio_secs,
            input_tokens=0,
            output_tokens=0,
            tts_chars=0,
            provider_stack=hit_provider_stack,
            cache_hit=True,
        )

    def _bind_pending_inputs(self, bucket: _TurnAccum) -> None:
        if self._pending_audio_seconds > 0.0:
            bucket.audio_seconds += self._pending_audio_seconds
            self._pending_audio_seconds = 0.0
        if bucket.asr_ms == 0.0 and self._pending_asr_ms > 0.0:
            bucket.asr_ms = self._pending_asr_ms
        self._pending_asr_ms = 0.0
        if bucket.rag_ms == 0.0 and self._pending_rag_ms > 0.0:
            bucket.rag_ms = self._pending_rag_ms
            self._pending_rag_ms = 0.0

    def handle_metric(self, metric: metrics.AgentMetrics) -> TurnTelemetry | None:
        """Consume one SDK AgentMetrics event; emit TurnTelemetry on answer TTS completion."""
        if isinstance(metric, metrics.STTMetrics):
            self._pending_audio_seconds += max(0.0, float(metric.audio_duration))
            if self._pending_asr_ms == 0.0 and metric.duration > 0.0:
                self._pending_asr_ms = round(float(metric.duration) * 1000.0, 3)
            return None

        if isinstance(metric, metrics.EOUMetrics):
            speech_id = metric.speech_id
            if not speech_id:
                self._turn_counter += 1
                speech_id = f"turn-{self._turn_counter:04d}"
            if speech_id in self._ignored_speech_ids:
                return None

            bucket = self._turns.setdefault(speech_id, _TurnAccum())
            self._bind_pending_inputs(bucket)
            bucket.eot_ms = round(
                max(0.0, float(metric.end_of_utterance_delay)) * 1000.0, 3
            )
            if metric.transcription_delay > 0.0 or bucket.asr_ms == 0.0:
                bucket.asr_ms = round(
                    max(0.0, float(metric.transcription_delay)) * 1000.0, 3
                )
            self._active_speech_id = speech_id
            return None

        if isinstance(metric, metrics.LLMMetrics):
            if metric.cancelled:
                return None
            speech_id = metric.speech_id or self._active_speech_id
            if not speech_id or speech_id in self._ignored_speech_ids:
                return None
            bucket = self._turns.setdefault(speech_id, _TurnAccum())
            bucket.llm_ttft_ms = round(max(0.0, float(metric.ttft)) * 1000.0, 3)
            bucket.input_tokens += max(0, int(metric.prompt_tokens))
            bucket.output_tokens += max(0, int(metric.completion_tokens))
            self._active_speech_id = speech_id
            return None

        if isinstance(metric, metrics.TTSMetrics):
            if metric.recovery or metric.cancelled:
                return None
            speech_id = metric.speech_id
            if speech_id:
                if speech_id in self._ignored_speech_ids:
                    return None
                bucket = self._turns.pop(speech_id, None)
                if bucket is None:
                    # Unassociated say() utterances (greetings, fillers, timeout notices)
                    # emit TTSMetrics with their own speech_id and no EOU/LLM metrics.
                    return None
            else:
                if (
                    self._active_speech_id is None
                    or self._active_speech_id in self._ignored_speech_ids
                ):
                    return None
                speech_id = self._active_speech_id
                bucket = self._turns.pop(speech_id, None)
                if bucket is None:
                    return None

            if not self._turns:
                self._bind_pending_inputs(bucket)
            if self._active_speech_id == speech_id:
                self._active_speech_id = next(reversed(self._turns), None)

            self._turn_counter += 1
            tts_ttfb_ms = round(max(0.0, float(metric.ttfb)) * 1000.0, 3)
            tts_chars = max(0, int(metric.characters_count))
            had_stt_audio = bucket.audio_seconds > 0.0
            audio_secs = (
                bucket.audio_seconds
                if had_stt_audio
                else max(0.0, float(metric.audio_duration))
            )
            turn_provider_stack = (
                dict(self.provider_stack)
                if had_stt_audio
                else {k: v for k, v in self.provider_stack.items() if k != "stt"}
            )
            turn_id = speech_id or f"turn-{self._turn_counter:04d}"
            return build_turn_telemetry(
                turn_id=turn_id,
                eot_ms=bucket.eot_ms,
                asr_ms=bucket.asr_ms,
                rag_ms=bucket.rag_ms,
                llm_ttft_ms=bucket.llm_ttft_ms,
                tts_ttfb_ms=tts_ttfb_ms,
                audio_seconds=audio_secs,
                input_tokens=bucket.input_tokens,
                output_tokens=bucket.output_tokens,
                tts_chars=tts_chars,
                provider_stack=turn_provider_stack,
            )

        return None

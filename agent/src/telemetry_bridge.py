"""Per-turn telemetry aggregation and WebRTC DataChannel publishing helpers."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

from livekit.agents import metrics
from livekit.agents.metrics.base import AvatarMetrics
from rag_core.models import TurnTelemetry
from rag_core.telemetry import build_turn_telemetry

logger = logging.getLogger("agent.telemetry")

CITATIONS_TOPIC = "rag.citations"
TELEMETRY_TOPIC = "rag.telemetry"
STATUS_TOPIC = "rag.status"


def map_elevenlabs_tts_key(model_name: str) -> str:
    """Map an ElevenLabs TTS model ID to the rag_core pricing table key."""
    normalized = model_name.strip().lower()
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


async def publish_status_event(room: Any, payload: Mapping[str, Any]) -> bool:
    """Publish a structured JSON status payload on rag.status."""
    payload_json = json.dumps(dict(payload))
    logger.info("agent_status %s", payload_json)
    return await publish_data_json(room, STATUS_TOPIC, payload_json)


class TurnTelemetryTracker:
    """Aggregates per-hop SDK metrics and latest RAG latency into TurnTelemetry."""

    def __init__(self, *, provider_stack: dict[str, str]) -> None:
        self.provider_stack = dict(provider_stack)
        self._turn_counter = 0
        self.eot_ms = 0.0
        self.asr_ms = 0.0
        self.rag_ms = 0.0
        self.llm_ttft_ms = 0.0
        self.avatar_sync_ms = 0.0
        self.audio_seconds = 0.0
        self.input_tokens = 0
        self.output_tokens = 0

    def set_avatar_provider(self, avatar_provider: str) -> None:
        """Update the active avatar provider key reflected in per-turn cost telemetry."""
        self.provider_stack["avatar"] = avatar_provider
        if avatar_provider == "none":
            self.avatar_sync_ms = 0.0

    def record_rag_ms(self, latency_ms: float) -> None:
        """Record the latest hybrid RAG retrieval duration (ms) for the active turn."""
        self.rag_ms = round(max(0.0, float(latency_ms)), 3)

    def reset_turn(self) -> None:
        """Reset per-turn hop accumulators after a turn finishes."""
        self.eot_ms = 0.0
        self.asr_ms = 0.0
        self.rag_ms = 0.0
        self.llm_ttft_ms = 0.0
        self.avatar_sync_ms = 0.0
        self.audio_seconds = 0.0
        self.input_tokens = 0
        self.output_tokens = 0

    def handle_metric(self, metric: metrics.AgentMetrics) -> TurnTelemetry | None:
        """Consume one SDK AgentMetrics event; emit TurnTelemetry on turn TTS completion."""
        if isinstance(metric, metrics.STTMetrics):
            self.audio_seconds += max(0.0, float(metric.audio_duration))
            if self.asr_ms == 0.0 and metric.duration > 0.0:
                self.asr_ms = round(float(metric.duration) * 1000.0, 3)
            return None

        if isinstance(metric, metrics.EOUMetrics):
            self.eot_ms = round(
                max(0.0, float(metric.end_of_utterance_delay)) * 1000.0, 3
            )
            self.asr_ms = round(max(0.0, float(metric.transcription_delay)) * 1000.0, 3)
            return None

        if isinstance(metric, metrics.LLMMetrics):
            if metric.cancelled:
                return None
            self.llm_ttft_ms = round(max(0.0, float(metric.ttft)) * 1000.0, 3)
            self.input_tokens += max(0, int(metric.prompt_tokens))
            self.output_tokens += max(0, int(metric.completion_tokens))
            return None

        if isinstance(metric, AvatarMetrics):
            if metric.playback_latency > 0.0:
                self.avatar_sync_ms = round(
                    max(0.0, float(metric.playback_latency)) * 1000.0, 3
                )
            return None

        if isinstance(metric, metrics.TTSMetrics):
            if metric.recovery or metric.cancelled:
                return None
            self._turn_counter += 1
            tts_ttfb_ms = round(max(0.0, float(metric.ttfb)) * 1000.0, 3)
            tts_chars = max(0, int(metric.characters_count))
            audio_secs = (
                self.audio_seconds
                if self.audio_seconds > 0.0
                else max(0.0, float(metric.audio_duration))
            )
            turn_id = metric.speech_id or f"turn-{self._turn_counter:04d}"
            avatar_sync_ms = (
                self.avatar_sync_ms
                if self.provider_stack.get("avatar", "none") != "none"
                else 0.0
            )
            telemetry = build_turn_telemetry(
                turn_id=turn_id,
                eot_ms=self.eot_ms,
                asr_ms=self.asr_ms,
                rag_ms=self.rag_ms,
                llm_ttft_ms=self.llm_ttft_ms,
                tts_ttfb_ms=tts_ttfb_ms,
                avatar_sync_ms=avatar_sync_ms,
                audio_seconds=audio_secs,
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
                tts_chars=tts_chars,
                provider_stack=self.provider_stack,
            )
            self.reset_turn()
            return telemetry

        return None

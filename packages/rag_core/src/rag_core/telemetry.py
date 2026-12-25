"""Pure unit-cost and per-hop latency estimators for voice & avatar turns."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, Field

from rag_core.models import TurnTelemetry


class LLMPricing(BaseModel, frozen=True):
    """Token pricing rates in USD per 1M tokens."""

    input_per_1m_tokens_usd: float = Field(ge=0.0)
    output_per_1m_tokens_usd: float = Field(ge=0.0)


class PricingTable(BaseModel, frozen=True):
    """Configurable per-vendor pricing rates for voice and avatar pipelines."""

    stt_per_min_usd: dict[str, float]
    tts_per_1k_chars_usd: dict[str, float]
    llm_per_1m_tokens_usd: dict[str, LLMPricing]
    runtime_per_min_usd: dict[str, float]
    avatar_per_min_usd: dict[str, float]


DEFAULT_PRICING = PricingTable(
    stt_per_min_usd={
        "deepgram-nova-3-multi": 0.0052,
        "deepgram-flux-multi": 0.0065,
    },
    tts_per_1k_chars_usd={
        "elevenlabs-flash-v2.5": 0.075,
        "elevenlabs-v4": 0.100,
    },
    llm_per_1m_tokens_usd={
        "gemini-flash": LLMPricing(
            input_per_1m_tokens_usd=0.10,
            output_per_1m_tokens_usd=0.40,
        ),
    },
    runtime_per_min_usd={
        "livekit-cloud": 0.010,
        "pipecat-cloud": 0.010,
    },
    avatar_per_min_usd={
        "tavus-cvi": 0.350,
        "none": 0.0,
    },
)


def _normalize_provider_key(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _lookup_rate(table: Mapping[str, float], provider: str, category: str) -> float:
    key = _normalize_provider_key(provider)
    if key not in table:
        raise ValueError(f"Unknown {category} provider {provider!r}")
    return table[key]


def compute_e2e_ms(
    eot_ms: float,
    asr_ms: float,
    rag_ms: float,
    llm_ttft_ms: float,
    tts_ttfb_ms: float,
    avatar_sync_ms: float = 0.0,
) -> float:
    """Sum non-negative per-hop latencies into end-to-end turn latency (ms)."""
    hops = (eot_ms, asr_ms, rag_ms, llm_ttft_ms, tts_ttfb_ms, avatar_sync_ms)
    if any(value < 0.0 for value in hops):
        raise ValueError("Latency hop values must be non-negative")
    return round(sum(hops), 3)


def estimate_turn_cost_usd(
    *,
    audio_seconds: float,
    input_tokens: int,
    output_tokens: int,
    tts_chars: int,
    provider_stack: Mapping[str, str],
    pricing: PricingTable = DEFAULT_PRICING,
) -> float:
    """Estimate USD cost for a single conversational turn across all active vendors."""
    if audio_seconds < 0.0:
        raise ValueError("audio_seconds must be non-negative")
    if input_tokens < 0 or output_tokens < 0 or tts_chars < 0:
        raise ValueError("Token and character counts must be non-negative")

    minutes = audio_seconds / 60.0
    total_usd = 0.0

    if "stt" in provider_stack:
        stt_rate = _lookup_rate(pricing.stt_per_min_usd, provider_stack["stt"], "stt")
        total_usd += minutes * stt_rate

    if "runtime" in provider_stack:
        runtime_rate = _lookup_rate(
            pricing.runtime_per_min_usd, provider_stack["runtime"], "runtime"
        )
        total_usd += minutes * runtime_rate

    if "avatar" in provider_stack and provider_stack["avatar"].strip():
        avatar_rate = _lookup_rate(
            pricing.avatar_per_min_usd, provider_stack["avatar"], "avatar"
        )
        total_usd += minutes * avatar_rate

    if "tts" in provider_stack:
        tts_rate = _lookup_rate(
            pricing.tts_per_1k_chars_usd, provider_stack["tts"], "tts"
        )
        total_usd += (tts_chars / 1000.0) * tts_rate

    if "llm" in provider_stack:
        llm_key = _normalize_provider_key(provider_stack["llm"])
        if llm_key not in pricing.llm_per_1m_tokens_usd:
            raise ValueError(f"Unknown llm provider {provider_stack['llm']!r}")
        llm_rate = pricing.llm_per_1m_tokens_usd[llm_key]
        total_usd += (input_tokens / 1_000_000.0) * llm_rate.input_per_1m_tokens_usd
        total_usd += (output_tokens / 1_000_000.0) * llm_rate.output_per_1m_tokens_usd

    return round(total_usd, 8)


def estimate_cost_per_minute_usd(
    *,
    provider_stack: Mapping[str, str],
    turns_per_minute: float = 3.0,
    avg_input_tokens_per_turn: int = 1200,
    avg_output_tokens_per_turn: int = 120,
    avg_tts_chars_per_turn: int = 320,
    pricing: PricingTable = DEFAULT_PRICING,
) -> float:
    """Estimate steady-state $/min cost for a provider stack at given turn volume."""
    if turns_per_minute < 0.0:
        raise ValueError("turns_per_minute must be non-negative")
    turn_seconds = 60.0 / turns_per_minute if turns_per_minute > 0.0 else 60.0
    if turns_per_minute == 0.0:
        return estimate_turn_cost_usd(
            audio_seconds=60.0,
            input_tokens=0,
            output_tokens=0,
            tts_chars=0,
            provider_stack=provider_stack,
            pricing=pricing,
        )
    per_turn = estimate_turn_cost_usd(
        audio_seconds=turn_seconds,
        input_tokens=avg_input_tokens_per_turn,
        output_tokens=avg_output_tokens_per_turn,
        tts_chars=avg_tts_chars_per_turn,
        provider_stack=provider_stack,
        pricing=pricing,
    )
    return round(per_turn * turns_per_minute, 6)


def build_turn_telemetry(
    *,
    turn_id: str,
    eot_ms: float,
    asr_ms: float,
    rag_ms: float,
    llm_ttft_ms: float,
    tts_ttfb_ms: float,
    avatar_sync_ms: float = 0.0,
    audio_seconds: float,
    input_tokens: int,
    output_tokens: int,
    tts_chars: int,
    provider_stack: Mapping[str, str],
    pricing: PricingTable = DEFAULT_PRICING,
) -> TurnTelemetry:
    """Construct a TurnTelemetry record with computed e2e_ms and USD cost."""
    e2e_ms = compute_e2e_ms(
        eot_ms=eot_ms,
        asr_ms=asr_ms,
        rag_ms=rag_ms,
        llm_ttft_ms=llm_ttft_ms,
        tts_ttfb_ms=tts_ttfb_ms,
        avatar_sync_ms=avatar_sync_ms,
    )
    estimated_cost_usd = estimate_turn_cost_usd(
        audio_seconds=audio_seconds,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tts_chars=tts_chars,
        provider_stack=provider_stack,
        pricing=pricing,
    )
    return TurnTelemetry(
        turn_id=turn_id,
        eot_ms=eot_ms,
        asr_ms=asr_ms,
        rag_ms=rag_ms,
        llm_ttft_ms=llm_ttft_ms,
        tts_ttfb_ms=tts_ttfb_ms,
        avatar_sync_ms=avatar_sync_ms,
        e2e_ms=e2e_ms,
        estimated_cost_usd=estimated_cost_usd,
        provider_stack=dict(provider_stack),
    )

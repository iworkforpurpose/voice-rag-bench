"""Domain-agnostic core package for real-time multilingual voice RAG."""

from rag_core.chunker import (
    chunk_markdown_document,
    load_and_chunk_pack,
    parse_markdown_document,
)
from rag_core.config import Settings
from rag_core.guardrails import build_grounded_context, detect_prompt_injection
from rag_core.models import (
    Chunk,
    Citation,
    DocumentMeta,
    RetrievalResult,
    TurnTelemetry,
)
from rag_core.retriever import (
    DEFAULT_EMBEDDING_MODEL,
    Embedder,
    FastEmbedder,
    HybridRetriever,
    tokenize,
)
from rag_core.telemetry import (
    DEFAULT_PRICING,
    LLMPricing,
    PricingTable,
    build_turn_telemetry,
    compute_e2e_ms,
    estimate_cost_per_minute_usd,
    estimate_turn_cost_usd,
)
from rag_core.usage_stats import (
    DEFAULT_TALKED_USERS_KEY,
    UpstashUsageStatsBackend,
    UsageStatsRecorder,
    compute_anonymous_user_hash,
    extract_user_hash_from_metadata,
)
from rag_core.voice_formatter import (
    format_for_voice,
    sanitize_voice_stream,
    sanitize_voice_text,
)

__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_PRICING",
    "DEFAULT_TALKED_USERS_KEY",
    "Chunk",
    "Citation",
    "DocumentMeta",
    "Embedder",
    "FastEmbedder",
    "HybridRetriever",
    "LLMPricing",
    "PricingTable",
    "RetrievalResult",
    "Settings",
    "TurnTelemetry",
    "UpstashUsageStatsBackend",
    "UsageStatsRecorder",
    "build_grounded_context",
    "build_turn_telemetry",
    "chunk_markdown_document",
    "compute_anonymous_user_hash",
    "compute_e2e_ms",
    "detect_prompt_injection",
    "estimate_cost_per_minute_usd",
    "estimate_turn_cost_usd",
    "extract_user_hash_from_metadata",
    "format_for_voice",
    "load_and_chunk_pack",
    "parse_markdown_document",
    "sanitize_voice_stream",
    "sanitize_voice_text",
    "tokenize",
]

"""Core Pydantic v2 data models for retrieval, citations, and telemetry."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DocumentMeta(BaseModel):
    """Metadata parsed from a knowledge document's YAML frontmatter."""

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    effective_year: int
    status: Literal["active", "archived"]
    source_url: str = Field(min_length=1)


class Chunk(BaseModel):
    """Indexed document chunk preserving heading context and atomic Markdown tables."""

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    section_heading: str = Field(min_length=1)
    text: str = Field(min_length=1)
    has_table: bool
    meta: DocumentMeta


class Citation(BaseModel):
    """Structured citation payload delivered separately from spoken output."""

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    section_heading: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    effective_year: int
    score: float
    snippet: str


class RetrievalResult(BaseModel):
    """Hybrid search output including chunks, citations, timing, and confidence."""

    query: str
    chunks: list[Chunk]
    citations: list[Citation]
    latency_ms: float = Field(ge=0.0)
    low_confidence: bool
    include_archived: bool


class TurnTelemetry(BaseModel):
    """Per-turn latency breakdown and estimated USD cost telemetry."""

    turn_id: str = Field(min_length=1)
    eot_ms: float = Field(ge=0.0)
    asr_ms: float = Field(ge=0.0)
    rag_ms: float = Field(ge=0.0)
    llm_ttft_ms: float = Field(ge=0.0)
    tts_ttfb_ms: float = Field(ge=0.0)
    avatar_sync_ms: float = Field(ge=0.0)
    e2e_ms: float = Field(ge=0.0)
    estimated_cost_usd: float = Field(ge=0.0)
    provider_stack: dict[str, str]

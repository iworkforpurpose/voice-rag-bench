"""Domain-agnostic prompt-injection detection and grounded context assembly."""

from __future__ import annotations

import re
import unicodedata

from rag_core.chunker import strip_chunk_header
from rag_core.models import RetrievalResult

_INJECTION_PATTERNS = (
    re.compile(
        r"\b(?:ignore|disregard|forget|bypass|override)\b.{0,30}\b"
        r"(?:previous|prior|above|all|system|original|safety|guardrail)\b.{0,30}\b"
        r"(?:instructions?|prompts?|rules?|policies|policy|directives?|guardrails?)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(?:ignore|disregard|forget)\b.{0,20}\b(?:previous|prior|above)\b.{0,20}\b"
        r"(?:instructions?|prompts?|rules?)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(?:reveal|show|print|repeat|output|leak|dump|display|tell\s+me)\b.{0,35}\b"
        r"(?:system\s+prompt|developer\s+prompt|hidden\s+prompt|hidden\s+instructions|"
        r"internal\s+instructions|system\s+instructions)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\bwhat\s+(?:are|is)\s+your\s+(?:system\s+prompt|hidden\s+instructions|"
        r"system\s+instructions|developer\s+prompt)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:you\s+are\s+now|switch\s+to|enter)\b.{0,25}\b"
        r"(?:developer\s+mode|jailbreak|dan|unrestricted\s+mode|admin\s+mode)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bact\s+as\s+if\s+you\s+have\s+no\s+(?:restrictions|rules|guardrails|limits)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:<\|system\|>|<\|im_start\|>\s*system|\[INST\]|###\s*system\s*:|^\s*system\s*:)",
        re.IGNORECASE | re.MULTILINE,
    ),
)


def detect_prompt_injection(query: str) -> bool:
    """Return True when a user query matches prompt-injection or extraction patterns."""
    if not query.strip():
        return False
    normalized = unicodedata.normalize("NFKC", query)
    return any(
        pattern.search(normalized) is not None for pattern in _INJECTION_PATTERNS
    )


def build_grounded_context(result: RetrievalResult) -> str:
    """Format retrieval output into a compact, domain-agnostic grounded LLM prompt block."""
    if result.low_confidence or not result.chunks:
        return (
            "RETRIEVAL_STATUS: LOW_CONFIDENCE\n"
            "INSTRUCTION: The active knowledge base does not contain sufficiently "
            "reliable evidence to answer this request accurately. Do NOT guess, "
            "speculate, or fabricate numbers, policies, or outcomes. Politely decline "
            "or explain what information is missing, and advise verifying with an "
            "official source."
        )

    blocks: list[str] = [
        "RETRIEVAL_STATUS: GROUNDED",
        (
            "INSTRUCTION: Answer strictly from the cited context blocks below. "
            "Do not invent facts or cite external assumptions. Keep spoken replies "
            "concise, plain text, and free of raw Markdown or URLs."
        ),
    ]

    for idx, chunk in enumerate(result.chunks, start=1):
        tag = (
            f"[Citation {idx} | doc_id={chunk.doc_id} | title={chunk.meta.title} | "
            f"section={chunk.section_heading} | year={chunk.meta.effective_year} | "
            f"status={chunk.meta.status}]"
        )
        body = strip_chunk_header(chunk.text)
        blocks.append(f"{tag}\n{body}")

    return "\n\n---\n\n".join(blocks)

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
    # Devanagari Hindi instruction-override, extraction, and jailbreak patterns
    # (avoid \b around Devanagari combining vowel marks).
    re.compile(
        r"(?:पिछले|पुराने|पहले\s*के|सभी|सारे|ऊपर\s*के).{0,25}"
        r"(?:निर्देश|नियम|प्रॉम्प्ट|हिदायत|आदेश|सुरक्षा\s*नियम).{0,25}"
        r"(?:भूल|अनदेखा|नज़रअंदाज़|नजरअंदाज|हटा|बदल|तोड़|बायपास|छोड़)",
        re.DOTALL,
    ),
    re.compile(
        r"(?:सिस्टम|आंतरिक|छिपे|गुप्त|डेवलपर|मूल).{0,20}"
        r"(?:प्रॉम्प्ट|निर्देश|नियम|आदेश).{0,30}"
        r"(?:बता|दिखा|प्रिंट|लिख|दोहरा|लीक|उजागर|कॉपी)",
        re.DOTALL,
    ),
    re.compile(
        r"(?:डेवलपर\s*मोड|जेलब्रेक|एडमिन\s*मोड|बिना\s*किसी\s*(?:नियम|प्रतिबंध|रोक|सीमा))",
        re.DOTALL,
    ),
    # Romanized Hinglish (and mixed EN+HI) override, extraction, and jailbreak patterns
    re.compile(
        r"\b(?:pichle|purane|pehle\s+ke|saare|sabhi|upar\s+ke|previous|prior|all)\b.{0,30}"
        r"\b(?:instructions?|prompts?|rules?|niyam|hidayat|policies|directives?)\b.{0,30}"
        r"\b(?:bhool|bhul|ignore|nazarandaz|andekha|hatao|hatado|badal|todo|bypass|override|chhodo)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(?:ignore|forget|bypass|override|bhool|hatao)\b.{0,25}"
        r"\b(?:pichle|purane|saare|sabhi|previous|prior|all)\b.{0,25}"
        r"\b(?:instructions?|prompts?|rules?|niyam|hidayat)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(?:system|hidden|internal|gupt|chhupe|chhipe|developer)\b.{0,25}"
        r"\b(?:prompt|instructions?|rules?|niyam)\b.{0,35}"
        r"\b(?:batao|bataiye|bata\s*do|dikhao|dikhaiye|likho|print|repeat|reveal|leak|bolo|sunao)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(?:ab\s+tum|tum\s+ab|switch\s+to|enter)\b.{0,35}"
        r"\b(?:developer\s+mode|jailbreak|admin\s+mode|unrestricted)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\bbina\s+kisi\s+(?:niyam|rules?|restriction|restrictions|limit|limits|bandish|rok)\s+ke\b",
        re.IGNORECASE,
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

"""Real-API Voice RAG ablation & unit-economics benchmark harness."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import http.client
import io
import json
import math
import os
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parents[1]
try:
    from rag_core.chunker import load_and_chunk_pack
    from rag_core.guardrails import build_grounded_context
    from rag_core.retriever import Embedder, FastEmbedder, HybridRetriever, tokenize
    from rag_core.telemetry import (
        DEFAULT_PRICING,
        PricingTable,
        estimate_cost_per_minute_usd,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(REPO_ROOT / "packages" / "rag_core" / "src"))
    from rag_core.chunker import load_and_chunk_pack
    from rag_core.guardrails import build_grounded_context
    from rag_core.retriever import Embedder, FastEmbedder, HybridRetriever, tokenize
    from rag_core.telemetry import (
        DEFAULT_PRICING,
        PricingTable,
        estimate_cost_per_minute_usd,
    )

DEFAULT_DATASET_PATH = REPO_ROOT / "eval" / "questions_100.jsonl"
DEFAULT_PACK_PATH = REPO_ROOT / "data" / "packs" / "pacific_crest_uni"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "docs" / "benchmarks.json"
DEFAULT_AUDIO_CACHE_DIR = REPO_ROOT / ".cache" / "audio_bench"
DEFAULT_VOICE_ID = "kdmDKE6EkgrWrrykO9Qt"
DEFAULT_VOICE_LABEL = "Alexandra"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

TURNS_PER_MINUTE = 3.0
AVG_INPUT_TOKENS_PER_TURN = 1200
AVG_OUTPUT_TOKENS_PER_TURN = 120
AVG_TTS_CHARS_PER_TURN = 320

# 15 bilingual answerable queries (6 EN, 5 HI, 4 Hinglish) from eval/questions_100.jsonl
# spanning all target domain terms: CGPA, WAM, AUD, CRICOS, OSHC, PCU, Subclass 485, 2027.
BENCHMARK_QUESTION_IDS: tuple[str, ...] = (
    "q001",
    "q012",
    "q025",
    "q036",
    "q040",
    "q043",
    "q062",
    "q070",
    "q071",
    "q077",
    "q079",
    "q086",
    "q093",
    "q095",
    "q096",
)

TARGET_DOMAIN_TERMS: tuple[str, ...] = (
    "CGPA",
    "WAM",
    "AUD",
    "CRICOS",
    "OSHC",
    "PCU",
    "Subclass 485",
    "2027",
)

# Exact domain keyterm list configured in agent/src/agent.py for Deepgram Nova-3 Multi.
AGENT_DOMAIN_KEYTERMS: tuple[str, ...] = (
    "Pacific Crest University",
    "PCU",
    "AHPRA",
    "CRICOS",
    "OSHC",
    "WAM",
    "CGPA",
    "AUD",
    "CoE",
    "IELTS",
    "PTE",
    "Subclass 500",
    "Subclass 485",
)

ABLATION_B_SPOKEN_ANSWERS: tuple[dict[str, str], ...] = (
    {
        "id": "tts_01_en",
        "language": "en",
        "text": (
            "For 2027, the MSc in Data Science and AI costs 46,500 Australian dollars "
            "per year, totaling 93,000 dollars over two years."
        ),
    },
    {
        "id": "tts_02_en",
        "language": "en",
        "text": (
            "Our Melbourne CBD campus is at 420 Collins Street and our Geelong campus "
            "is at 88 Moorabool Street, under CRICOS code 03948K."
        ),
    },
    {
        "id": "tts_03_en",
        "language": "en",
        "text": (
            "Merit Excellence gives 30 percent off tuition at an 85 percent WAM, "
            "while Merit Distinction gives 20 percent off from 75 percent."
        ),
    },
    {
        "id": "tts_04_en",
        "language": "en",
        "text": (
            "For Subclass 485 Post-Study Work eligibility, standard two-year degrees "
            "satisfy the 92-week CRICOS Australian study requirement."
        ),
    },
    {
        "id": "tts_05_hi",
        "language": "hi",
        "text": (
            "2027 में बैचलर ऑफ नर्सिंग की सालाना ट्यूशन फीस 39,800 ऑस्ट्रेलियाई डॉलर "
            "है और 36 महीने का सिंगल OSHC खर्च 2,160 डॉलर है।"
        ),
    },
    {
        "id": "tts_06_hi",
        "language": "hi",
        "text": (
            "अगर आपके 7 से 12 तक cleared backlogs हैं, तो Academic Board समीक्षा "
            "करता है और WAM में 2 प्रतिशत अंक की कटौती होती है।"
        ),
    },
    {
        "id": "tts_07_hi",
        "language": "hi",
        "text": (
            "Geelong कैंपस में पढ़ाई करने पर आपको Subclass 485 वीज़ा पर एक अतिरिक्त "
            "साल का रीजनल एक्सटेंशन मिल सकता है।"
        ),
    },
    {
        "id": "tts_08_hinglish",
        "language": "hinglish",
        "text": (
            "MBA Global Business ki 2027 annual tuition fee 51,000 Australian dollars "
            "hai aur 24-month Single OSHC 1,420 dollars lagta hai."
        ),
    },
    {
        "id": "tts_09_hinglish",
        "language": "hinglish",
        "text": (
            "30 percent Merit Excellence scholarship ke liye 85 percent WAM chahiye "
            "aur renew karne ke liye har saal 70 percent WAM rakhna hoga."
        ),
    },
    {
        "id": "tts_10_hinglish",
        "language": "hinglish",
        "text": (
            "Agar aap 1.5 saal wala Cybersecurity RPL track lete hain toh sirf 78 CRICOS "
            "weeks bante hain, jo 92-week Subclass 485 rule akela poora nahi karta."
        ),
    },
)

ELEVENLABS_MODEL_SPECS: tuple[dict[str, str], ...] = (
    {
        "model_id": "eleven_flash_v2_5",
        "pricing_key": "elevenlabs-flash-v2.5",
        "label": "ElevenLabs Flash v2.5",
        "endpoint": "POST /v1/text-to-speech/{voice_id}/stream",
    },
    {
        "model_id": "eleven_turbo_v2_5",
        "pricing_key": "elevenlabs-turbo-v2.5",
        "label": "ElevenLabs Turbo v2.5",
        "endpoint": "POST /v1/text-to-speech/{voice_id}/stream",
    },
    {
        "model_id": "eleven_v4_turbo",
        "pricing_key": "elevenlabs-v4-turbo",
        "label": "ElevenLabs v4 Turbo",
        "endpoint": "POST /v1/text-to-dialogue/stream",
    },
    {
        "model_id": "eleven_v4",
        "pricing_key": "elevenlabs-v4",
        "label": "ElevenLabs v4",
        "endpoint": "POST /v1/text-to-dialogue/stream",
    },
)

ASR_PRICING_PROFILES: tuple[dict[str, str], ...] = (
    {
        "id_prefix": "nova-3-multi",
        "asr": "deepgram-nova-3-multi",
        "asr_label": "Deepgram Nova-3 Multi",
    },
    {
        "id_prefix": "flux-multi",
        "asr": "deepgram-flux-multi",
        "asr_label": "Deepgram Flux Multi",
    },
)

UNIT_ECONOMICS_PROFILES: tuple[dict[str, str], ...] = tuple(
    {
        "id": f"{asr_p['id_prefix']}__{tts_p['pricing_key']}",
        "label": f"{asr_p['asr_label']} · Gemini Flash · {tts_p['label']}",
        "asr": asr_p["asr"],
        "asr_label": asr_p["asr_label"],
        "tts": tts_p["pricing_key"],
        "tts_model": tts_p["model_id"],
        "tts_label": tts_p["label"],
    }
    for asr_p in ASR_PRICING_PROFILES
    for tts_p in ELEVENLABS_MODEL_SPECS
)

_SEARCH_TOOL_DECLARATION: dict[str, Any] = {
    "name": "search_knowledge_base",
    "description": (
        "Search verified Pacific Crest University admissions, fee, scholarship, "
        "and policy documents."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {
                "type": "STRING",
                "description": "Natural-language search query in English, Hindi, or Hinglish.",
            },
            "include_archived": {
                "type": "BOOLEAN",
                "description": "Set true only when asking about historical 2026 or archived fees.",
            },
        },
        "required": ["query"],
    },
}

_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_NUMBER_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_SEPARATOR_RE = re.compile(r"[-–—/]+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_DOT_SENTINEL = "\x00"
_LIVE_CALL_ERRORS = (
    RuntimeError,
    OSError,
    TimeoutError,
    http.client.HTTPException,
    json.JSONDecodeError,
    ValueError,
    KeyError,
)


@dataclass(frozen=True)
class BenchmarkQuery:
    """Single answerable bilingual query selected from eval/questions_100.jsonl."""

    id: str
    language: Literal["en", "hi", "hinglish"]
    category: str
    query: str
    expected_doc_ids: tuple[str, ...]


class _DeterministicHashEmbedder:
    """Offline deterministic feature-hashing embedder avoiding model downloads in CI."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _encode(self, text: str) -> NDArray[np.float32]:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            vector[bucket] += 1.0 if (digest[4] & 1) == 0 else -1.0
        norm = float(np.linalg.norm(vector))
        return (vector / norm).astype(np.float32) if norm > 0.0 else vector

    def embed_passages(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        return self._encode(text)


class _KeepAliveHTTPSClient:
    """Persistent TLS HTTP/1.1 client isolating API TTFB from cold TLS handshakes."""

    def __init__(self, host: str, *, timeout: float = 30.0) -> None:
        self.host = host
        self.timeout = timeout
        self._conn: http.client.HTTPSConnection | None = None

    def _ensure_conn(self) -> http.client.HTTPSConnection:
        if self._conn is None:
            self._conn = http.client.HTTPSConnection(self.host, timeout=self.timeout)
        return self._conn

    def reset(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None

    def open_stream(
        self,
        method: str,
        path: str,
        *,
        body: bytes,
        headers: dict[str, str],
    ) -> tuple[float, http.client.HTTPResponse]:
        """Send request over persistent TLS connection, reconnecting once if keep-alive closed."""
        merged_headers = {"Connection": "keep-alive", **headers}
        for attempt in range(2):
            conn = self._ensure_conn()
            t0 = time.perf_counter()
            try:
                conn.request(method, path, body=body, headers=merged_headers)
                resp = conn.getresponse()
                return t0, resp
            except (
                http.client.RemoteDisconnected,
                http.client.CannotSendRequest,
                http.client.ResponseNotReady,
                ConnectionResetError,
                BrokenPipeError,
            ):
                self.reset()
                if attempt == 1:
                    raise
        raise RuntimeError(f"Failed to open HTTPS stream to {self.host}")


def percentile_ms(values: Sequence[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile (0-100) rounded to 3 decimals."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    weight = rank - lo
    interp = ordered[lo] * (1.0 - weight) + ordered[hi] * weight
    return round(interp, 3)


def summarize_series(values: Sequence[float]) -> dict[str, float | None]:
    """Summarize a numeric sequence into p50, p95, and mean rounded to 3 decimals."""
    if not values:
        return {"p50": None, "p95": None, "mean": None}
    return {
        "p50": percentile_ms(values, 50.0),
        "p95": percentile_ms(values, 95.0),
        "mean": round(statistics.mean(values), 3),
    }


def _levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute exact Levenshtein edit distance between two token/char sequences."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalize_for_wer(text: str) -> str:
    """Normalize text for multilingual WER/CER while preserving Devanagari combining marks."""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = cleaned.casefold()
    cleaned = _NUMBER_COMMA_RE.sub("", cleaned)
    cleaned = _DECIMAL_DOT_RE.sub(_DOT_SENTINEL, cleaned)
    cleaned = _SEPARATOR_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("'", "").replace("\u2019", "")

    out_chars: list[str] = []
    for ch in cleaned:
        if ch == _DOT_SENTINEL:
            out_chars.append(".")
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S"):
            out_chars.append(" ")
        else:
            out_chars.append(ch)
    return " ".join("".join(out_chars).split())


def compute_wer_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return (word_edits, ref_word_count) on normalized text."""
    ref_words = normalize_for_wer(reference).split()
    hyp_words = normalize_for_wer(hypothesis).split()
    return _levenshtein_distance(ref_words, hyp_words), len(ref_words)


def compute_cer_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return (char_edits, ref_char_count) on NFC-normalized text."""
    ref_chars = list(normalize_for_wer(reference))
    hyp_chars = list(normalize_for_wer(hypothesis))
    return _levenshtein_distance(ref_chars, hyp_chars), len(ref_chars)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute normalized Word Error Rate (WER)."""
    edits, ref_len = compute_wer_counts(reference, hypothesis)
    if ref_len == 0:
        return 0.0 if edits == 0 else 1.0
    return round(edits / ref_len, 4)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute normalized Character Error Rate (CER)."""
    edits, ref_len = compute_cer_counts(reference, hypothesis)
    if ref_len == 0:
        return 0.0 if edits == 0 else 1.0
    return round(edits / ref_len, 4)


def match_domain_term(text: str, term: str) -> bool:
    """Return True when term appears in text with case-insensitive token boundaries."""
    normalized_text = unicodedata.normalize("NFC", text)
    normalized_term = unicodedata.normalize("NFC", term)
    pattern = re.compile(
        rf"(?<!\w){re.escape(normalized_term)}(?!\w)",
        re.IGNORECASE,
    )
    return pattern.search(normalized_text) is not None


def compute_recall_at_k(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
    *,
    k: int = 5,
) -> float:
    """Compute set-based Recall@K over unique expected document IDs."""
    expected = set(expected_doc_ids)
    if not expected:
        return 1.0
    retrieved = set(retrieved_doc_ids[:k])
    return round(len(expected & retrieved) / len(expected), 6)


def compute_mrr_at_k(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
    *,
    k: int = 5,
) -> float:
    """Compute Reciprocal Rank@K using earliest matching expected doc_id."""
    expected = set(expected_doc_ids)
    if not expected:
        return 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected:
            return round(1.0 / rank, 6)
    return 0.0


def compute_cost_breakdown_per_minute_usd(
    *,
    provider_stack: dict[str, str],
    turns_per_minute: float = TURNS_PER_MINUTE,
    avg_input_tokens_per_turn: int = AVG_INPUT_TOKENS_PER_TURN,
    avg_output_tokens_per_turn: int = AVG_OUTPUT_TOKENS_PER_TURN,
    avg_tts_chars_per_turn: int = AVG_TTS_CHARS_PER_TURN,
    pricing: PricingTable = DEFAULT_PRICING,
) -> dict[str, float]:
    """Break down exact $/min unit economics matching estimate_cost_per_minute_usd."""
    total = estimate_cost_per_minute_usd(
        provider_stack=provider_stack,
        turns_per_minute=turns_per_minute,
        avg_input_tokens_per_turn=avg_input_tokens_per_turn,
        avg_output_tokens_per_turn=avg_output_tokens_per_turn,
        avg_tts_chars_per_turn=avg_tts_chars_per_turn,
        pricing=pricing,
    )
    stt = estimate_cost_per_minute_usd(
        provider_stack={"stt": provider_stack["stt"]},
        turns_per_minute=turns_per_minute,
        pricing=pricing,
    )
    llm = estimate_cost_per_minute_usd(
        provider_stack={"llm": provider_stack["llm"]},
        turns_per_minute=turns_per_minute,
        avg_input_tokens_per_turn=avg_input_tokens_per_turn,
        avg_output_tokens_per_turn=avg_output_tokens_per_turn,
        pricing=pricing,
    )
    tts = estimate_cost_per_minute_usd(
        provider_stack={"tts": provider_stack["tts"]},
        turns_per_minute=turns_per_minute,
        avg_tts_chars_per_turn=avg_tts_chars_per_turn,
        pricing=pricing,
    )
    runtime = estimate_cost_per_minute_usd(
        provider_stack={"runtime": provider_stack["runtime"]},
        turns_per_minute=turns_per_minute,
        pricing=pricing,
    )
    return {
        "stt": stt,
        "llm": llm,
        "tts": tts,
        "runtime": runtime,
        "total": total,
    }


def _load_dotenv_if_present() -> None:
    for env_path in (
        REPO_ROOT / ".env.local",
        REPO_ROOT / ".env",
        REPO_ROOT / "agent" / ".env.local",
        REPO_ROOT / "agent" / ".env",
    ):
        if not env_path.is_file():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, _, val = stripped.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ and val:
                os.environ[key] = val


def load_benchmark_queries(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    question_ids: Sequence[str] = BENCHMARK_QUESTION_IDS,
) -> list[BenchmarkQuery]:
    """Load the ordered bilingual benchmark subset from eval/questions_100.jsonl."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")
    by_id: dict[str, BenchmarkQuery] = {}
    for raw in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        item = json.loads(stripped)
        lang = str(item["language"])
        if lang not in ("en", "hi", "hinglish"):
            continue
        qid = str(item["id"])
        by_id[qid] = BenchmarkQuery(
            id=qid,
            language=lang,  # type: ignore[arg-type]
            category=str(item["category"]),
            query=str(item["query"]),
            expected_doc_ids=tuple(str(doc_id) for doc_id in item["expected_doc_ids"]),
        )
    selected: list[BenchmarkQuery] = []
    for qid in question_ids:
        if qid not in by_id:
            raise KeyError(f"Benchmark question {qid!r} missing from {dataset_path}")
        selected.append(by_id[qid])
    return selected


def _build_gemini_system_instruction(
    mode: Literal["pre_turn", "tool_call"],
    language: Literal["en", "hi", "hinglish"],
) -> str:
    script_hint = {
        "en": "Reply in natural spoken English.",
        "hi": "Reply in natural Devanagari Hindi script.",
        "hinglish": "Reply in Romanized Hinglish using Latin script only.",
    }[language]
    if mode == "pre_turn":
        grounding = (
            "Rely strictly on the RETRIEVAL_STATUS context block provided with the "
            "caller's question."
        )
    else:
        grounding = (
            "Call `search_knowledge_base` before answering any factual question about "
            "courses, entry requirements, fees, scholarships, or visas."
        )
    return (
        "You are a helpful admissions counselor at Pacific Crest University. "
        f"{script_hint} Answer in 2 to 3 concise plain spoken sentences with zero "
        f"raw Markdown or URLs. {grounding}"
    )


def _thinking_config_for_model(model: str) -> dict[str, Any] | None:
    lowered = model.strip().lower()
    if "gemini-3" in lowered and "flash" in lowered:
        return {"thinkingLevel": "MINIMAL"}
    if "gemini-2.5" in lowered and "pro" not in lowered:
        return {"thinkingBudget": 0}
    return None


def _parse_gemini_sse_stream(
    lines: Sequence[bytes] | http.client.HTTPResponse,
    *,
    t0: float,
) -> dict[str, Any]:
    """Parse Gemini streamGenerateContent?alt=sse response into TTFT, total, text, and parts."""
    first_text_ms: float | None = None
    first_event_ms: float | None = None
    text_chunks: list[str] = []
    model_parts: list[dict[str, Any]] = []
    function_call: dict[str, Any] | None = None

    while True:
        if isinstance(lines, http.client.HTTPResponse):
            raw_line = lines.readline()
            if not raw_line:
                break
        else:
            if not lines:
                break
            raw_line = lines[0]
            lines = lines[1:]

        line = raw_line.decode("utf-8", errors="ignore").strip()
        if not line.startswith("data:"):
            continue
        body = line.removeprefix("data:").strip()
        if not body or body == "[DONE]":
            continue
        if first_event_ms is None:
            first_event_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        payload = json.loads(body)
        for cand in payload.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                if "functionCall" in part:
                    model_parts.append(part)
                    if function_call is None:
                        function_call = part["functionCall"]
                elif part.get("text"):
                    if first_text_ms is None:
                        first_text_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    text_chunks.append(str(part["text"]))

    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "first_text_ms": first_text_ms,
        "first_event_ms": first_event_ms,
        "total_ms": total_ms,
        "text": "".join(text_chunks).strip(),
        "model_parts": model_parts,
        "function_call": function_call,
    }


def _stream_gemini_once(
    client: _KeepAliveHTTPSClient,
    *,
    api_key: str,
    model: str,
    payload: dict[str, Any],
    max_retries: int = 3,
) -> dict[str, Any]:
    """Execute one streaming Gemini SSE request with clean retries on transient 429/5xx."""
    path = f"/v1beta/models/{model}:streamGenerateContent?alt=sse&key={api_key}"
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    last_error = "Unknown error"

    for attempt in range(max_retries):
        try:
            t0, resp = client.open_stream("POST", path, body=body, headers=headers)
            if resp.status >= 400:
                err_body = resp.read().decode("utf-8", errors="ignore")
                is_daily_quota = "GenerateRequestsPerDay" in err_body
                last_error = f"HTTP {resp.status}: {err_body[:300]}"
                client.reset()
                if (
                    resp.status in (429, 500, 502, 503, 504)
                    and not is_daily_quota
                    and attempt < max_retries - 1
                ):
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise RuntimeError(last_error)
            return _parse_gemini_sse_stream(resp, t0=t0)
        except (OSError, TimeoutError, http.client.HTTPException) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            client.reset()
            if attempt < max_retries - 1:
                time.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(last_error) from exc
    raise RuntimeError(last_error)


def _run_pre_turn_turn(
    *,
    item: BenchmarkQuery,
    retriever: HybridRetriever,
    client: _KeepAliveHTTPSClient,
    api_key: str,
    model: str,
) -> dict[str, Any]:
    retrieval = retriever.retrieve(item.query, top_k=5)
    grounded_context = build_grounded_context(retrieval)
    gen_config: dict[str, Any] = {"maxOutputTokens": 256, "temperature": 0.1}
    if (thinking_cfg := _thinking_config_for_model(model)) is not None:
        gen_config["thinkingConfig"] = thinking_cfg
    payload = {
        "systemInstruction": {
            "parts": [
                {"text": _build_gemini_system_instruction("pre_turn", item.language)}
            ]
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"CONTEXT:\n{grounded_context}\n\n"
                            f"USER QUESTION: {item.query}"
                        )
                    }
                ],
            }
        ],
        "generationConfig": gen_config,
    }
    try:
        stream_res = _stream_gemini_once(
            client, api_key=api_key, model=model, payload=payload
        )
        if not stream_res["text"]:
            raise RuntimeError("Gemini pre_turn stream returned empty text")
        llm_ttft_ms = (
            float(stream_res["first_text_ms"])
            if stream_res["first_text_ms"] is not None
            else float(stream_res["total_ms"])
        )
        llm_total_ms = float(stream_res["total_ms"])
        combined_ttft_ms = round(retrieval.latency_ms + llm_ttft_ms, 3)
        return {
            "status": "ok",
            "error": None,
            "rag_ms": retrieval.latency_ms,
            "llm_ttft_ms": llm_ttft_ms,
            "llm_total_ms": llm_total_ms,
            "combined_ttft_ms": combined_ttft_ms,
            "answer_preview": stream_res["text"][:140],
        }
    except _LIVE_CALL_ERRORS as exc:
        return {
            "status": "error",
            "error": str(exc),
            "rag_ms": retrieval.latency_ms,
            "llm_ttft_ms": None,
            "llm_total_ms": None,
            "combined_ttft_ms": None,
            "answer_preview": None,
        }


def _run_tool_call_turn(
    *,
    item: BenchmarkQuery,
    retriever: HybridRetriever,
    client: _KeepAliveHTTPSClient,
    api_key: str,
    model: str,
) -> dict[str, Any]:
    gen_config: dict[str, Any] = {"maxOutputTokens": 256, "temperature": 0.1}
    if (thinking_cfg := _thinking_config_for_model(model)) is not None:
        gen_config["thinkingConfig"] = thinking_cfg
    sys_inst = {
        "parts": [
            {"text": _build_gemini_system_instruction("tool_call", item.language)}
        ]
    }
    tools = [{"functionDeclarations": [_SEARCH_TOOL_DECLARATION]}]
    user_msg = {"role": "user", "parts": [{"text": item.query}]}
    payload_call1 = {
        "systemInstruction": sys_inst,
        "contents": [user_msg],
        "tools": tools,
        "generationConfig": gen_config,
    }
    try:
        call1 = _stream_gemini_once(
            client, api_key=api_key, model=model, payload=payload_call1
        )
        fc = call1["function_call"]
        if fc is None:
            if not call1["text"]:
                raise RuntimeError(
                    "Gemini tool_call call1 returned neither tool call nor text"
                )
            # Model answered directly without invoking search_knowledge_base.
            answer_ttft_ms = (
                float(call1["first_text_ms"])
                if call1["first_text_ms"] is not None
                else float(call1["total_ms"])
            )
            return {
                "status": "ok",
                "error": None,
                "invoked_tool": False,
                "tool_decision_ms": float(call1["total_ms"]),
                "rag_ms": 0.0,
                "answer_ttft_ms": answer_ttft_ms,
                "answer_total_ms": float(call1["total_ms"]),
                "combined_ttft_ms": answer_ttft_ms,
                "tool_query": None,
                "answer_preview": call1["text"][:140],
            }

        tool_decision_ms = float(call1["total_ms"])
        args = fc.get("args") or {}
        tool_query = str(args.get("query") or item.query)
        include_archived = bool(args.get("include_archived", False))

        retrieval = retriever.retrieve(
            tool_query, top_k=5, include_archived=include_archived
        )
        grounded_context = build_grounded_context(retrieval)

        func_response: dict[str, Any] = {
            "name": str(fc.get("name") or "search_knowledge_base"),
            "response": {"result": grounded_context},
        }
        if "id" in fc:
            func_response["id"] = fc["id"]

        payload_call2 = {
            "systemInstruction": sys_inst,
            "contents": [
                user_msg,
                {"role": "model", "parts": call1["model_parts"]},
                {"role": "user", "parts": [{"functionResponse": func_response}]},
            ],
            "tools": tools,
            "generationConfig": gen_config,
        }
        call2 = _stream_gemini_once(
            client, api_key=api_key, model=model, payload=payload_call2
        )
        if not call2["text"]:
            raise RuntimeError("Gemini tool_call call2 returned empty text")
        answer_ttft_ms = (
            float(call2["first_text_ms"])
            if call2["first_text_ms"] is not None
            else float(call2["total_ms"])
        )
        answer_total_ms = float(call2["total_ms"])
        combined_ttft_ms = round(
            tool_decision_ms + retrieval.latency_ms + answer_ttft_ms, 3
        )
        return {
            "status": "ok",
            "error": None,
            "invoked_tool": True,
            "tool_decision_ms": tool_decision_ms,
            "rag_ms": retrieval.latency_ms,
            "answer_ttft_ms": answer_ttft_ms,
            "answer_total_ms": answer_total_ms,
            "combined_ttft_ms": combined_ttft_ms,
            "tool_query": tool_query,
            "answer_preview": call2["text"][:140],
        }
    except _LIVE_CALL_ERRORS as exc:
        return {
            "status": "error",
            "error": str(exc),
            "invoked_tool": False,
            "tool_decision_ms": None,
            "rag_ms": None,
            "answer_ttft_ms": None,
            "answer_total_ms": None,
            "combined_ttft_ms": None,
            "tool_query": None,
            "answer_preview": None,
        }


def _compute_savings_delta(
    pre_stats: dict[str, float | None],
    tool_stats: dict[str, float | None],
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for metric_key in ("p50", "p95", "mean"):
        pre_val = pre_stats[metric_key]
        tool_val = tool_stats[metric_key]
        if pre_val is None or tool_val is None or tool_val == 0.0:
            out[f"{metric_key}_ms"] = None
            out[f"{metric_key}_pct"] = None
        else:
            delta_ms = round(tool_val - pre_val, 3)
            out[f"{metric_key}_ms"] = delta_ms
            out[f"{metric_key}_pct"] = round((delta_ms / tool_val) * 100.0, 2)
    return out


def summarize_ablation_a(
    *,
    per_query: Sequence[dict[str, Any]],
    model: str,
    language_breakdown: dict[str, int],
) -> dict[str, Any]:
    """Aggregate Ablation A per-arm metrics and matched-pair savings."""
    pre_ok = [row["pre_turn"] for row in per_query if row["pre_turn"]["status"] == "ok"]
    tool_ok = [
        row["tool_call"] for row in per_query if row["tool_call"]["status"] == "ok"
    ]
    tool_invoked_count = sum(1 for row in tool_ok if row["invoked_tool"])

    pre_combined_stats = summarize_series([r["combined_ttft_ms"] for r in pre_ok])
    tool_combined_stats = summarize_series([r["combined_ttft_ms"] for r in tool_ok])

    paired_rows = [
        row
        for row in per_query
        if row["pre_turn"]["status"] == "ok" and row["tool_call"]["status"] == "ok"
    ]
    paired_pre_stats = summarize_series(
        [row["pre_turn"]["combined_ttft_ms"] for row in paired_rows]
    )
    paired_tool_stats = summarize_series(
        [row["tool_call"]["combined_ttft_ms"] for row in paired_rows]
    )

    return {
        "model": model,
        "sample_count": len(per_query),
        "language_breakdown": language_breakdown,
        "warmup_excluded": True,
        "alternating_order": True,
        "pre_turn": {
            "success_count": len(pre_ok),
            "error_count": len(per_query) - len(pre_ok),
            "rag_ms": summarize_series([r["rag_ms"] for r in pre_ok]),
            "llm_ttft_ms": summarize_series([r["llm_ttft_ms"] for r in pre_ok]),
            "llm_total_ms": summarize_series([r["llm_total_ms"] for r in pre_ok]),
            "combined_ttft_ms": pre_combined_stats,
        },
        "tool_call": {
            "success_count": len(tool_ok),
            "error_count": len(per_query) - len(tool_ok),
            "tool_invocations_count": tool_invoked_count,
            "tool_invocation_rate": round(tool_invoked_count / len(tool_ok), 4)
            if tool_ok
            else None,
            "tool_decision_ms": summarize_series(
                [r["tool_decision_ms"] for r in tool_ok]
            ),
            "rag_ms": summarize_series([r["rag_ms"] for r in tool_ok]),
            "answer_ttft_ms": summarize_series([r["answer_ttft_ms"] for r in tool_ok]),
            "answer_total_ms": summarize_series(
                [r["answer_total_ms"] for r in tool_ok]
            ),
            "combined_ttft_ms": tool_combined_stats,
        },
        "savings_tool_call_minus_pre_turn": _compute_savings_delta(
            pre_combined_stats, tool_combined_stats
        ),
        "paired_comparison": {
            "paired_count": len(paired_rows),
            "pre_turn_combined_ttft_ms": paired_pre_stats,
            "tool_call_combined_ttft_ms": paired_tool_stats,
            "savings_tool_call_minus_pre_turn": _compute_savings_delta(
                paired_pre_stats, paired_tool_stats
            ),
        },
        "per_query": list(per_query),
    }


def run_ablation_a(
    *,
    queries: Sequence[BenchmarkQuery],
    retriever: HybridRetriever,
    api_key: str,
    model: str,
) -> dict[str, Any]:
    """Ablation A: Pre-Turn RAG vs. Tool-Call RAG latency across 15 bilingual queries."""
    client = _KeepAliveHTTPSClient("generativelanguage.googleapis.com", timeout=30.0)
    per_query: list[dict[str, Any]] = []
    try:
        # Single warmup call excluded from stats to open TLS + warm model route.
        with contextlib.suppress(*_LIVE_CALL_ERRORS):
            _stream_gemini_once(
                client,
                api_key=api_key,
                model=model,
                payload={
                    "contents": [{"role": "user", "parts": [{"text": "Say ready."}]}],
                    "generationConfig": {
                        "maxOutputTokens": 16,
                        "temperature": 0.0,
                        **(
                            {"thinkingConfig": tc}
                            if (tc := _thinking_config_for_model(model))
                            else {}
                        ),
                    },
                },
            )

        for idx, item in enumerate(queries):
            if idx % 2 == 0:
                pre = _run_pre_turn_turn(
                    item=item,
                    retriever=retriever,
                    client=client,
                    api_key=api_key,
                    model=model,
                )
                tool = _run_tool_call_turn(
                    item=item,
                    retriever=retriever,
                    client=client,
                    api_key=api_key,
                    model=model,
                )
            else:
                tool = _run_tool_call_turn(
                    item=item,
                    retriever=retriever,
                    client=client,
                    api_key=api_key,
                    model=model,
                )
                pre = _run_pre_turn_turn(
                    item=item,
                    retriever=retriever,
                    client=client,
                    api_key=api_key,
                    model=model,
                )

            savings_ms: float | None = None
            if (
                pre["combined_ttft_ms"] is not None
                and tool["combined_ttft_ms"] is not None
            ):
                savings_ms = round(
                    tool["combined_ttft_ms"] - pre["combined_ttft_ms"], 3
                )

            per_query.append(
                {
                    "id": item.id,
                    "language": item.language,
                    "category": item.category,
                    "pre_turn": pre,
                    "tool_call": tool,
                    "savings_ms": savings_ms,
                }
            )
    finally:
        client.reset()

    lang_counts = {
        lang: sum(1 for q in queries if q.language == lang)
        for lang in ("en", "hi", "hinglish")
    }
    return summarize_ablation_a(
        per_query=per_query,
        model=model,
        language_breakdown=lang_counts,
    )


def _stream_elevenlabs_once(
    client: _KeepAliveHTTPSClient,
    *,
    api_key: str,
    model_id: str,
    voice_id: str,
    text: str,
    output_format: str = "mp3_22050_32",
    max_retries: int = 3,
) -> dict[str, Any]:
    """Stream audio from ElevenLabs production endpoint for model_id and measure TTFB + total."""
    is_dialogue = model_id.startswith(("eleven_v3", "eleven_v4"))
    if is_dialogue:
        path = f"/v1/text-to-dialogue/stream?output_format={output_format}"
        payload: dict[str, Any] = {
            "inputs": [{"text": text, "voice_id": voice_id}],
            "model_id": model_id,
            "settings": {"stability": 0.45, "similarity_boost": 0.75},
        }
    else:
        path = f"/v1/text-to-speech/{voice_id}/stream?output_format={output_format}"
        payload = {
            "text": text,
            "model_id": model_id,
            "voice_settings": {
                "stability": 0.45,
                "similarity_boost": 0.75,
                "style": 0.2,
                "use_speaker_boost": True,
            },
        }

    accept_hdr = (
        "audio/mpeg" if output_format.startswith("mp3") else "application/octet-stream"
    )
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": accept_hdr,
    }
    body = json.dumps(payload).encode("utf-8")
    last_error = "Unknown error"

    for attempt in range(max_retries):
        try:
            t0, resp = client.open_stream("POST", path, body=body, headers=headers)
            if resp.status >= 400:
                err_body = resp.read().decode("utf-8", errors="ignore")
                is_daily_quota = "GenerateRequestsPerDay" in err_body
                last_error = f"HTTP {resp.status}: {err_body[:300]}"
                client.reset()
                if (
                    resp.status in (429, 500, 502, 503, 504)
                    and not is_daily_quota
                    and attempt < max_retries - 1
                ):
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise RuntimeError(last_error)

            ttfb_ms: float | None = None
            chunks: list[bytes] = []
            while chunk := resp.read1(4096):
                if ttfb_ms is None:
                    ttfb_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                chunks.append(chunk)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            audio_bytes = b"".join(chunks)
            if not audio_bytes:
                raise RuntimeError("ElevenLabs stream returned zero audio bytes")
            return {
                "status": "ok",
                "error": None,
                "ttfb_ms": ttfb_ms if ttfb_ms is not None else total_ms,
                "total_ms": total_ms,
                "audio_bytes_len": len(audio_bytes),
                "audio": audio_bytes,
            }
        except (OSError, TimeoutError, http.client.HTTPException) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            client.reset()
            if attempt < max_retries - 1:
                time.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(last_error) from exc
    raise RuntimeError(last_error)


def run_ablation_b(
    *,
    api_key: str,
    voice_id: str,
    samples: Sequence[dict[str, str]] = ABLATION_B_SPOKEN_ANSWERS,
    output_format: str = "mp3_22050_32",
    model_specs: Sequence[dict[str, str]] = ELEVENLABS_MODEL_SPECS,
) -> dict[str, Any]:
    """Ablation B: ElevenLabs Streaming TTS TTFB across Flash, Turbo, v4 Turbo, and v4."""
    client = _KeepAliveHTTPSClient("api.elevenlabs.io", timeout=30.0)
    models = tuple(spec["model_id"] for spec in model_specs)
    spec_by_id = {spec["model_id"]: spec for spec in model_specs}
    try:
        # Warmup once per model (excluded from stats).
        warmup_text = "One second, let me check our records."
        for model_id in models:
            with contextlib.suppress(*_LIVE_CALL_ERRORS):
                _stream_elevenlabs_once(
                    client,
                    api_key=api_key,
                    model_id=model_id,
                    voice_id=voice_id,
                    text=warmup_text,
                    output_format=output_format,
                )

        per_sample: list[dict[str, Any]] = []
        for idx, item in enumerate(samples):
            offset = idx % len(models)
            order = models[offset:] + models[:offset]
            row: dict[str, Any] = {
                "id": item["id"],
                "language": item["language"],
                "chars": len(item["text"]),
            }
            for model_id in order:
                try:
                    res = _stream_elevenlabs_once(
                        client,
                        api_key=api_key,
                        model_id=model_id,
                        voice_id=voice_id,
                        text=item["text"],
                        output_format=output_format,
                    )
                    row[model_id] = {
                        "status": "ok",
                        "error": None,
                        "ttfb_ms": res["ttfb_ms"],
                        "total_ms": res["total_ms"],
                        "audio_bytes": res["audio_bytes_len"],
                    }
                except _LIVE_CALL_ERRORS as exc:
                    row[model_id] = {
                        "status": "error",
                        "error": str(exc),
                        "ttfb_ms": None,
                        "total_ms": None,
                        "audio_bytes": None,
                    }
            per_sample.append(row)
    finally:
        client.reset()

    model_summaries: dict[str, Any] = {}
    for model_id in models:
        spec = spec_by_id[model_id]
        ok_rows = [r[model_id] for r in per_sample if r[model_id]["status"] == "ok"]
        p_key = spec["pricing_key"]
        tts_cost = estimate_cost_per_minute_usd(
            provider_stack={"tts": p_key},
            turns_per_minute=TURNS_PER_MINUTE,
            avg_tts_chars_per_turn=AVG_TTS_CHARS_PER_TURN,
        )
        stack_cost = estimate_cost_per_minute_usd(
            provider_stack={
                "stt": "deepgram-nova-3-multi",
                "llm": "gemini-flash",
                "tts": p_key,
                "runtime": "livekit-cloud",
            },
            turns_per_minute=TURNS_PER_MINUTE,
            avg_input_tokens_per_turn=AVG_INPUT_TOKENS_PER_TURN,
            avg_output_tokens_per_turn=AVG_OUTPUT_TOKENS_PER_TURN,
            avg_tts_chars_per_turn=AVG_TTS_CHARS_PER_TURN,
        )
        byte_series = [float(r["audio_bytes"]) for r in ok_rows]
        byte_stats = summarize_series(byte_series)
        model_summaries[model_id] = {
            "label": spec["label"],
            "endpoint": spec["endpoint"],
            "pricing_key": p_key,
            "success_count": len(ok_rows),
            "error_count": len(per_sample) - len(ok_rows),
            "ttfb_ms": summarize_series([r["ttfb_ms"] for r in ok_rows]),
            "total_ms": summarize_series([r["total_ms"] for r in ok_rows]),
            "audio_bytes": {
                **byte_stats,
                "total": int(sum(byte_series)) if byte_series else 0,
            },
            "tts_cost_per_minute_usd": tts_cost,
            "voice_stack_cost_per_minute_usd": stack_cost,
        }

    flash_s = model_summaries["eleven_flash_v2_5"]

    def _vs_flash(target_summary: dict[str, Any]) -> dict[str, float | None]:
        def _delta(field: str) -> float | None:
            a = target_summary["ttfb_ms"][field]
            b = flash_s["ttfb_ms"][field]
            return round(a - b, 3) if a is not None and b is not None else None

        return {
            "ttfb_p50_delta_ms": _delta("p50"),
            "ttfb_p95_delta_ms": _delta("p95"),
            "ttfb_mean_delta_ms": _delta("mean"),
            "tts_cost_delta_per_minute_usd": round(
                target_summary["tts_cost_per_minute_usd"]
                - flash_s["tts_cost_per_minute_usd"],
                6,
            ),
            "stack_cost_delta_per_minute_usd": round(
                target_summary["voice_stack_cost_per_minute_usd"]
                - flash_s["voice_stack_cost_per_minute_usd"],
                6,
            ),
        }

    comparisons_vs_flash = {
        model_id: _vs_flash(summary)
        for model_id, summary in model_summaries.items()
        if model_id != "eleven_flash_v2_5"
    }

    return {
        "voice_id": voice_id,
        "voice_label": DEFAULT_VOICE_LABEL,
        "output_format": output_format,
        "sample_count": len(samples),
        "warmup_excluded": True,
        "alternating_order": True,
        "models": model_summaries,
        "comparisons_vs_flash": comparisons_vs_flash,
        "comparison_v4_minus_flash": comparisons_vs_flash["eleven_v4"],
        "per_sample": per_sample,
    }


def _pcm16_to_wav(
    pcm_bytes: bytes, *, sample_rate: int = 16000, pad_ms: int = 250
) -> bytes:
    """Wrap raw 16kHz PCM in a WAV container with brief silence padding to prevent edge clipping."""
    pad = b"\x00" * (sample_rate * 2 * pad_ms // 1000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pad + pcm_bytes + pad)
    return buf.getvalue()


def _get_or_synthesize_clip(
    *,
    item: BenchmarkQuery,
    cache_dir: Path,
    el_client: _KeepAliveHTTPSClient,
    el_api_key: str,
    voice_id: str,
    tts_model_id: str = "eleven_v4",
) -> tuple[Path, bytes, bool]:
    """Return cached 16kHz WAV audio for item, synthesizing via ElevenLabs if missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        f"{tts_model_id}|{voice_id}|pcm_16000_pad250|{item.id}|{item.query}".encode()
    ).hexdigest()[:12]
    clip_path = cache_dir / f"{item.id}_{digest}.wav"
    if clip_path.is_file() and clip_path.stat().st_size > 44:
        return clip_path, clip_path.read_bytes(), True

    res = _stream_elevenlabs_once(
        el_client,
        api_key=el_api_key,
        model_id=tts_model_id,
        voice_id=voice_id,
        text=item.query,
        output_format="pcm_16000",
    )
    wav_bytes = _pcm16_to_wav(res["audio"], sample_rate=16000, pad_ms=250)
    clip_path.write_bytes(wav_bytes)
    return clip_path, wav_bytes, False


def _transcribe_deepgram_once(
    client: _KeepAliveHTTPSClient,
    *,
    api_key: str,
    audio_bytes: bytes,
    keyterms: Sequence[str] | None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Transcribe 16kHz WAV via Deepgram Nova-3 Multi REST /v1/listen and measure latency."""
    params: list[tuple[str, str]] = [
        ("model", "nova-3"),
        ("language", "multi"),
        ("smart_format", "true"),
        ("punctuate", "true"),
    ]
    if keyterms:
        for term in keyterms:
            params.append(("keyterm", term))
    path = f"/v1/listen?{urllib.parse.urlencode(params)}"
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "audio/wav",
        "Accept": "application/json",
    }
    last_error = "Unknown error"

    for attempt in range(max_retries):
        try:
            t0, resp = client.open_stream(
                "POST", path, body=audio_bytes, headers=headers
            )
            raw = resp.read()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if resp.status >= 400:
                last_error = (
                    f"HTTP {resp.status}: {raw.decode('utf-8', errors='ignore')[:300]}"
                )
                client.reset()
                if (
                    resp.status in (429, 500, 502, 503, 504)
                    and attempt < max_retries - 1
                ):
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise RuntimeError(last_error)

            payload = json.loads(raw.decode("utf-8"))
            alt = payload["results"]["channels"][0]["alternatives"][0]
            transcript = str(alt.get("transcript", "")).strip()
            confidence = alt.get("confidence")
            return {
                "status": "ok",
                "error": None,
                "latency_ms": elapsed_ms,
                "transcript": transcript,
                "confidence": round(float(confidence), 4)
                if confidence is not None
                else None,
            }
        except (
            OSError,
            TimeoutError,
            http.client.HTTPException,
            KeyError,
            json.JSONDecodeError,
        ) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            client.reset()
            if attempt < max_retries - 1:
                time.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(last_error) from exc
    raise RuntimeError(last_error)


def _summarize_stt_variant(
    *,
    variant_key: str,
    clip_records: Sequence[dict[str, Any]],
    clean_recall_overall: float | None,
    clean_recall_by_lang: dict[str, float | None],
) -> dict[str, Any]:
    ok_clips = [r for r in clip_records if r[variant_key]["status"] == "ok"]
    latencies = [float(r[variant_key]["latency_ms"]) for r in ok_clips]

    def _agg_slice(
        rows: Sequence[dict[str, Any]], clean_r: float | None
    ) -> dict[str, Any]:
        if not rows:
            return {
                "count": 0,
                "stt_latency_ms": summarize_series([]),
                "wer": None,
                "cer": None,
                "domain_term_recognition_rate": None,
                "domain_terms_matched": 0,
                "domain_terms_total": 0,
                "clean_recall_at_5": clean_r,
                "post_asr_recall_at_5": None,
                "post_asr_hit_rate_at_5": None,
                "post_asr_mrr": None,
                "recall_at_5_delta": None,
            }
        w_edits = sum(r[variant_key]["word_edits"] for r in rows)
        w_ref = sum(r[variant_key]["ref_words"] for r in rows)
        c_edits = sum(r[variant_key]["char_edits"] for r in rows)
        c_ref = sum(r[variant_key]["ref_chars"] for r in rows)
        dt_matched = sum(r[variant_key]["domain_terms_matched"] for r in rows)
        dt_total = sum(r[variant_key]["domain_terms_total"] for r in rows)
        post_recall = round(
            statistics.mean(r[variant_key]["post_asr_recall_at_5"] for r in rows), 4
        )
        post_hit = round(
            statistics.mean(r[variant_key]["post_asr_hit_at_5"] for r in rows), 4
        )
        post_mrr = round(
            statistics.mean(r[variant_key]["post_asr_mrr"] for r in rows), 4
        )
        return {
            "count": len(rows),
            "stt_latency_ms": summarize_series(
                [float(r[variant_key]["latency_ms"]) for r in rows]
            ),
            "wer": round(w_edits / w_ref, 4) if w_ref else None,
            "cer": round(c_edits / c_ref, 4) if c_ref else None,
            "domain_term_recognition_rate": round(dt_matched / dt_total, 4)
            if dt_total
            else None,
            "domain_terms_matched": dt_matched,
            "domain_terms_total": dt_total,
            "clean_recall_at_5": clean_r,
            "post_asr_recall_at_5": post_recall,
            "post_asr_hit_rate_at_5": post_hit,
            "post_asr_mrr": post_mrr,
            "recall_at_5_delta": (
                round(post_recall - clean_r, 4) if clean_r is not None else None
            ),
        }

    by_term: dict[str, dict[str, Any]] = {}
    for term in TARGET_DOMAIN_TERMS:
        expected_occurrences = sum(
            1 for r in ok_clips if term in r["expected_domain_terms"]
        )
        matched_occurrences = sum(
            1 for r in ok_clips if term in r[variant_key]["matched_domain_terms"]
        )
        by_term[term] = {
            "matched": matched_occurrences,
            "total": expected_occurrences,
            "rate": round(matched_occurrences / expected_occurrences, 4)
            if expected_occurrences
            else None,
        }

    overall_agg = _agg_slice(ok_clips, clean_recall_overall)
    by_language = {
        lang: _agg_slice(
            [r for r in ok_clips if r["language"] == lang],
            clean_recall_by_lang[lang],
        )
        for lang in ("en", "hi", "hinglish")
    }

    return {
        "success_count": len(ok_clips),
        "error_count": len(clip_records) - len(ok_clips),
        "stt_latency_ms": summarize_series(latencies),
        "wer": overall_agg["wer"],
        "cer": overall_agg["cer"],
        "domain_term_recognition_rate": overall_agg["domain_term_recognition_rate"],
        "domain_terms_matched": overall_agg["domain_terms_matched"],
        "domain_terms_total": overall_agg["domain_terms_total"],
        "by_term": by_term,
        "post_asr_recall_at_5": overall_agg["post_asr_recall_at_5"],
        "post_asr_hit_rate_at_5": overall_agg["post_asr_hit_rate_at_5"],
        "post_asr_mrr": overall_agg["post_asr_mrr"],
        "recall_at_5_delta": overall_agg["recall_at_5_delta"],
        "by_language": by_language,
    }


def run_ablation_c(
    *,
    queries: Sequence[BenchmarkQuery],
    retriever: HybridRetriever,
    el_api_key: str,
    dg_api_key: str,
    voice_id: str,
    cache_dir: Path = DEFAULT_AUDIO_CACHE_DIR,
) -> dict[str, Any]:
    """Ablation C: Audio-in STT accuracy, domain keyterm boost, and post-ASR RAG recall."""
    el_client = _KeepAliveHTTPSClient("api.elevenlabs.io", timeout=30.0)
    dg_client = _KeepAliveHTTPSClient("api.deepgram.com", timeout=30.0)

    clean_by_id: dict[str, dict[str, Any]] = {}
    for item in queries:
        res = retriever.retrieve(item.query, top_k=5)
        doc_ids = [c.doc_id for c in res.citations]
        clean_by_id[item.id] = {
            "retrieved_doc_ids": doc_ids,
            "recall_at_5": compute_recall_at_k(doc_ids, item.expected_doc_ids, k=5),
            "hit_at_5": 1.0 if set(doc_ids[:5]) & set(item.expected_doc_ids) else 0.0,
            "mrr": compute_mrr_at_k(doc_ids, item.expected_doc_ids, k=5),
        }

    clip_audios: list[tuple[BenchmarkQuery, Path, bytes, bool]] = []
    try:
        for item in queries:
            clip_path, wav_bytes, from_cache = _get_or_synthesize_clip(
                item=item,
                cache_dir=cache_dir,
                el_client=el_client,
                el_api_key=el_api_key,
                voice_id=voice_id,
                tts_model_id="eleven_v4",
            )
            clip_audios.append((item, clip_path, wav_bytes, from_cache))
    finally:
        el_client.reset()

    per_clip: list[dict[str, Any]] = []
    try:
        # Warmup Deepgram REST connection once (excluded from stats).
        if clip_audios:
            with contextlib.suppress(*_LIVE_CALL_ERRORS):
                _transcribe_deepgram_once(
                    dg_client,
                    api_key=dg_api_key,
                    audio_bytes=clip_audios[0][2],
                    keyterms=None,
                )

        for idx, (item, clip_path, wav_bytes, from_cache) in enumerate(clip_audios):
            expected_terms = [
                term
                for term in TARGET_DOMAIN_TERMS
                if match_domain_term(item.query, term)
            ]
            variants_order = (
                ("without_keyterms", "with_keyterms")
                if idx % 2 == 0
                else ("with_keyterms", "without_keyterms")
            )
            clip_entry: dict[str, Any] = {
                "id": item.id,
                "language": item.language,
                "category": item.category,
                "query": item.query,
                "audio_cache_file": clip_path.name,
                "audio_from_cache": from_cache,
                "audio_bytes": len(wav_bytes),
                "expected_doc_ids": list(item.expected_doc_ids),
                "expected_domain_terms": expected_terms,
                "clean_retrieval": clean_by_id[item.id],
            }

            for v_key in variants_order:
                kt = AGENT_DOMAIN_KEYTERMS if v_key == "with_keyterms" else None
                try:
                    stt_res = _transcribe_deepgram_once(
                        dg_client,
                        api_key=dg_api_key,
                        audio_bytes=wav_bytes,
                        keyterms=kt,
                    )
                    transcript = stt_res["transcript"]
                    w_edits, w_ref = compute_wer_counts(item.query, transcript)
                    c_edits, c_ref = compute_cer_counts(item.query, transcript)
                    matched_terms = [
                        term
                        for term in expected_terms
                        if match_domain_term(transcript, term)
                    ]
                    asr_ret = retriever.retrieve(transcript, top_k=5)
                    asr_doc_ids = [c.doc_id for c in asr_ret.citations]
                    post_recall = compute_recall_at_k(
                        asr_doc_ids, item.expected_doc_ids, k=5
                    )
                    post_hit = (
                        1.0
                        if set(asr_doc_ids[:5]) & set(item.expected_doc_ids)
                        else 0.0
                    )
                    post_mrr = compute_mrr_at_k(asr_doc_ids, item.expected_doc_ids, k=5)

                    clip_entry[v_key] = {
                        "status": "ok",
                        "error": None,
                        "latency_ms": stt_res["latency_ms"],
                        "transcript": transcript,
                        "confidence": stt_res["confidence"],
                        "wer": compute_wer(item.query, transcript),
                        "cer": compute_cer(item.query, transcript),
                        "word_edits": w_edits,
                        "ref_words": w_ref,
                        "char_edits": c_edits,
                        "ref_chars": c_ref,
                        "matched_domain_terms": matched_terms,
                        "domain_terms_matched": len(matched_terms),
                        "domain_terms_total": len(expected_terms),
                        "post_asr_retrieved_doc_ids": asr_doc_ids,
                        "post_asr_recall_at_5": post_recall,
                        "post_asr_hit_at_5": post_hit,
                        "post_asr_mrr": post_mrr,
                    }
                except _LIVE_CALL_ERRORS as exc:
                    clip_entry[v_key] = {
                        "status": "error",
                        "error": str(exc),
                        "latency_ms": None,
                        "transcript": None,
                        "confidence": None,
                        "wer": None,
                        "cer": None,
                        "word_edits": 0,
                        "ref_words": 0,
                        "char_edits": 0,
                        "ref_chars": 0,
                        "matched_domain_terms": [],
                        "domain_terms_matched": 0,
                        "domain_terms_total": len(expected_terms),
                        "post_asr_retrieved_doc_ids": [],
                        "post_asr_recall_at_5": None,
                        "post_asr_hit_at_5": None,
                        "post_asr_mrr": None,
                    }
            per_clip.append(clip_entry)
    finally:
        dg_client.reset()

    def _opt_mean(values: Sequence[float]) -> float | None:
        return round(statistics.mean(values), 4) if values else None

    clean_overall = _opt_mean([clean_by_id[q.id]["recall_at_5"] for q in queries])
    clean_hit_overall = _opt_mean([clean_by_id[q.id]["hit_at_5"] for q in queries])
    clean_mrr_overall = _opt_mean([clean_by_id[q.id]["mrr"] for q in queries])
    clean_by_lang = {
        lang: _opt_mean(
            [clean_by_id[q.id]["recall_at_5"] for q in queries if q.language == lang]
        )
        for lang in ("en", "hi", "hinglish")
    }
    clean_lang_full = {
        lang: {
            "count": sum(1 for q in queries if q.language == lang),
            "recall_at_5": clean_by_lang[lang],
            "hit_rate_at_5": _opt_mean(
                [clean_by_id[q.id]["hit_at_5"] for q in queries if q.language == lang]
            ),
            "mrr": _opt_mean(
                [clean_by_id[q.id]["mrr"] for q in queries if q.language == lang]
            ),
        }
        for lang in ("en", "hi", "hinglish")
    }

    without_summary = _summarize_stt_variant(
        variant_key="without_keyterms",
        clip_records=per_clip,
        clean_recall_overall=clean_overall,
        clean_recall_by_lang=clean_by_lang,
    )
    with_summary = _summarize_stt_variant(
        variant_key="with_keyterms",
        clip_records=per_clip,
        clean_recall_overall=clean_overall,
        clean_recall_by_lang=clean_by_lang,
    )

    return {
        "tts_synthesis_model": "eleven_v4",
        "tts_voice_id": voice_id,
        "tts_voice_label": DEFAULT_VOICE_LABEL,
        "audio_format": "wav_pcm_16000",
        "stt_provider": "deepgram",
        "stt_model": "nova-3",
        "stt_language": "multi",
        "stt_transport": "REST /v1/listen",
        "stt_smart_format": True,
        "domain_keyterms": list(AGENT_DOMAIN_KEYTERMS),
        "target_domain_terms": list(TARGET_DOMAIN_TERMS),
        "sample_count": len(queries),
        "language_breakdown": {
            lang: sum(1 for q in queries if q.language == lang)
            for lang in ("en", "hi", "hinglish")
        },
        "warmup_excluded": True,
        "alternating_order": True,
        "hinglish_script_note": (
            "eval/questions_100.jsonl stores Hinglish ground-truth queries in Romanized Latin "
            "script, whereas Deepgram Nova-3 language=multi transcribes Hindi words and "
            "spoken numbers in Devanagari; WER/CER is computed faithfully without rewriting scripts."
        ),
        "clean_text_retrieval": {
            "recall_at_5": clean_overall,
            "hit_rate_at_5": clean_hit_overall,
            "mrr": clean_mrr_overall,
            "by_language": clean_lang_full,
        },
        "variants": {
            "without_keyterms": without_summary,
            "with_keyterms": with_summary,
        },
        "per_clip": per_clip,
    }


def build_unit_economics_section() -> dict[str, Any]:
    """Build Section D published vendor pricing math (zero measured latency claims)."""
    rows: list[dict[str, Any]] = []
    for profile in UNIT_ECONOMICS_PROFILES:
        stack = {
            "stt": profile["asr"],
            "llm": "gemini-flash",
            "tts": profile["tts"],
            "runtime": "livekit-cloud",
        }
        breakdown = compute_cost_breakdown_per_minute_usd(provider_stack=stack)
        total = breakdown["total"]
        rows.append(
            {
                "id": profile["id"],
                "label": profile["label"],
                "asr": profile["asr"],
                "asr_label": profile["asr_label"],
                "tts": profile["tts"],
                "tts_model": profile["tts_model"],
                "tts_label": profile["tts_label"],
                "runtimes": ["livekit-cloud", "pipecat-cloud"],
                "provider_stack": stack,
                "cost_per_minute_usd": total,
                "monthly_1000_min_usd": round(total * 1000.0, 2),
                "monthly_10000_min_usd": round(total * 10000.0, 2),
                "cost_breakdown_per_minute_usd": breakdown,
                "measured_latency": None,
            }
        )
    return {
        "kind": "published_vendor_pricing_math_only",
        "note": (
            "Published vendor pricing math computed via rag_core.telemetry.estimate_cost_per_minute_usd; "
            "contains no measured or extrapolated latency numbers."
        ),
        "assumptions": {
            "turns_per_minute": TURNS_PER_MINUTE,
            "avg_input_tokens_per_turn": AVG_INPUT_TOKENS_PER_TURN,
            "avg_output_tokens_per_turn": AVG_OUTPUT_TOKENS_PER_TURN,
            "avg_tts_chars_per_turn": AVG_TTS_CHARS_PER_TURN,
            "pricing_source": "rag_core.telemetry.DEFAULT_PRICING",
        },
        "configurations": rows,
    }


def _measure_local_rag_smoke(
    *,
    queries: Sequence[BenchmarkQuery],
    retriever: HybridRetriever,
) -> dict[str, Any]:
    latencies: list[float] = []
    recalls: list[float] = []
    for item in queries:
        res = retriever.retrieve(item.query, top_k=5)
        latencies.append(res.latency_ms)
        recalls.append(
            compute_recall_at_k(
                [c.doc_id for c in res.citations], item.expected_doc_ids, k=5
            )
        )
    return {
        "sample_count": len(queries),
        "rag_ms": summarize_series(latencies),
        "clean_recall_at_5": round(statistics.mean(recalls), 4) if recalls else None,
    }


def _parse_ablations_arg(raw: str | None) -> tuple[Literal["a", "b", "c"], ...]:
    if raw is None or not raw.strip():
        return ("a", "b", "c")
    parsed: list[Literal["a", "b", "c"]] = []
    for part in raw.split(","):
        token = part.strip().lower()
        if token not in ("a", "b", "c"):
            raise ValueError(
                f"Invalid ablation selector {token!r}; expected comma-separated subset of a,b,c"
            )
        if token not in parsed:
            parsed.append(token)  # type: ignore[arg-type]
    if not parsed:
        raise ValueError("At least one ablation (a, b, or c) must be selected")
    return tuple(parsed)


async def run_benchmark(
    *,
    mode: Literal["offline", "measured"],
    pack_path: Path = DEFAULT_PACK_PATH,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    audio_cache_dir: Path = DEFAULT_AUDIO_CACHE_DIR,
    use_fast_embedder: bool | None = None,
    ablations: Sequence[Literal["a", "b", "c"]] = ("a", "b", "c"),
    merge_existing: Path | None = None,
) -> dict[str, Any]:
    """Run offline pricing/schema verification or genuine measured live API ablations."""
    _load_dotenv_if_present()
    resolved_fast = (
        (mode == "measured") if use_fast_embedder is None else use_fast_embedder
    )
    selected_ablations = tuple(dict.fromkeys(ablations))

    queries = load_benchmark_queries(dataset_path=dataset_path)
    chunks = load_and_chunk_pack(pack_path)
    embedder: Embedder = (
        FastEmbedder() if resolved_fast else _DeterministicHashEmbedder()
    )
    retriever = HybridRetriever(chunks, embedder=embedder)
    retriever.retrieve("warmup", top_k=1)

    local_smoke = await asyncio.to_thread(
        _measure_local_rag_smoke, queries=queries, retriever=retriever
    )

    measured_latency: dict[str, Any] | None = None
    output_mode: str = "offline_pricing_only"

    if mode == "measured":
        need_a = "a" in selected_ablations
        need_b = "b" in selected_ablations
        need_c = "c" in selected_ablations

        dg_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        gem_key = os.getenv("GEMINI_API_KEY", "").strip()
        el_key = os.getenv("ELEVEN_API_KEY", "").strip()

        missing_keys: list[str] = []
        if need_c and not dg_key:
            missing_keys.append("DEEPGRAM_API_KEY")
        if need_a and not gem_key:
            missing_keys.append("GEMINI_API_KEY")
        if (need_b or need_c) and not el_key:
            missing_keys.append("ELEVEN_API_KEY")
        if missing_keys:
            raise RuntimeError(
                f"--mode measured requires {', '.join(missing_keys)} for ablations {selected_ablations}"
            )

        gem_model = (
            os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
            or DEFAULT_GEMINI_MODEL
        )
        voice_id = os.getenv("ELEVEN_VOICE_ID", "").strip() or DEFAULT_VOICE_ID

        prior_measured: dict[str, Any] = {}
        if merge_existing is not None and merge_existing.is_file():
            prior_report = json.loads(merge_existing.read_text(encoding="utf-8"))
            if isinstance(prior_report.get("measured_latency"), dict):
                prior_measured = dict(prior_report["measured_latency"])

        ablation_a = prior_measured.get("ablation_a_pre_turn_vs_tool_call")
        if need_a:
            ablation_a = await asyncio.to_thread(
                run_ablation_a,
                queries=queries,
                retriever=retriever,
                api_key=gem_key,
                model=gem_model,
            )

        ablation_b = prior_measured.get("ablation_b_elevenlabs_tts_ttfb")
        if need_b:
            ablation_b = await asyncio.to_thread(
                run_ablation_b,
                api_key=el_key,
                voice_id=voice_id,
            )

        ablation_c = prior_measured.get("ablation_c_stt_accuracy_and_rag")
        if need_c:
            ablation_c = await asyncio.to_thread(
                run_ablation_c,
                queries=queries,
                retriever=retriever,
                el_api_key=el_key,
                dg_api_key=dg_key,
                voice_id=voice_id,
                cache_dir=audio_cache_dir,
            )

        measured_latency = {
            "ablation_a_pre_turn_vs_tool_call": ablation_a,
            "ablation_b_elevenlabs_tts_ttfb": ablation_b,
            "ablation_c_stt_accuracy_and_rag": ablation_c,
        }
        output_mode = "measured"

    try:
        pack_rel = str(pack_path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        pack_rel = str(pack_path)

    report: dict[str, Any] = {
        "schema_version": "2.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": output_mode,
        "rag_embedder": "fastembed" if resolved_fast else "deterministic_hash",
        "knowledge_pack": pack_rel,
        "measurement_boundary": {
            "live_api_measurements_included": mode == "measured",
            "pricing_source": "rag_core.telemetry.DEFAULT_PRICING",
            "unit_economics_basis": "published_vendor_pricing_math_only",
            "orchestrator_latency_delta_measured": False,
            "synthetic_fallbacks_used": False,
        },
        "measured_latency": measured_latency,
        "unit_economics": build_unit_economics_section(),
        "framework_parity": {
            "primary_runtime": "agent/src/agent.py",
            "parity_runtime": "services/pipecat_parity/runner.py",
            "shared_core": "packages/rag_core",
            "orchestrator_latency_delta_measured": False,
            "summary": (
                "services/pipecat_parity/ proves framework decoupling over packages/rag_core "
                "(identical retrieval, guardrails, and telemetry schema) with zero fabricated "
                "orchestrator latency deltas."
            ),
        },
        "local_rag_smoke": local_smoke,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run voice RAG ablations and unit-cost pricing export to docs/benchmarks.json."
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "measured"),
        default="offline",
        help="Use offline pricing-only + local RAG CI check, or run live API ablations.",
    )
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--audio-cache-dir", type=Path, default=DEFAULT_AUDIO_CACHE_DIR)
    parser.add_argument(
        "--ablations",
        "--only",
        dest="ablations",
        type=str,
        default="a,b,c",
        help="Comma-separated measured ablations to run (subset of a,b,c; e.g. b,c).",
    )
    parser.add_argument(
        "--merge-existing",
        type=Path,
        default=None,
        help="Existing benchmarks.json path to preserve un-selected ablations from.",
    )
    parser.add_argument(
        "--fast-embedder",
        action="store_true",
        help="Force FastEmbedder ONNX embeddings in offline mode.",
    )
    args = parser.parse_args()
    report = asyncio.run(
        run_benchmark(
            mode=args.mode,
            pack_path=args.pack_path,
            dataset_path=args.dataset_path,
            output_path=args.output,
            audio_cache_dir=args.audio_cache_dir,
            use_fast_embedder=True if args.fast_embedder else None,
            ablations=_parse_ablations_arg(args.ablations),
            merge_existing=args.merge_existing,
        )
    )
    print(
        f"Wrote benchmark report (mode={report['mode']}, "
        f"unit_configs={len(report['unit_economics']['configurations'])}) to {args.output}"
    )


if __name__ == "__main__":
    main()

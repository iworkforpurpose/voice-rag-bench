"""Entity-locked semantic audio cache shared across voice runtimes."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import http.client
import json
import logging
import queue
import re
import sqlite3
import ssl
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from rag_core.guardrails import detect_prompt_injection
from rag_core.models import Chunk, Citation
from rag_core.retriever import Embedder, _l2_normalize_1d

if TYPE_CHECKING:
    from rag_core.config import Settings

logger = logging.getLogger(__name__)

LangScript = Literal["hi", "hinglish", "en"]

DEFAULT_REDIS_KEY_PREFIX = "vrb:scache:v1"
DEFAULT_BUCKET_MAX_ENTRIES = 4
DEFAULT_CACHE_TTL_SECONDS = 604_800
DEFAULT_REDIS_TIMEOUT_MS = 750
_WRITE_QUEUE_MAXSIZE = 64

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")
_DEVANAGARI_DIGITS_TRANS = str.maketrans("०१२३४५६७८९", "0123456789")
_WORD_CHAR_CLASS = r"[^\W_]"
_TOKEN_EXTRACT_RE = re.compile(
    r"(?:[^\W_]|[\u0900-\u0903\u093a-\u094f\u0951-\u0957\u0962-\u0963])+"
)
_TIER_RE = re.compile(r"\btier[-\s]*(1|2|3|4|one|two|three|four)\b", re.IGNORECASE)
_PERCENT_RE = re.compile(
    r"([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)\s*(?:%|percent\b|प्रतिशत)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![A-Za-z])([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)(?![A-Za-z])")
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")

_HINGLISH_MARKERS = frozenset(
    {
        "aur",
        "banega",
        "bata",
        "bataiye",
        "batao",
        "batayein",
        "bhi",
        "chahie",
        "chahiye",
        "chalta",
        "deni",
        "farak",
        "ghante",
        "haan",
        "hai",
        "hain",
        "hisaab",
        "hoga",
        "hogi",
        "honge",
        "iska",
        "iske",
        "iski",
        "isme",
        "kab",
        "kahan",
        "kaisa",
        "kaise",
        "kaisi",
        "karke",
        "karna",
        "karne",
        "karta",
        "karti",
        "karun",
        "kaun",
        "kaunse",
        "ke",
        "kharcha",
        "ki",
        "kitna",
        "kitne",
        "kitni",
        "ko",
        "kya",
        "kyu",
        "kyun",
        "kyunki",
        "lagta",
        "lagte",
        "lagti",
        "lagega",
        "liye",
        "mein",
        "milega",
        "milegi",
        "milenge",
        "milta",
        "milti",
        "mujhe",
        "nahi",
        "nahin",
        "paane",
        "padega",
        "padhai",
        "padhne",
        "pe",
        "poori",
        "sakta",
        "sakte",
        "sakti",
        "se",
        "toh",
        "uska",
        "uske",
        "uski",
        "usme",
        "wala",
        "wale",
        "wali",
        "woh",
        "yeh",
        "zaroori",
    }
)

_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "fifteen": "15",
    "twenty": "20",
    "thirty": "30",
    "fifty": "50",
}

_TIER_WORD_MAP = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
}

_ARCHIVED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\barchived\b", re.IGNORECASE),
    re.compile(r"\barchive\b", re.IGNORECASE),
    re.compile(r"\bhistorical\b", re.IGNORECASE),
    re.compile(r"\bprevious\s+year\b", re.IGNORECASE),
    re.compile(r"\bprior\s+year\b", re.IGNORECASE),
    re.compile(r"\blast\s+year\b", re.IGNORECASE),
    re.compile(r"\bsuperseded\b", re.IGNORECASE),
    re.compile(r"\boutdated\b", re.IGNORECASE),
)

_FOLLOWUP_PHRASES: tuple[str, ...] = (
    "what about",
    "how about",
    "tell me more",
    "what else",
)

# Lowercase referential pronouns / follow-up markers. All-caps tokens such as "IT"
# are intentionally excluded so acronyms like "Master of Cybersecurity & IT" pass.
_FOLLOWUP_LOWER_WORDS = frozenset(
    {
        "it",
        "its",
        "that",
        "this",
        "they",
        "them",
        "their",
        "those",
        "these",
        "same",
        "also",
        "uska",
        "uske",
        "uski",
        "usme",
        "woh",
        "wo",
        "iska",
        "iske",
        "iski",
        "isme",
        "yeh",
        "ye",
        "bhi",
        "उसका",
        "उसके",
        "उसकी",
        "उसमें",
        "वह",
        "इसका",
        "इसके",
        "इसकी",
        "इसमें",
        "यह",
        "वही",
        "भी",
    }
)

# Language-level framing/question words (domain-agnostic) ignored during slot checks.
_GENERIC_QUERY_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "all",
        "an",
        "and",
        "any",
        "approx",
        "approximate",
        "approximately",
        "are",
        "as",
        "at",
        "be",
        "between",
        "by",
        "can",
        "compare",
        "compared",
        "could",
        "did",
        "do",
        "does",
        "each",
        "every",
        "for",
        "from",
        "get",
        "give",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "know",
        "many",
        "me",
        "much",
        "my",
        "need",
        "needed",
        "no",
        "not",
        "of",
        "on",
        "or",
        "per",
        "please",
        "tell",
        "than",
        "the",
        "there",
        "to",
        "versus",
        "vs",
        "was",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "है",
        "हैं",
        "हूँ",
        "हो",
        "का",
        "की",
        "के",
        "को",
        "में",
        "से",
        "पर",
        "और",
        "या",
        "क्या",
        "कब",
        "कहाँ",
        "कौन",
        "कैसे",
        "कितना",
        "कितनी",
        "कितने",
        "अगर",
        "तो",
        "लिए",
        "मिल",
        "मिलता",
        "मिलती",
        "मिलेगा",
        "मिलेगी",
        "सकता",
        "सकते",
        "सकती",
        "होता",
        "होती",
        "होगा",
        "होगी",
        "होने",
        "होनी",
        "आवश्यक",
        "जरूरी",
        "ज़रूरी",
        "चाहिए",
        "बताओ",
        "बताइए",
        "वाला",
        "वाले",
        "वाली",
        "hai",
        "hain",
        "ka",
        "ki",
        "ke",
        "ko",
        "mein",
        "se",
        "pe",
        "par",
        "aur",
        "kya",
        "kab",
        "kahan",
        "kaise",
        "kaisi",
        "kaisa",
        "kaun",
        "kaunse",
        "kitna",
        "kitni",
        "kitne",
        "agar",
        "toh",
        "liye",
        "batao",
        "bataiye",
        "chahiye",
        "chahie",
        "hota",
        "hoti",
        "hoga",
        "hogi",
        "milega",
        "milegi",
        "milta",
        "milti",
        "sakta",
        "sakte",
        "sakti",
        "mujhe",
        "nahi",
        "nahin",
        "wala",
        "wale",
        "wali",
    }
)


def detect_query_script(query: str) -> LangScript:
    """Infer whether a query is Devanagari Hindi, Romanized Hinglish, or English."""
    normalized = unicodedata.normalize("NFC", query)
    if _DEVANAGARI_RE.search(normalized):
        return "hi"
    latin_words = {
        tok.lower() for tok in _LATIN_WORD_RE.findall(normalized) if not tok.isupper()
    }
    if latin_words & _HINGLISH_MARKERS:
        return "hinglish"
    return "en"


def normalize_query_text(query: str) -> str:
    """Normalize whitespace, Unicode form, and trailing punctuation for Tier-1 lookup."""
    normalized = unicodedata.normalize("NFC", query).translate(_DEVANAGARI_DIGITS_TRANS)
    collapsed = " ".join(normalized.strip().casefold().split())
    return collapsed.strip(" ?!.,।")


def is_follow_up_or_short(query: str, *, min_words: int = 4) -> bool:
    """Return True if query is too short or contains referential follow-up markers."""
    normalized = unicodedata.normalize("NFC", query).strip()
    if not normalized:
        return True

    raw_words = [
        tok.strip("?!.,।:;\"'()[]{}") for tok in normalized.split() if tok.strip()
    ]
    non_empty_words = [tok for tok in raw_words if tok]
    if len(non_empty_words) < min_words:
        return True

    lowered_joined = " ".join(tok.casefold() for tok in non_empty_words)
    for phrase in _FOLLOWUP_PHRASES:
        if re.search(
            rf"(?<!{_WORD_CHAR_CLASS}){re.escape(phrase)}(?!{_WORD_CHAR_CLASS})",
            lowered_joined,
        ):
            return True

    for raw_tok in non_empty_words:
        if raw_tok.isascii() and raw_tok.isupper():
            continue
        if raw_tok.casefold() in _FOLLOWUP_LOWER_WORDS:
            return True
    return False


def compute_kb_hash(pack_path: Path) -> str:
    """Compute a deterministic SHA-256 hash over all knowledge-pack files."""
    if not pack_path.is_dir():
        raise FileNotFoundError(f"Knowledge pack directory not found: {pack_path}")

    hasher = hashlib.sha256()
    files = sorted(
        path
        for path in pack_path.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".json", ".yaml", ".yml"}
    )
    if not files:
        raise ValueError(f"No pack files found to hash in {pack_path}")

    for path in files:
        rel = path.relative_to(pack_path).as_posix().encode("utf-8")
        hasher.update(rel)
        hasher.update(b"\x00")
        hasher.update(path.read_bytes())
        hasher.update(b"\x00")
    return hasher.hexdigest()


def compute_chunks_hash(chunks: Sequence[Chunk]) -> str:
    """Compute a deterministic SHA-256 hash over in-memory chunks."""
    hasher = hashlib.sha256()
    for chunk in sorted(chunks, key=lambda item: item.chunk_id):
        payload = (
            f"{chunk.chunk_id}|{chunk.doc_id}|{chunk.meta.status}|"
            f"{chunk.meta.effective_year}|{chunk.text}"
        ).encode()
        hasher.update(payload)
        hasher.update(b"\x00")
    return hasher.hexdigest()


@dataclass(frozen=True)
class PackEntityConfig:
    """Pack-derived canonical entity aliases and known vocabulary (domain-agnostic)."""

    aliases: dict[str, str]
    neutral_words: frozenset[str]
    known_vocab: frozenset[str]
    pack_entities: frozenset[str]


def extract_pack_entity_vocabulary(
    chunks: Sequence[Chunk],
    *,
    aliases: Mapping[str, str] | None = None,
    neutral_words: Iterable[str] = (),
) -> PackEntityConfig:
    """Extract entity vocabulary and known tokens dynamically from loaded pack chunks."""
    norm_aliases = {
        unicodedata.normalize("NFC", k).strip().casefold(): v.strip()
        for k, v in (aliases or {}).items()
        if k.strip() and v.strip()
    }
    norm_neutral = frozenset(
        unicodedata.normalize("NFC", w).strip().casefold()
        for w in neutral_words
        if w.strip()
    )

    known_vocab: set[str] = set(norm_neutral) | _GENERIC_QUERY_STOPWORDS
    pack_entities: set[str] = set()

    for key in norm_aliases:
        for tok in _TOKEN_EXTRACT_RE.findall(key):
            known_vocab.add(tok.casefold())

    for chunk in chunks:
        for source in (chunk.meta.title, chunk.meta.topic, chunk.section_heading):
            for tok in _TOKEN_EXTRACT_RE.findall(unicodedata.normalize("NFC", source)):
                lowered = tok.casefold()
                known_vocab.add(lowered)
                if (
                    not norm_aliases
                    and lowered not in _GENERIC_QUERY_STOPWORDS
                    and len(lowered) > 2
                ):
                    pack_entities.add(lowered)

        for acronym in _ACRONYM_RE.findall(chunk.text):
            lowered = acronym.casefold()
            known_vocab.add(lowered)
            if not norm_aliases:
                pack_entities.add(lowered)

        for tok in _TOKEN_EXTRACT_RE.findall(unicodedata.normalize("NFC", chunk.text)):
            known_vocab.add(tok.casefold())

    return PackEntityConfig(
        aliases=norm_aliases,
        neutral_words=norm_neutral,
        known_vocab=frozenset(known_vocab),
        pack_entities=frozenset(pack_entities),
    )


def load_pack_entity_config(
    pack_path: Path,
    chunks: Sequence[Chunk],
) -> PackEntityConfig:
    """Load optional pack entity_aliases.json alongside dynamic chunk vocabulary."""
    aliases: dict[str, str] = {}
    neutral_words: list[str] = []
    aliases_file = pack_path / "entity_aliases.json"
    if aliases_file.is_file():
        payload = json.loads(aliases_file.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            raw_aliases = payload.get("aliases", {})
            if isinstance(raw_aliases, dict):
                aliases = {str(k): str(v) for k, v in raw_aliases.items()}
            raw_neutral = payload.get("neutral_words", [])
            if isinstance(raw_neutral, list):
                neutral_words = [str(item) for item in raw_neutral]

    return extract_pack_entity_vocabulary(
        chunks,
        aliases=aliases,
        neutral_words=neutral_words,
    )


def _canonicalize_number(raw: str) -> str:
    cleaned = raw.replace(",", "")
    if "." in cleaned:
        whole, frac = cleaned.split(".", 1)
        frac = frac.rstrip("0")
        return whole if not frac else f"{whole}.{frac}"
    return cleaned


@dataclass(frozen=True)
class QuerySlots:
    """Canonical numeric and entity slots extracted for exact safety matching."""

    numbers: frozenset[str]
    entities: frozenset[str]


def extract_query_slots(query: str, config: PackEntityConfig) -> QuerySlots:
    """Extract exact numeric/currency/year tokens and canonical domain entity slots."""
    normalized = unicodedata.normalize("NFC", query).translate(_DEVANAGARI_DIGITS_TRANS)
    lowered = normalized.casefold()

    numbers: set[str] = set()
    entities: set[str] = set()
    consumed_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in consumed_spans)

    # 1. Archived / historical lifecycle cues
    for pat in _ARCHIVED_PATTERNS:
        for match in pat.finditer(lowered):
            entities.add("__status:archived")
            consumed_spans.append((match.start(), match.end()))

    # 2. Tier references (e.g., "Tier-1", "tier 2", "tier one")
    for match in _TIER_RE.finditer(lowered):
        raw_tier = match.group(1).casefold()
        tier_num = _TIER_WORD_MAP.get(raw_tier, raw_tier)
        entities.add(f"tier:{tier_num}")
        consumed_spans.append((match.start(), match.end()))

    # 3. Percentages (normalize "20%" and "20 percent" identically)
    for match in _PERCENT_RE.finditer(lowered):
        if _overlaps(match.start(), match.end()):
            continue
        numbers.add(f"{_canonicalize_number(match.group(1))}%")
        consumed_spans.append((match.start(), match.end()))

    # 4. Remaining numbers (years, fees, GPAs, scores, visa codes)
    for match in _NUMBER_RE.finditer(lowered):
        if _overlaps(match.start(), match.end()):
            continue
        numbers.add(_canonicalize_number(match.group(1)))
        consumed_spans.append((match.start(), match.end()))

    # 5. Longest-first canonical entity aliases
    sorted_aliases = sorted(
        config.aliases.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    for phrase, slot_id in sorted_aliases:
        pattern = re.compile(
            rf"(?<!{_WORD_CHAR_CLASS}){re.escape(phrase)}(?!{_WORD_CHAR_CLASS})"
        )
        for match in pattern.finditer(lowered):
            if _overlaps(match.start(), match.end()):
                continue
            entities.add(slot_id)
            consumed_spans.append((match.start(), match.end()))

    # 6. Remaining tokens: numeric words, pack-derived entities, and OOV guard
    for match in _TOKEN_EXTRACT_RE.finditer(lowered):
        if _overlaps(match.start(), match.end()):
            continue
        tok = match.group(0)
        if tok in _NUMBER_WORDS:
            numbers.add(_NUMBER_WORDS[tok])
            continue
        if (
            len(tok) <= 1
            or tok in _GENERIC_QUERY_STOPWORDS
            or tok in config.neutral_words
        ):
            continue
        if tok in config.pack_entities:
            entities.add(f"ent:{tok}")
            continue
        if tok not in config.known_vocab:
            entities.add(f"oov:{tok}")

    return QuerySlots(numbers=frozenset(numbers), entities=frozenset(entities))


@dataclass(frozen=True)
class CacheEntry:
    """Bounded cached reply with pre-encoded compressed audio bytes and citations."""

    cache_id: str
    query: str
    normalized_query: str
    kb_hash: str
    lang_script: LangScript
    voice_id: str
    tts_model: str
    numbers: frozenset[str]
    entities: frozenset[str]
    query_embedding: NDArray[np.float32]
    answer_text: str
    citations: tuple[Citation, ...]
    low_confidence: bool
    include_archived: bool
    audio_bytes: bytes
    audio_mime: str
    audio_duration_s: float


@dataclass(frozen=True)
class CacheLookupResult:
    """Matched semantic cache hit with match tier, cosine similarity, and lookup latency."""

    entry: CacheEntry
    tier: Literal["exact", "semantic"]
    similarity: float
    latency_ms: float


PartitionKey = tuple[str, LangScript, str, str]


def canonical_slot_key(slots: QuerySlots) -> str:
    """Render deterministic canonical representation of entity and numeric slots."""
    numbers_part = ",".join(sorted(slots.numbers))
    entities_part = ",".join(sorted(slots.entities))
    return f"n=[{numbers_part}]|e=[{entities_part}]"


def build_slot_bucket_key(
    *,
    kb_hash: str,
    lang_script: LangScript,
    voice_id: str,
    tts_model: str,
    slots: QuerySlots,
    prefix: str = DEFAULT_REDIS_KEY_PREFIX,
) -> str:
    """Build slot-bucketed Redis key hashed over partition and canonical slots."""
    slot_key = canonical_slot_key(slots)
    raw = f"{kb_hash}|{lang_script}|{voice_id}|{tts_model}|{slot_key}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{prefix}:{digest}"


def _deterministic_cache_id(
    *,
    kb_hash: str,
    lang_script: LangScript,
    voice_id: str,
    tts_model: str,
    normalized_query: str,
) -> str:
    raw = f"{kb_hash}|{lang_script}|{voice_id}|{tts_model}|{normalized_query}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"sc-{digest[:20]}"


def _encode_embedding_b64(embedding: NDArray[np.float32]) -> str:
    vec = np.asarray(embedding, dtype="<f4")
    return base64.b64encode(vec.tobytes()).decode("ascii")


def _decode_embedding_b64(raw_b64: str) -> NDArray[np.float32] | None:
    try:
        raw = base64.b64decode(raw_b64.encode("ascii"), validate=True)
    except Exception:
        return None
    if not raw or (len(raw) % 4) != 0:
        return None
    vec = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    return _l2_normalize_1d(vec)


def _serialize_entry(entry: CacheEntry) -> dict[str, Any]:
    return {
        "cache_id": entry.cache_id,
        "query": entry.query,
        "normalized_query": entry.normalized_query,
        "kb_hash": entry.kb_hash,
        "lang_script": entry.lang_script,
        "voice_id": entry.voice_id,
        "tts_model": entry.tts_model,
        "numbers": sorted(entry.numbers),
        "entities": sorted(entry.entities),
        "embedding_b64": _encode_embedding_b64(entry.query_embedding),
        "answer_text": entry.answer_text,
        "citations": [c.model_dump(mode="json") for c in entry.citations],
        "low_confidence": entry.low_confidence,
        "include_archived": entry.include_archived,
        "audio_b64": base64.b64encode(entry.audio_bytes).decode("ascii"),
        "audio_mime": entry.audio_mime,
        "audio_duration_s": entry.audio_duration_s,
    }


def _deserialize_entry(payload: Mapping[str, Any]) -> CacheEntry | None:
    try:
        lang_raw = str(payload["lang_script"])
        if lang_raw not in ("hi", "hinglish", "en"):
            return None
        lang_script = cast(LangScript, lang_raw)
        embedding = _decode_embedding_b64(str(payload["embedding_b64"]))
        if embedding is None:
            return None
        audio_bytes = base64.b64decode(
            str(payload["audio_b64"]).encode("ascii"), validate=True
        )
        if not audio_bytes:
            return None
        raw_citations = payload.get("citations", [])
        if not isinstance(raw_citations, list):
            return None
        citations = tuple(Citation.model_validate(item) for item in raw_citations)
        norm_query = str(payload["normalized_query"])
        query = str(payload.get("query") or norm_query)
        kb_hash = str(payload["kb_hash"])
        voice_id = str(payload["voice_id"])
        tts_model = str(payload["tts_model"])
        cache_id = str(
            payload.get("cache_id")
            or _deterministic_cache_id(
                kb_hash=kb_hash,
                lang_script=lang_script,
                voice_id=voice_id,
                tts_model=tts_model,
                normalized_query=norm_query,
            )
        )
        return CacheEntry(
            cache_id=cache_id,
            query=query,
            normalized_query=norm_query,
            kb_hash=kb_hash,
            lang_script=lang_script,
            voice_id=voice_id,
            tts_model=tts_model,
            numbers=frozenset(str(x) for x in payload.get("numbers", ())),
            entities=frozenset(str(x) for x in payload.get("entities", ())),
            query_embedding=embedding,
            answer_text=str(payload["answer_text"]),
            citations=citations,
            low_confidence=bool(payload.get("low_confidence", False)),
            include_archived=bool(payload.get("include_archived", False)),
            audio_bytes=audio_bytes,
            audio_mime=str(payload.get("audio_mime") or "audio/ogg"),
            audio_duration_s=float(payload.get("audio_duration_s", 0.0)),
        )
    except Exception:
        return None


def _serialize_bucket(entries: Sequence[CacheEntry]) -> str:
    return json.dumps(
        {"v": 1, "entries": [_serialize_entry(item) for item in entries]},
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _deserialize_bucket(raw_json: str) -> list[CacheEntry]:
    try:
        parsed = json.loads(raw_json)
    except Exception:
        return []
    if not isinstance(parsed, Mapping):
        return []
    raw_entries = parsed.get("entries")
    if not isinstance(raw_entries, list):
        return []
    out: list[CacheEntry] = []
    for item in raw_entries:
        if isinstance(item, Mapping):
            entry = _deserialize_entry(item)
            if entry is not None:
                out.append(entry)
    return out


def _merge_bucket_entries(
    *groups: Sequence[CacheEntry],
    max_entries: int = DEFAULT_BUCKET_MAX_ENTRIES,
) -> list[CacheEntry]:
    """Merge bucket entries in chronological order, deduplicated and capped at max_entries."""
    merged: list[CacheEntry] = []
    for group in groups:
        for entry in group:
            merged = [
                existing
                for existing in merged
                if existing.cache_id != entry.cache_id
                and existing.normalized_query != entry.normalized_query
            ]
            merged.append(entry)
    if max_entries > 0 and len(merged) > max_entries:
        merged = merged[-max_entries:]
    return merged


class SemanticCacheBackend(Protocol):
    """Pluggable slot-bucket persistence backend for SemanticAudioCache."""

    def get_bucket(self, bucket_key: str) -> list[CacheEntry]: ...

    def put_bucket_entry(
        self,
        bucket_key: str,
        entry: CacheEntry,
        *,
        existing_entries: Sequence[CacheEntry] = (),
        max_bucket_entries: int = DEFAULT_BUCKET_MAX_ENTRIES,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None: ...

    def flush(self, timeout_s: float = 2.0) -> bool: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class _WriteTask:
    bucket_key: str
    entry: CacheEntry
    existing_entries: tuple[CacheEntry, ...]
    max_bucket_entries: int
    ttl_seconds: int


class _KeepAliveJsonClient:
    """Thread-safe persistent HTTP(S) client for Upstash REST commands."""

    def __init__(self, *, rest_url: str, rest_token: str) -> None:
        cleaned = rest_url.strip().rstrip("/")
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
            cleaned = cleaned[1:-1].strip().rstrip("/")
        if "://" not in cleaned and "." in cleaned and " " not in cleaned:
            cleaned = f"https://{cleaned}"
        parsed = urllib.parse.urlsplit(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("Upstash REST URL must be a valid http(s) URL")
        self._scheme = parsed.scheme
        self._host = parsed.hostname or ""
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._path = parsed.path or "/"
        if parsed.query:
            self._path = f"{self._path}?{parsed.query}"
        self._headers = {
            "Authorization": f"Bearer {rest_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        self._ssl_ctx = (
            ssl.create_default_context() if self._scheme == "https" else None
        )
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    def _new_conn(self, timeout_s: float) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(
                self._host,
                self._port,
                timeout=timeout_s,
                context=self._ssl_ctx,
            )
        return http.client.HTTPConnection(
            self._host,
            self._port,
            timeout=timeout_s,
        )

    def _close_conn_locked(self) -> None:
        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.close()
            self._conn = None

    def post_command(self, command: list[Any], *, timeout_s: float) -> Any:
        body = json.dumps(command, separators=(",", ":")).encode("utf-8")
        with self._lock:
            for attempt in range(2):
                reused = self._conn is not None
                if self._conn is None:
                    self._conn = self._new_conn(timeout_s)
                else:
                    self._conn.timeout = timeout_s
                    if self._conn.sock is not None:
                        self._conn.sock.settimeout(timeout_s)
                try:
                    self._conn.request(
                        "POST", self._path, body=body, headers=self._headers
                    )
                    resp = self._conn.getresponse()
                    status = int(resp.status)
                    raw = resp.read()
                    if resp.will_close:
                        self._close_conn_locked()
                    break
                except (
                    http.client.RemoteDisconnected,
                    BrokenPipeError,
                    ConnectionResetError,
                ):
                    self._close_conn_locked()
                    if reused and attempt == 0:
                        continue
                    raise
                except Exception:
                    self._close_conn_locked()
                    raise

        if status < 200 or status >= 300:
            raise urllib.error.HTTPError(
                "https://redacted.upstash.invalid",
                status,
                f"HTTP {status}",
                http.client.HTTPMessage(),
                None,
            )
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, Mapping):
            raise ValueError("Unexpected Upstash REST response format")
        if parsed.get("error"):
            raise RuntimeError(f"Upstash REST command error: {parsed['error']}")
        return parsed.get("result")

    def close(self) -> None:
        with self._lock:
            self._close_conn_locked()


class UpstashRedisCacheBackend:
    """Zero-dependency Upstash Redis REST backend with strict GET timeouts and async SETs."""

    def __init__(
        self,
        *,
        rest_url: str,
        rest_token: str,
        read_timeout_s: float = DEFAULT_REDIS_TIMEOUT_MS / 1000.0,
        write_timeout_s: float = 4.0,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
        max_bucket_entries: int = DEFAULT_BUCKET_MAX_ENTRIES,
        async_writes: bool = True,
    ) -> None:
        cleaned_url = rest_url.strip().rstrip("/")
        cleaned_token = rest_token.strip()
        if not cleaned_url or not cleaned_token:
            raise ValueError("Upstash REST URL and token must not be empty")
        if read_timeout_s <= 0 or write_timeout_s <= 0:
            raise ValueError("Upstash REST timeouts must be positive")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")

        self._rest_url = cleaned_url
        self._rest_token = cleaned_token
        self._read_timeout_s = float(read_timeout_s)
        self._write_timeout_s = float(write_timeout_s)
        self._ttl_seconds = int(ttl_seconds)
        self._max_bucket_entries = int(max_bucket_entries)
        self._async_writes = async_writes
        self._read_client = _KeepAliveJsonClient(
            rest_url=cleaned_url, rest_token=cleaned_token
        )
        self._write_client = _KeepAliveJsonClient(
            rest_url=cleaned_url, rest_token=cleaned_token
        )

        self._state_lock = threading.Lock()
        self._seen_buckets: OrderedDict[str, None] = OrderedDict()
        self._write_queue: queue.Queue[_WriteTask | None] = queue.Queue(
            maxsize=_WRITE_QUEUE_MAXSIZE
        )
        self._worker: threading.Thread | None = None
        self._closed = False

    def warmup(self, timeout_s: float = 2.0) -> bool:
        """Pre-establish TLS keep-alive connection during worker prewarm."""
        t0 = time.perf_counter()
        try:
            res = self._read_client.post_command(["PING"], timeout_s=timeout_s)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            logger.info(
                "Upstash semantic cache warmup PING ok (result=%s, ms=%.1f)",
                res,
                elapsed_ms,
            )
            return True
        except Exception as exc:
            logger.warning(
                "Upstash semantic cache warmup PING failed (err=%s, status=%s)",
                type(exc).__name__,
                getattr(exc, "code", None),
            )
            return False

    def _mark_bucket_seen(self, bucket_key: str) -> None:
        with self._state_lock:
            self._seen_buckets[bucket_key] = None
            self._seen_buckets.move_to_end(bucket_key)
            while len(self._seen_buckets) > 512:
                self._seen_buckets.popitem(last=False)

    def _is_bucket_seen(self, bucket_key: str) -> bool:
        with self._state_lock:
            return bucket_key in self._seen_buckets

    def _post_command(
        self,
        command: list[Any],
        *,
        timeout_s: float,
        client: _KeepAliveJsonClient | None = None,
    ) -> Any:
        target = client or self._read_client
        return target.post_command(command, timeout_s=timeout_s)

    def _ensure_worker(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._write_loop,
                    name="upstash-scache-writer",
                    daemon=True,
                )
                self._worker.start()

    def _execute_write(self, task: _WriteTask) -> None:
        remote_entries: list[CacheEntry] = []
        if not self._is_bucket_seen(task.bucket_key):
            try:
                raw_existing = self._post_command(
                    ["GET", task.bucket_key],
                    timeout_s=self._write_timeout_s,
                    client=self._write_client,
                )
                if isinstance(raw_existing, str) and raw_existing:
                    remote_entries = _deserialize_bucket(raw_existing)
                self._mark_bucket_seen(task.bucket_key)
            except Exception as exc:
                logger.warning(
                    "Upstash background GET before SET skipped (err=%s, status=%s)",
                    type(exc).__name__,
                    getattr(exc, "code", None),
                )

        merged = _merge_bucket_entries(
            remote_entries,
            task.existing_entries,
            (task.entry,),
            max_entries=task.max_bucket_entries,
        )
        payload = _serialize_bucket(merged)
        ttl = task.ttl_seconds or self._ttl_seconds
        self._post_command(
            ["SET", task.bucket_key, payload, "EX", ttl],
            timeout_s=self._write_timeout_s,
            client=self._write_client,
        )
        self._mark_bucket_seen(task.bucket_key)
        logger.info(
            "Persisted semantic cache bucket to Upstash (entries=%d, payload_bytes=%d)",
            len(merged),
            len(payload),
        )

    def _write_loop(self) -> None:
        while True:
            item = self._write_queue.get()
            try:
                if item is None:
                    return
                try:
                    self._execute_write(item)
                except Exception as exc:
                    logger.warning(
                        "Upstash semantic cache SET failed (err=%s, status=%s)",
                        type(exc).__name__,
                        getattr(exc, "code", None),
                    )
            finally:
                self._write_queue.task_done()

    def get_bucket(self, bucket_key: str) -> list[CacheEntry]:
        """Fetch slot bucket with strict timeout, failing open to [] on any error."""
        try:
            result = self._post_command(
                ["GET", bucket_key],
                timeout_s=self._read_timeout_s,
                client=self._read_client,
            )
            self._mark_bucket_seen(bucket_key)
            if not isinstance(result, str) or not result:
                return []
            return _deserialize_bucket(result)
        except Exception as exc:
            logger.warning(
                "Upstash semantic cache GET degraded to miss (err=%s, status=%s)",
                type(exc).__name__,
                getattr(exc, "code", None),
            )
            return []

    def put_bucket_entry(
        self,
        bucket_key: str,
        entry: CacheEntry,
        *,
        existing_entries: Sequence[CacheEntry] = (),
        max_bucket_entries: int = DEFAULT_BUCKET_MAX_ENTRIES,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        """Persist entry into slot bucket asynchronously without blocking caller turns."""
        if self._closed:
            return
        task = _WriteTask(
            bucket_key=bucket_key,
            entry=entry,
            existing_entries=tuple(existing_entries),
            max_bucket_entries=max_bucket_entries or self._max_bucket_entries,
            ttl_seconds=ttl_seconds or self._ttl_seconds,
        )
        if not self._async_writes:
            try:
                self._execute_write(task)
            except Exception as exc:
                logger.warning(
                    "Upstash semantic cache SET failed (err=%s, status=%s)",
                    type(exc).__name__,
                    getattr(exc, "code", None),
                )
            return

        self._ensure_worker()
        try:
            self._write_queue.put_nowait(task)
        except queue.Full:
            logger.warning("Upstash semantic cache write queue full; dropping write")

    def flush(self, timeout_s: float = 2.0) -> bool:
        """Wait up to timeout_s for queued background writes to finish."""
        if not self._async_writes:
            return True
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._write_queue.all_tasks_done:
            while self._write_queue.unfinished_tasks > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._write_queue.all_tasks_done.wait(timeout=remaining)
        return True

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            worker = self._worker
        if worker is not None and worker.is_alive():
            with contextlib.suppress(queue.Full):
                self._write_queue.put_nowait(None)
            worker.join(timeout=0.5)
        self._read_client.close()
        self._write_client.close()


class LocalFileCacheBackend:
    """Local SQLite or JSON slot-bucket persistence backend for multi-session dev testing."""

    def __init__(
        self,
        path: Path | str,
        *,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
        max_bucket_entries: int = DEFAULT_BUCKET_MAX_ENTRIES,
    ) -> None:
        self._path = Path(path)
        self._ttl_seconds = int(ttl_seconds)
        self._max_bucket_entries = int(max_bucket_entries)
        self._is_json = self._path.suffix.lower() == ".json"
        self._lock = threading.RLock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._is_json:
            with self._connect_sqlite() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS scache_buckets (
                        bucket_key TEXT PRIMARY KEY,
                        payload TEXT NOT NULL,
                        expires_at REAL NOT NULL
                    )
                    """
                )

    def _connect_sqlite(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._path), timeout=0.25)

    def _read_json_store(self) -> dict[str, dict[str, Any]]:
        if not self._path.is_file():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def _write_json_store(self, data: Mapping[str, Any]) -> None:
        tmp_path = self._path.with_name(
            f".{self._path.name}.{threading.get_ident()}.tmp"
        )
        tmp_path.write_text(
            json.dumps(data, separators=(",", ":"), ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(self._path)

    def get_bucket(self, bucket_key: str) -> list[CacheEntry]:
        now = time.time()
        with self._lock:
            try:
                if self._is_json:
                    store = self._read_json_store()
                    item = store.get(bucket_key)
                    if not isinstance(item, Mapping):
                        return []
                    if float(item.get("expires_at", 0.0)) <= now:
                        store.pop(bucket_key, None)
                        self._write_json_store(store)
                        return []
                    payload = item.get("payload")
                    return (
                        _deserialize_bucket(payload) if isinstance(payload, str) else []
                    )

                with self._connect_sqlite() as conn:
                    row = conn.execute(
                        "SELECT payload, expires_at FROM scache_buckets WHERE bucket_key = ?",
                        (bucket_key,),
                    ).fetchone()
                    if row is None:
                        return []
                    payload, expires_at = str(row[0]), float(row[1])
                    if expires_at <= now:
                        conn.execute(
                            "DELETE FROM scache_buckets WHERE bucket_key = ?",
                            (bucket_key,),
                        )
                        return []
                    return _deserialize_bucket(payload)
            except Exception:
                logger.debug("Local cache GET failed (fail-open)", exc_info=True)
                return []

    def put_bucket_entry(
        self,
        bucket_key: str,
        entry: CacheEntry,
        *,
        existing_entries: Sequence[CacheEntry] = (),
        max_bucket_entries: int = DEFAULT_BUCKET_MAX_ENTRIES,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        ttl = ttl_seconds or self._ttl_seconds
        cap = max_bucket_entries or self._max_bucket_entries
        expires_at = time.time() + ttl
        with self._lock:
            try:
                remote = self.get_bucket(bucket_key)
                merged = _merge_bucket_entries(
                    remote,
                    existing_entries,
                    (entry,),
                    max_entries=cap,
                )
                payload = _serialize_bucket(merged)
                if self._is_json:
                    store = self._read_json_store()
                    store[bucket_key] = {"payload": payload, "expires_at": expires_at}
                    self._write_json_store(store)
                    return

                with self._connect_sqlite() as conn:
                    conn.execute(
                        """
                        INSERT INTO scache_buckets (bucket_key, payload, expires_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(bucket_key) DO UPDATE SET
                            payload = excluded.payload,
                            expires_at = excluded.expires_at
                        """,
                        (bucket_key, payload, expires_at),
                    )
            except Exception:
                logger.debug("Local cache SET failed (fail-open)", exc_info=True)

    def flush(self, timeout_s: float = 2.0) -> bool:
        _ = timeout_s
        return True

    def close(self) -> None:
        return None


def create_cache_backend_from_settings(
    settings: Settings,
) -> SemanticCacheBackend | None:
    """Create Upstash Redis, local SQLite/JSON, or None (pure RAM LRU) backend."""
    url = settings.UPSTASH_REDIS_REST_URL
    token = settings.UPSTASH_REDIS_REST_TOKEN
    if url and token:
        try:
            return UpstashRedisCacheBackend(
                rest_url=url,
                rest_token=token,
                read_timeout_s=settings.SEMANTIC_CACHE_REDIS_TIMEOUT_MS / 1000.0,
                ttl_seconds=settings.SEMANTIC_CACHE_TTL_SECONDS,
                max_bucket_entries=DEFAULT_BUCKET_MAX_ENTRIES,
            )
        except ValueError:
            parsed = urllib.parse.urlsplit(url.strip().strip("\"'"))
            logger.warning(
                "Invalid UPSTASH_REDIS_REST_URL format (scheme=%r, has_netloc=%s, len=%d); falling back from Redis semantic cache",
                parsed.scheme,
                bool(parsed.netloc),
                len(url),
            )
    elif url or token:
        logger.warning(
            "Only one Upstash Redis env var is configured; falling back from Redis semantic cache"
        )
    if settings.SEMANTIC_CACHE_LOCAL_PATH is not None:
        return LocalFileCacheBackend(
            settings.SEMANTIC_CACHE_LOCAL_PATH,
            ttl_seconds=settings.SEMANTIC_CACHE_TTL_SECONDS,
            max_bucket_entries=DEFAULT_BUCKET_MAX_ENTRIES,
        )
    return None


class SemanticAudioCache:
    """Thread-safe, entity-locked, KB-hashed LRU semantic cache for synthesized replies."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        kb_hash: str,
        entity_config: PackEntityConfig,
        similarity_threshold: float = 0.92,
        max_entries: int = 128,
        max_bytes: int = 16 * 1024 * 1024,
        backend: SemanticCacheBackend | None = None,
        bucket_max_entries: int = DEFAULT_BUCKET_MAX_ENTRIES,
        bucket_ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        if not kb_hash.strip():
            raise ValueError("kb_hash must not be empty")
        if not (0.0 < similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be in (0, 1]")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if bucket_max_entries <= 0:
            raise ValueError("bucket_max_entries must be positive")
        if bucket_ttl_seconds <= 0:
            raise ValueError("bucket_ttl_seconds must be positive")

        self._embedder = embedder
        self.kb_hash = kb_hash
        self.entity_config = entity_config
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._backend = backend
        self.bucket_max_entries = bucket_max_entries
        self.bucket_ttl_seconds = bucket_ttl_seconds

        self._lock = threading.RLock()
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._exact_index: dict[tuple[PartitionKey, str], str] = {}
        self._total_bytes = 0

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        embedder: Embedder,
        kb_hash: str,
        entity_config: PackEntityConfig,
    ) -> SemanticAudioCache:
        """Construct SemanticAudioCache wired with the backend configured in Settings."""
        backend = create_cache_backend_from_settings(settings)
        return cls(
            embedder=embedder,
            kb_hash=kb_hash,
            entity_config=entity_config,
            similarity_threshold=settings.SEMANTIC_CACHE_SIMILARITY_THRESHOLD,
            max_entries=settings.SEMANTIC_CACHE_MAX_ENTRIES,
            max_bytes=settings.SEMANTIC_CACHE_MAX_BYTES,
            backend=backend,
            bucket_ttl_seconds=settings.SEMANTIC_CACHE_TTL_SECONDS,
        )

    @property
    def backend(self) -> SemanticCacheBackend | None:
        return self._backend

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def flush(self, timeout_s: float = 2.0) -> bool:
        """Flush any pending background backend writes."""
        if self._backend is None:
            return True
        return self._backend.flush(timeout_s=timeout_s)

    def close(self) -> None:
        """Close the pluggable persistence backend cleanly."""
        if self._backend is not None:
            self._backend.close()

    @staticmethod
    def _partition_for(entry: CacheEntry) -> PartitionKey:
        return (entry.kb_hash, entry.lang_script, entry.voice_id, entry.tts_model)

    def _evict_entry(self, cache_id: str) -> None:
        removed = self._entries.pop(cache_id, None)
        if removed is None:
            return
        self._total_bytes -= len(removed.audio_bytes)
        exact_key = (self._partition_for(removed), removed.normalized_query)
        if self._exact_index.get(exact_key) == cache_id:
            self._exact_index.pop(exact_key, None)

    def _upsert_ram_entry_locked(self, entry: CacheEntry) -> None:
        if len(entry.audio_bytes) > self.max_bytes:
            return
        partition = self._partition_for(entry)
        if entry.cache_id in self._entries:
            self._evict_entry(entry.cache_id)
        existing_id = self._exact_index.get((partition, entry.normalized_query))
        if existing_id is not None:
            self._evict_entry(existing_id)

        while self._entries and (
            len(self._entries) >= self.max_entries
            or self._total_bytes + len(entry.audio_bytes) > self.max_bytes
        ):
            oldest_id = next(iter(self._entries))
            self._evict_entry(oldest_id)

        self._entries[entry.cache_id] = entry
        self._exact_index[(partition, entry.normalized_query)] = entry.cache_id
        self._total_bytes += len(entry.audio_bytes)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._exact_index.clear()
            self._total_bytes = 0

    def _score_candidates_locked(
        self,
        *,
        candidates: Sequence[CacheEntry],
        query_vec: NDArray[np.float32],
    ) -> CacheLookupResult | None:
        best_entry: CacheEntry | None = None
        best_sim = -1.0
        for candidate in candidates:
            if candidate.cache_id not in self._entries:
                continue
            if candidate.query_embedding.shape != query_vec.shape:
                continue
            sim = float(np.dot(candidate.query_embedding, query_vec))
            if sim > best_sim:
                best_sim = sim
                best_entry = candidate
        if best_entry is None or best_sim < self.similarity_threshold:
            return None
        self._entries.move_to_end(best_entry.cache_id)
        return CacheLookupResult(
            entry=best_entry,
            tier="semantic",
            similarity=round(best_sim, 6),
            latency_ms=0.0,
        )

    def lookup(
        self,
        query: str,
        *,
        voice_id: str,
        tts_model: str,
        exclude_ids: set[str] | frozenset[str] | None = None,
    ) -> CacheLookupResult | None:
        """Look up a cached audio reply enforcing all 5 safety guardrail layers."""
        start = time.perf_counter()
        if not query.strip():
            return None
        if detect_prompt_injection(query):
            return None
        if is_follow_up_or_short(query):
            return None

        lang_script = detect_query_script(query)
        norm_query = normalize_query_text(query)
        partition: PartitionKey = (self.kb_hash, lang_script, voice_id, tts_model)
        excluded = exclude_ids or frozenset()

        # Tier 1: Exact normalized query match inside RAM partition
        with self._lock:
            exact_id = self._exact_index.get((partition, norm_query))
            if exact_id is not None and exact_id not in excluded:
                exact_entry = self._entries.get(exact_id)
                if exact_entry is not None:
                    self._entries.move_to_end(exact_id)
                    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
                    return CacheLookupResult(
                        entry=exact_entry,
                        tier="exact",
                        similarity=1.0,
                        latency_ms=elapsed_ms,
                    )

        # Tier 2: Pre-filter RAM strictly by partition + exact canonical entity/number slots
        query_slots = extract_query_slots(query, self.entity_config)
        with self._lock:
            ram_candidates = [
                entry
                for cid, entry in self._entries.items()
                if cid not in excluded
                and self._partition_for(entry) == partition
                and entry.numbers == query_slots.numbers
                and entry.entities == query_slots.entities
            ]

        query_vec: NDArray[np.float32] | None = None
        if ram_candidates:
            query_vec = _l2_normalize_1d(
                np.asarray(self._embedder.embed_query(query), dtype=np.float32)
            )
            with self._lock:
                ram_hit = self._score_candidates_locked(
                    candidates=ram_candidates,
                    query_vec=query_vec,
                )
                if ram_hit is not None:
                    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
                    return CacheLookupResult(
                        entry=ram_hit.entry,
                        tier="semantic",
                        similarity=ram_hit.similarity,
                        latency_ms=elapsed_ms,
                    )

        # Tier 3: Pluggable slot-bucketed persistence backend (e.g. Upstash Redis)
        if self._backend is None:
            return None

        bucket_key = build_slot_bucket_key(
            kb_hash=self.kb_hash,
            lang_script=lang_script,
            voice_id=voice_id,
            tts_model=tts_model,
            slots=query_slots,
        )
        remote_entries = self._backend.get_bucket(bucket_key)
        valid_remote = [
            entry
            for entry in remote_entries
            if self._partition_for(entry) == partition
            and entry.numbers == query_slots.numbers
            and entry.entities == query_slots.entities
            and len(entry.audio_bytes) <= self.max_bytes
        ]
        if not valid_remote:
            return None

        with self._lock:
            for entry in valid_remote:
                self._upsert_ram_entry_locked(entry)
            exact_id = self._exact_index.get((partition, norm_query))
            if exact_id is not None and exact_id not in excluded:
                exact_entry = self._entries.get(exact_id)
                if exact_entry is not None:
                    self._entries.move_to_end(exact_id)
                    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
                    return CacheLookupResult(
                        entry=exact_entry,
                        tier="exact",
                        similarity=1.0,
                        latency_ms=elapsed_ms,
                    )

        eligible_remote = [e for e in valid_remote if e.cache_id not in excluded]
        if not eligible_remote:
            return None

        if query_vec is None:
            query_vec = _l2_normalize_1d(
                np.asarray(self._embedder.embed_query(query), dtype=np.float32)
            )

        with self._lock:
            remote_hit = self._score_candidates_locked(
                candidates=eligible_remote,
                query_vec=query_vec,
            )
            if remote_hit is None:
                return None
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return CacheLookupResult(
                entry=remote_hit.entry,
                tier="semantic",
                similarity=remote_hit.similarity,
                latency_ms=elapsed_ms,
            )

    def put(
        self,
        *,
        query: str,
        voice_id: str,
        tts_model: str,
        answer_text: str,
        citations: Sequence[Citation],
        low_confidence: bool,
        include_archived: bool,
        audio_bytes: bytes,
        audio_mime: str = "audio/ogg",
        audio_duration_s: float = 0.0,
        verified_refusal: bool = False,
    ) -> CacheEntry | None:
        """Admit a clean, grounded (or verified-refusal) turn into the bounded LRU cache."""
        if not query.strip() or not answer_text.strip() or not audio_bytes:
            return None
        if len(audio_bytes) > self.max_bytes:
            return None
        if detect_prompt_injection(query):
            return None
        if is_follow_up_or_short(query):
            return None
        if low_confidence and not verified_refusal and not citations:
            return None
        if not citations and not verified_refusal:
            return None

        lang_script = detect_query_script(query)
        norm_query = normalize_query_text(query)
        slots = extract_query_slots(query, self.entity_config)
        query_vec = _l2_normalize_1d(
            np.asarray(self._embedder.embed_query(query), dtype=np.float32)
        )
        partition: PartitionKey = (self.kb_hash, lang_script, voice_id, tts_model)
        cache_id = _deterministic_cache_id(
            kb_hash=self.kb_hash,
            lang_script=lang_script,
            voice_id=voice_id,
            tts_model=tts_model,
            normalized_query=norm_query,
        )
        entry = CacheEntry(
            cache_id=cache_id,
            query=query,
            normalized_query=norm_query,
            kb_hash=self.kb_hash,
            lang_script=lang_script,
            voice_id=voice_id,
            tts_model=tts_model,
            numbers=slots.numbers,
            entities=slots.entities,
            query_embedding=query_vec,
            answer_text=answer_text,
            citations=tuple(citations),
            low_confidence=low_confidence,
            include_archived=include_archived,
            audio_bytes=audio_bytes,
            audio_mime=audio_mime,
            audio_duration_s=audio_duration_s,
        )

        with self._lock:
            self._upsert_ram_entry_locked(entry)
            bucket_peers = [
                existing
                for existing in self._entries.values()
                if existing.cache_id != entry.cache_id
                and self._partition_for(existing) == partition
                and existing.numbers == slots.numbers
                and existing.entities == slots.entities
            ]

        if self._backend is not None:
            bucket_key = build_slot_bucket_key(
                kb_hash=self.kb_hash,
                lang_script=lang_script,
                voice_id=voice_id,
                tts_model=tts_model,
                slots=slots,
            )
            try:
                self._backend.put_bucket_entry(
                    bucket_key,
                    entry,
                    existing_entries=bucket_peers,
                    max_bucket_entries=self.bucket_max_entries,
                    ttl_seconds=self.bucket_ttl_seconds,
                )
            except Exception:
                logger.debug(
                    "Backend put_bucket_entry failed (fail-open)", exc_info=True
                )

        return entry

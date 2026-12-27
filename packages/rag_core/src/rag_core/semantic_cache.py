"""Entity-locked semantic audio cache shared across voice runtimes."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from rag_core.guardrails import detect_prompt_injection
from rag_core.models import Chunk, Citation
from rag_core.retriever import Embedder, _l2_normalize_1d

LangScript = Literal["hi", "hinglish", "en"]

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
    ) -> None:
        if not kb_hash.strip():
            raise ValueError("kb_hash must not be empty")
        if not (0.0 < similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be in (0, 1]")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")

        self._embedder = embedder
        self.kb_hash = kb_hash
        self.entity_config = entity_config
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self.max_bytes = max_bytes

        self._lock = threading.RLock()
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._exact_index: dict[tuple[PartitionKey, str], str] = {}
        self._total_bytes = 0
        self._counter = 0

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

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

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._exact_index.clear()
            self._total_bytes = 0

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

        with self._lock:
            # Tier 1: Exact normalized query match inside matching partition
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

            # Tier 2: Pre-filter strictly by partition + exact canonical entity/number slots
            query_slots = extract_query_slots(query, self.entity_config)
            candidates = [
                entry
                for cid, entry in self._entries.items()
                if cid not in excluded
                and self._partition_for(entry) == partition
                and entry.numbers == query_slots.numbers
                and entry.entities == query_slots.entities
            ]
            if not candidates:
                return None

        query_vec = _l2_normalize_1d(
            np.asarray(self._embedder.embed_query(query), dtype=np.float32)
        )

        with self._lock:
            best_entry: CacheEntry | None = None
            best_sim = -1.0
            for candidate in candidates:
                # Candidate might have been evicted between lock acquisitions.
                if candidate.cache_id not in self._entries:
                    continue
                sim = float(np.dot(candidate.query_embedding, query_vec))
                if sim > best_sim:
                    best_sim = sim
                    best_entry = candidate

            if best_entry is None or best_sim < self.similarity_threshold:
                return None

            self._entries.move_to_end(best_entry.cache_id)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return CacheLookupResult(
                entry=best_entry,
                tier="semantic",
                similarity=round(best_sim, 6),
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

        with self._lock:
            existing_id = self._exact_index.get((partition, norm_query))
            if existing_id is not None:
                self._evict_entry(existing_id)

            while self._entries and (
                len(self._entries) >= self.max_entries
                or self._total_bytes + len(audio_bytes) > self.max_bytes
            ):
                oldest_id = next(iter(self._entries))
                self._evict_entry(oldest_id)

            self._counter += 1
            cache_id = f"cache-{self._counter:05d}"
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
            self._entries[cache_id] = entry
            self._exact_index[(partition, norm_query)] = cache_id
            self._total_bytes += len(audio_bytes)
            return entry

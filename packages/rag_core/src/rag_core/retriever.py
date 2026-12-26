"""In-memory hybrid dense + BM25 + Reciprocal Rank Fusion (RRF) retriever."""

from __future__ import annotations

import re
import time
import unicodedata
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from fastembed import TextEmbedding
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi

from rag_core.chunker import format_chunk_header, strip_chunk_header
from rag_core.config import Settings
from rag_core.models import Chunk, Citation, RetrievalResult

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Preserve Unicode letters + Devanagari vowel/nasal combining marks and decimal numbers.
_TOKEN_RE = re.compile(
    r"[0-9]+(?:\.[0-9]+)?|(?:[^\W_]|[\u0900-\u0903\u093a-\u094f\u0951-\u0957\u0962-\u0963])+"
)
_ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)
_HINDI_STOPWORDS = frozenset(
    unicodedata.normalize("NFC", word)
    for word in (
        "एक",
        "और",
        "का",
        "की",
        "के",
        "को",
        "कि",
        "क्या",
        "तो",
        "था",
        "थी",
        "थे",
        "पर",
        "भी",
        "में",
        "या",
        "यह",
        "वह",
        "से",
        "है",
        "हैं",
    )
)
_HINGLISH_STOPWORDS = frozenset(
    {
        "aur",
        "bataiye",
        "batao",
        "batayein",
        "bhi",
        "chahie",
        "chahiye",
        "dekh",
        "haan",
        "hai",
        "hain",
        "hoga",
        "hogi",
        "honge",
        "hota",
        "hote",
        "hoti",
        "iska",
        "iske",
        "iski",
        "isme",
        "jaata",
        "jaati",
        "kab",
        "kahan",
        "kaisa",
        "kaise",
        "kaisi",
        "kar",
        "karke",
        "karna",
        "karne",
        "karo",
        "karta",
        "karti",
        "kaun",
        "ke",
        "ki",
        "kis",
        "kitna",
        "kitne",
        "kitni",
        "ko",
        "kya",
        "kyu",
        "kyun",
        "kyunki",
        "lagega",
        "lagta",
        "lagte",
        "lagti",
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
        "padta",
        "pe",
        "saal",
        "sakta",
        "sakte",
        "sakti",
        "se",
        "sirf",
        "toh",
        "uska",
        "uske",
        "uski",
        "wala",
        "wale",
        "wali",
        "woh",
        "yeh",
    }
)
_STOPWORDS = _ENGLISH_STOPWORDS | _HINDI_STOPWORDS | _HINGLISH_STOPWORDS
_TABLE_SEP_LINE_RE = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$", re.MULTILINE
)
_EMBED_MARKUP_RE = re.compile(r"(\*\*|__|~~|`)")
_MULTI_WHITESPACE_RE = re.compile(r"[ \t]+")
_EMBED_WINDOW_MAX_CHARS = 500
_EMBED_WINDOW_WORDS = 90
_EMBED_WINDOW_STEP = 60
_HISTORICAL_PHRASES = (
    "archived",
    "archive",
    "previous year",
    "prior year",
    "last year",
    "historical",
    "superseded",
    "outdated",
)


@runtime_checkable
class Embedder(Protocol):
    """Protocol for dense passage and query embedding backends."""

    def embed_passages(self, texts: list[str]) -> NDArray[np.float32]:
        """Embed a batch of document passages into a 2D float32 matrix."""
        ...

    def embed_query(self, text: str) -> NDArray[np.float32]:
        """Embed a single query string into a 1D float32 vector."""
        ...


def _l2_normalize_2d(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms).astype(np.float32)
    return (matrix / safe_norms).astype(np.float32)


def _l2_normalize_1d(vector: NDArray[np.float32]) -> NDArray[np.float32]:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector.astype(np.float32)
    return (vector / norm).astype(np.float32)


class FastEmbedder:
    """Dense embedding wrapper around fastembed.TextEmbedding."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        self.model_name = model_name.strip()
        self.cache_dir = cache_dir
        self.threads = threads
        self._model: TextEmbedding | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> FastEmbedder:
        """Construct a FastEmbedder configured from validated Settings."""
        return cls(
            model_name=settings.EMBEDDING_MODEL,
            cache_dir=cache_dir,
            threads=threads,
        )

    @property
    def uses_e5_prefixes(self) -> bool:
        """Whether this model family expects E5 'passage:' / 'query:' prefixes."""
        return "e5" in self.model_name.lower()

    def prepare_passage(self, text: str) -> str:
        """Format a passage string for embedding, adding E5 prefix when required."""
        if self.uses_e5_prefixes and not text.startswith("passage: "):
            return f"passage: {text}"
        return text

    def prepare_query(self, text: str) -> str:
        """Format a query string for embedding, adding E5 prefix when required."""
        if self.uses_e5_prefixes and not text.startswith("query: "):
            return f"query: {text}"
        return text

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
                threads=self.threads,
            )
        return self._model

    def embed_passages(self, texts: list[str]) -> NDArray[np.float32]:
        """Embed document passages into normalized float32 vectors."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        prepared = [self.prepare_passage(text) for text in texts]
        vectors = [
            np.asarray(vec, dtype=np.float32)
            for vec in self._get_model().embed(prepared)
        ]
        matrix = np.vstack(vectors).astype(np.float32)
        return _l2_normalize_2d(matrix)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        """Embed a query into a normalized float32 vector."""
        prepared = self.prepare_query(text)
        vectors = [
            np.asarray(vec, dtype=np.float32)
            for vec in self._get_model().embed([prepared])
        ]
        return _l2_normalize_1d(vectors[0])


def tokenize(text: str) -> list[str]:
    """Unicode-aware tokenizer preserving Devanagari words, Latin terms, and numbers."""
    normalized = unicodedata.normalize("NFC", text)
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(normalized):
        token = raw.casefold()
        if token in _STOPWORDS:
            continue
        if (
            not raw.isupper()
            and len(token) > 4
            and token.isascii()
            and token.isalpha()
            and token.endswith("s")
            and not token.endswith(("ss", "us", "is", "as", "os"))
        ):
            token = token[:-1]
        tokens.append(token)
    return tokens


def _clean_for_embedding(text: str) -> str:
    """Strip Markdown table borders and emphasis syntax for dense passage embeddings."""
    cleaned = _TABLE_SEP_LINE_RE.sub(" ", text)
    cleaned = _EMBED_MARKUP_RE.sub("", cleaned)
    cleaned = cleaned.replace("|", " ")
    cleaned = _MULTI_WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def _build_embedding_windows(chunk: Chunk) -> list[str]:
    """Split long chunks into overlapping embedding windows to avoid 128-token truncation."""
    cleaned = _clean_for_embedding(chunk.text)
    if len(cleaned) <= _EMBED_WINDOW_MAX_CHARS:
        return [cleaned]

    header = _clean_for_embedding(
        format_chunk_header(
            chunk.meta.title, chunk.section_heading, chunk.meta.effective_year
        )
    )
    body = _clean_for_embedding(strip_chunk_header(chunk.text))
    words = body.split()
    if len(words) <= _EMBED_WINDOW_WORDS:
        return [cleaned]

    windows: list[str] = []
    for start in range(0, len(words), _EMBED_WINDOW_STEP):
        segment = " ".join(words[start : start + _EMBED_WINDOW_WORDS])
        windows.append(f"{header}\n{segment}")
        if start + _EMBED_WINDOW_WORDS >= len(words):
            break
    return windows


def _make_snippet(chunk_text: str, max_chars: int = 240) -> str:
    body = " ".join(strip_chunk_header(chunk_text).split())
    if len(body) <= max_chars:
        return body
    trimmed = body[: max_chars - 3].rsplit(" ", 1)[0].rstrip()
    return f"{trimmed}..." if trimmed else f"{body[: max_chars - 3]}..."


class HybridRetriever:
    """In-memory hybrid dense + BM25 retriever fused via Reciprocal Rank Fusion."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder,
        *,
        rrf_k: int = 60,
        min_dense_score: float = 0.25,
        min_rrf_score: float = 0.015,
        min_bm25_score: float = 1.5,
        max_chunks_per_doc: int = 2,
        doc_repeat_decay: float = 0.90,
    ) -> None:
        if not chunks:
            raise ValueError("HybridRetriever requires at least one chunk")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        if max_chunks_per_doc <= 0:
            raise ValueError("max_chunks_per_doc must be positive")
        if not (0.0 < doc_repeat_decay <= 1.0):
            raise ValueError("doc_repeat_decay must be in (0, 1]")

        self._chunks = list(chunks)
        self._embedder = embedder
        self.rrf_k = rrf_k
        self.min_dense_score = min_dense_score
        self.min_rrf_score = min_rrf_score
        self.min_bm25_score = min_bm25_score
        self.max_chunks_per_doc = max_chunks_per_doc
        self.doc_repeat_decay = doc_repeat_decay

        window_texts: list[str] = []
        window_to_chunk: list[int] = []
        for chunk_idx, chunk in enumerate(self._chunks):
            for window in _build_embedding_windows(chunk):
                window_texts.append(window)
                window_to_chunk.append(chunk_idx)

        raw_matrix = embedder.embed_passages(window_texts)
        self._dense_matrix = _l2_normalize_2d(np.asarray(raw_matrix, dtype=np.float32))
        if self._dense_matrix.ndim != 2 or self._dense_matrix.shape[0] != len(
            window_texts
        ):
            raise ValueError("Embedder returned invalid passage embedding matrix shape")
        self._window_to_chunk = np.asarray(window_to_chunk, dtype=np.intp)

        tokenized_all = [tokenize(chunk.text) for chunk in self._chunks]
        self._all_bm25 = BM25Okapi(tokenized_all)

        self._active_indices = [
            idx
            for idx, chunk in enumerate(self._chunks)
            if chunk.meta.status == "active"
        ]
        active_chunk_map = {
            chunk_idx: local_idx
            for local_idx, chunk_idx in enumerate(self._active_indices)
        }
        active_window_indices: list[int] = []
        active_window_to_local: list[int] = []
        for win_idx, chunk_idx in enumerate(window_to_chunk):
            local_idx = active_chunk_map.get(chunk_idx)
            if local_idx is not None:
                active_window_indices.append(win_idx)
                active_window_to_local.append(local_idx)

        self._active_dense_matrix = (
            self._dense_matrix[active_window_indices]
            if active_window_indices
            else np.empty((0, self._dense_matrix.shape[1]), dtype=np.float32)
        )
        self._active_window_to_local = np.asarray(active_window_to_local, dtype=np.intp)
        self._active_bm25 = (
            BM25Okapi([tokenized_all[idx] for idx in self._active_indices])
            if self._active_indices
            else None
        )

        active_years = {
            self._chunks[idx].meta.effective_year for idx in self._active_indices
        }
        archived_years = {
            chunk.meta.effective_year
            for chunk in self._chunks
            if chunk.meta.status == "archived"
        }
        self._historical_years = sorted(archived_years - active_years)

    def _should_include_archived(self, query: str, include_archived: bool) -> bool:
        if include_archived:
            return True
        lowered = query.casefold()
        if any(phrase in lowered for phrase in _HISTORICAL_PHRASES):
            return True
        return any(
            re.search(rf"\b{year}\b", lowered) is not None
            for year in self._historical_years
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        include_archived: bool = False,
    ) -> RetrievalResult:
        """Retrieve ranked chunks and structured citations using dense + BM25 RRF."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        start = time.perf_counter()
        effective_archived = self._should_include_archived(query, include_archived)

        if not query.strip():
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return RetrievalResult(
                query=query,
                chunks=[],
                citations=[],
                latency_ms=elapsed_ms,
                low_confidence=True,
                include_archived=effective_archived,
            )

        if effective_archived:
            candidate_indices = list(range(len(self._chunks)))
            dense_matrix = self._dense_matrix
            window_to_candidate = self._window_to_chunk
            bm25_index: BM25Okapi | None = self._all_bm25
        else:
            candidate_indices = self._active_indices
            dense_matrix = self._active_dense_matrix
            window_to_candidate = self._active_window_to_local
            bm25_index = self._active_bm25

        if not candidate_indices or bm25_index is None:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return RetrievalResult(
                query=query,
                chunks=[],
                citations=[],
                latency_ms=elapsed_ms,
                low_confidence=True,
                include_archived=effective_archived,
            )

        query_vec = _l2_normalize_1d(
            np.asarray(self._embedder.embed_query(query), dtype=np.float32)
        )
        window_scores = dense_matrix @ query_vec
        dense_scores = np.full(len(candidate_indices), -1.0, dtype=np.float32)
        if window_scores.size > 0:
            np.maximum.at(dense_scores, window_to_candidate, window_scores)

        query_tokens = tokenize(query)
        bm25_scores = (
            np.asarray(bm25_index.get_scores(query_tokens), dtype=np.float64)
            if query_tokens
            else np.zeros(len(candidate_indices), dtype=np.float64)
        )

        num_candidates = len(candidate_indices)
        rrf_scores = np.zeros(num_candidates, dtype=np.float64)

        positive_dense = np.flatnonzero(dense_scores > 0.0)
        if positive_dense.size > 0:
            dense_order = positive_dense[
                np.argsort(-dense_scores[positive_dense], kind="mergesort")
            ]
            for rank, local_idx in enumerate(dense_order, start=1):
                rrf_scores[local_idx] += 1.0 / (self.rrf_k + rank)

        positive_bm25 = np.flatnonzero(bm25_scores > 0.0)
        if positive_bm25.size > 0:
            bm25_order = positive_bm25[
                np.argsort(-bm25_scores[positive_bm25], kind="mergesort")
            ]
            for rank, local_idx in enumerate(bm25_order, start=1):
                rrf_scores[local_idx] += 1.0 / (self.rrf_k + rank)

        base_ranked = sorted(
            range(num_candidates),
            key=lambda i: (
                -float(rrf_scores[i]),
                -float(dense_scores[i]),
                -float(bm25_scores[i]),
            ),
        )

        # Apply per-document cap and repeat decay so verbose documents do not
        # crowd out cross-document join targets, backfilling only if needed.
        doc_counts: dict[str, int] = {}
        diversified: list[tuple[float, float, float, int]] = []
        for local_idx in base_ranked:
            doc_id = self._chunks[candidate_indices[local_idx]].doc_id
            occ = doc_counts.get(doc_id, 0)
            doc_counts[doc_id] = occ + 1
            if occ >= self.max_chunks_per_doc:
                continue
            decayed_rrf = float(rrf_scores[local_idx]) * (self.doc_repeat_decay**occ)
            diversified.append(
                (
                    decayed_rrf,
                    float(dense_scores[local_idx]),
                    float(bm25_scores[local_idx]),
                    local_idx,
                )
            )
        diversified.sort(key=lambda item: (-item[0], -item[1], -item[2]))
        ranked_local = [item[3] for item in diversified[:top_k]]
        if len(ranked_local) < top_k:
            selected_set = set(ranked_local)
            for local_idx in base_ranked:
                if local_idx not in selected_set:
                    ranked_local.append(local_idx)
                    selected_set.add(local_idx)
                    if len(ranked_local) == top_k:
                        break

        top_local = base_ranked[0]
        top_rrf = float(rrf_scores[top_local])
        top_dense = float(dense_scores[top_local])
        max_bm25 = float(np.max(bm25_scores))
        low_confidence = (top_rrf < self.min_rrf_score) or (
            top_dense < self.min_dense_score and max_bm25 < self.min_bm25_score
        )

        selected_chunks: list[Chunk] = []
        citations: list[Citation] = []
        for local_idx in ranked_local:
            chunk = self._chunks[candidate_indices[local_idx]]
            selected_chunks.append(chunk)
            citations.append(
                Citation(
                    doc_id=chunk.doc_id,
                    title=chunk.meta.title,
                    section_heading=chunk.section_heading,
                    source_url=chunk.meta.source_url,
                    effective_year=chunk.meta.effective_year,
                    score=round(float(rrf_scores[local_idx]), 6),
                    snippet=_make_snippet(chunk.text),
                )
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return RetrievalResult(
            query=query,
            chunks=selected_chunks,
            citations=citations,
            latency_ms=elapsed_ms,
            low_confidence=low_confidence,
            include_archived=effective_archived,
        )

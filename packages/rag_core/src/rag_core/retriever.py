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

from rag_core.chunker import strip_chunk_header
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
_STOPWORDS = _ENGLISH_STOPWORDS | _HINDI_STOPWORDS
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
        tokens.append(token)
    return tokens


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
    ) -> None:
        if not chunks:
            raise ValueError("HybridRetriever requires at least one chunk")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

        self._chunks = list(chunks)
        self._embedder = embedder
        self.rrf_k = rrf_k
        self.min_dense_score = min_dense_score
        self.min_rrf_score = min_rrf_score
        self.min_bm25_score = min_bm25_score

        raw_matrix = embedder.embed_passages([chunk.text for chunk in self._chunks])
        self._dense_matrix = _l2_normalize_2d(np.asarray(raw_matrix, dtype=np.float32))
        if self._dense_matrix.ndim != 2 or self._dense_matrix.shape[0] != len(
            self._chunks
        ):
            raise ValueError("Embedder returned invalid passage embedding matrix shape")

        tokenized_all = [tokenize(chunk.text) for chunk in self._chunks]
        self._all_bm25 = BM25Okapi(tokenized_all)

        self._active_indices = [
            idx
            for idx, chunk in enumerate(self._chunks)
            if chunk.meta.status == "active"
        ]
        self._active_dense_matrix = (
            self._dense_matrix[self._active_indices]
            if self._active_indices
            else np.empty((0, self._dense_matrix.shape[1]), dtype=np.float32)
        )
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
            bm25_index: BM25Okapi | None = self._all_bm25
        else:
            candidate_indices = self._active_indices
            dense_matrix = self._active_dense_matrix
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
        dense_scores = dense_matrix @ query_vec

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

        ranked_local = sorted(
            range(num_candidates),
            key=lambda i: (
                -float(rrf_scores[i]),
                -float(dense_scores[i]),
                -float(bm25_scores[i]),
            ),
        )[:top_k]

        top_local = ranked_local[0]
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

"""Tests for eval/bench_semantic_cache.py 40-pair adversarial gate."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = REPO_ROOT / "eval" / "bench_semantic_cache.py"

try:
    from rag_core.retriever import tokenize
except ModuleNotFoundError:
    sys.path.insert(0, str(REPO_ROOT / "packages" / "rag_core" / "src"))
    from rag_core.retriever import tokenize


class _IdenticalEmbedder:
    """Worst-case embedder returning identical vectors to prove 0% FP relies on locks."""

    def embed_passages(self, texts: list[str]) -> NDArray[np.float32]:
        return np.ones((len(texts), 8), dtype=np.float32) / np.sqrt(8.0)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        _ = text
        return np.ones(8, dtype=np.float32) / np.sqrt(8.0)


class _HashEmbedder:
    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _encode(self, text: str) -> NDArray[np.float32]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 0.0 else vec

    def embed_passages(self, texts: list[str]) -> NDArray[np.float32]:
        return np.vstack([self._encode(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        return self._encode(text)


def _load_bench_module() -> Any:
    spec = importlib.util.spec_from_file_location("bench_semantic_cache", BENCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_semantic_cache"] = module
    spec.loader.exec_module(module)
    return module


def test_adversarial_benchmark_structure_and_zero_false_positives() -> None:
    bench = _load_bench_module()
    assert len(bench.PARAPHRASE_CASES) == 20
    assert len(bench.HARD_NEGATIVE_CASES) == 20

    # Even under a worst-case identical-embedding adversary, Layers 1-5 enforce 0/20 FP.
    report_worst = bench.run_benchmark(
        embedder=_IdenticalEmbedder(),
        similarity_threshold=0.92,
    )
    assert report_worst["seeded_entries"] == 20
    assert report_worst["false_positives"] == 0
    assert report_worst["false_positive_rate"] == 0.0

    # Sanity check with deterministic hash embedder as well.
    report_hash = bench.run_benchmark(
        embedder=_HashEmbedder(),
        similarity_threshold=0.80,
    )
    assert report_hash["false_positives"] == 0
    assert report_hash["true_hits"] >= 1

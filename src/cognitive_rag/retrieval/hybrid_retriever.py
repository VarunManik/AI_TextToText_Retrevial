"""Hybrid retriever via Reciprocal Rank Fusion (RRF).

Fuses BM25 sparse and dense rankings without requiring score
calibration between systems. RRF assigns each candidate a score of
``sum_i 1 / (k + rank_i(d))``, where ``rank_i(d)`` is the position of
document ``d`` in the i-th ranking (1-based) and ``k`` is a smoothing
constant (default 60). RRF is the de facto fusion algorithm in
TREC-style evaluation and is shown to be remarkably robust to system
heterogeneity (Cormack et al., SIGIR 2009).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .bm25_retriever import BM25Retriever
from .dense_retriever import DenseRetriever


@dataclass
class HybridHit:
    chunk_index: int
    score: float


class HybridRetriever:
    def __init__(self, rrf_k: int = 60) -> None:
        self.rrf_k = rrf_k
        self.bm25 = BM25Retriever()
        self.dense = DenseRetriever()
        self._n: int = 0

    def fit(self, texts: Iterable[str]) -> "HybridRetriever":
        texts = list(texts)
        self._n = len(texts)
        self.bm25.fit(texts)
        self.dense.fit(texts)
        return self

    def query(self, q: str, top_k: int = 10,
              candidate_pool: int = 20) -> list[HybridHit]:
        bm25_hits = self.bm25.query(q, top_k=candidate_pool)
        dense_hits = self.dense.query(q, top_k=candidate_pool)

        scores: dict[int, float] = {}
        for r, hit in enumerate(bm25_hits, start=1):
            scores[hit.chunk_index] = scores.get(hit.chunk_index, 0.0) \
                + 1.0 / (self.rrf_k + r)
        for r, hit in enumerate(dense_hits, start=1):
            scores[hit.chunk_index] = scores.get(hit.chunk_index, 0.0) \
                + 1.0 / (self.rrf_k + r)

        fused = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        return [HybridHit(idx, score) for idx, score in fused]

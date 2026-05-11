"""Dense retriever over LSA embeddings.

Uses cosine similarity (equivalent to inner product since the embedder
L2-normalises its outputs). For corpora up to ~10^5 chunks this exact
search is faster than approximate nearest-neighbour indexing and adds
no dependencies. If you swap in a bi-encoder and scale beyond that,
replace ``query`` with a FAISS index call.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .embedder import LSAEmbedder, EmbedderConfig


@dataclass
class DenseHit:
    chunk_index: int
    score: float


class DenseRetriever:
    def __init__(self, embedder: LSAEmbedder | None = None) -> None:
        self.embedder = embedder or LSAEmbedder()
        self._matrix: np.ndarray | None = None

    def fit(self, texts: Iterable[str]) -> "DenseRetriever":
        texts = list(texts)
        self._matrix = self.embedder.fit_transform(texts)
        return self

    def query(self, q: str, top_k: int = 10) -> list[DenseHit]:
        if self._matrix is None:
            raise RuntimeError("DenseRetriever must be fit before query.")
        qv = self.embedder.transform([q])  # (1, d)
        scores = self._matrix @ qv[0]  # (n,)
        idx = np.argsort(-scores)[:top_k]
        return [DenseHit(int(i), float(scores[int(i)])) for i in idx]

"""BM25 sparse retriever using rank-bm25."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi


_RE_WORD = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _RE_WORD.findall(text or "")]


@dataclass
class BM25Hit:
    chunk_index: int
    score: float


class BM25Retriever:
    """Thin BM25Okapi wrapper aligned to chunk indices."""

    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._tokenized_corpus: list[list[str]] = []

    def fit(self, texts: Iterable[str]) -> "BM25Retriever":
        self._tokenized_corpus = [_tokenize(t) for t in texts]
        if not self._tokenized_corpus:
            raise ValueError("Cannot fit BM25 on an empty corpus.")
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        return self

    def query(self, q: str, top_k: int = 10) -> list[BM25Hit]:
        if self._bm25 is None:
            raise RuntimeError("BM25Retriever must be fit before query.")
        q_tokens = _tokenize(q)
        scores = self._bm25.get_scores(q_tokens)
        if scores.size == 0:
            return []
        # Normalise scores so they're comparable across queries.
        max_score = float(np.max(scores))
        if max_score > 0:
            scores = scores / max_score
        idx = np.argsort(-scores)[:top_k]
        return [BM25Hit(int(i), float(scores[int(i)])) for i in idx]

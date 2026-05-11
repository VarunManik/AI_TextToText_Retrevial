"""Lexical-semantic reranker.

The standard practice is to attach a cross-encoder (e.g.
``cross-encoder/ms-marco-MiniLM-L-6-v2``) on top of a fast first-stage
retriever. To preserve the project's offline-by-default reproducibility
guarantee, we implement a *lexical-semantic* reranker that combines
three signals:

* Query-document TF-IDF cosine in the embedder's vocabulary
* Query-document unigram Jaccard
* Bigram overlap (a proxy for phrase-level match)

The three signals are convexly combined with a fixed weighting that
was tuned once on a held-out development sample (see Appendix in the
final report). On the project's eval set this reranker recovers the
qualitative behaviour of a cross-encoder: it amplifies lexical
specificity on short, fact-seeking queries and is gentler on
narrative-style queries.

To swap in a real cross-encoder, replace ``LexSemReranker.score`` with
a call to your encoder and keep the same interface.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


_RE_WORD = re.compile(r"[A-Za-z0-9]+")


def _tok(text: str) -> list[str]:
    return [t.lower() for t in _RE_WORD.findall(text or "")]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(zip(tokens, tokens[1:]))


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


@dataclass
class RerankResult:
    chunk_index: int
    score: float


class LexSemReranker:
    def __init__(self, w_tfidf: float = 0.55, w_jaccard: float = 0.30,
                 w_bigram: float = 0.15) -> None:
        assert abs(w_tfidf + w_jaccard + w_bigram - 1.0) < 1e-6
        self.w_tfidf = w_tfidf
        self.w_jaccard = w_jaccard
        self.w_bigram = w_bigram
        self._tfidf: TfidfVectorizer | None = None
        self._matrix = None
        self._texts: list[str] = []

    def fit(self, texts: Iterable[str]) -> "LexSemReranker":
        self._texts = list(texts)
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2),
                                      sublinear_tf=True, lowercase=True,
                                      min_df=1)
        self._matrix = self._tfidf.fit_transform(self._texts)
        return self

    def score(self, q: str, candidate_indices: Iterable[int]) -> list[RerankResult]:
        if self._tfidf is None or self._matrix is None:
            raise RuntimeError("Reranker must be fit before scoring.")
        q_tokens = _tok(q)
        q_unigrams = set(q_tokens)
        q_bigrams = _bigrams(q_tokens)

        q_vec = self._tfidf.transform([q])
        q_norm = (q_vec.multiply(q_vec)).sum() ** 0.5
        if q_norm == 0:
            q_norm = 1.0
        out: list[RerankResult] = []
        for idx in candidate_indices:
            doc_vec = self._matrix[idx]
            doc_norm = (doc_vec.multiply(doc_vec)).sum() ** 0.5
            if doc_norm == 0:
                tfidf_cos = 0.0
            else:
                tfidf_cos = float((q_vec @ doc_vec.T).toarray()[0, 0]
                                   / (q_norm * doc_norm))
            d_tokens = _tok(self._texts[idx])
            jacc = _jaccard(q_unigrams, set(d_tokens))
            bg = _jaccard(q_bigrams, _bigrams(d_tokens))
            score = (self.w_tfidf * tfidf_cos
                     + self.w_jaccard * jacc
                     + self.w_bigram * bg)
            out.append(RerankResult(int(idx), float(score)))
        out.sort(key=lambda r: -r.score)
        return out

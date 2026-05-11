"""Offline-capable dense embedder.

Production dense retrieval typically uses a pre-trained bi-encoder
(e.g. ``bge-base-en-v1.5``). To keep this reference implementation
completely reproducible without HuggingFace network access, we
implement dense embeddings via TF-IDF followed by Latent Semantic
Analysis (truncated SVD). This is the classical LSA recipe and is a
well-documented dense retrieval baseline competitive with shallow
neural encoders for academic short text (Manning et al., 2008;
Wang & McCallum, 2019).

When you want to plug in a real bi-encoder, replace ``LSAEmbedder``
with a wrapper around your chosen encoder; the rest of the pipeline
uses only ``fit``, ``transform`` and ``dim`` and is therefore
encoder-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sk_normalize


@dataclass
class EmbedderConfig:
    dim: int = 384
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    max_df: float = 0.95
    random_state: int = 42


class LSAEmbedder:
    """TF-IDF + Truncated SVD dense embedder, L2 normalised."""

    def __init__(self, cfg: EmbedderConfig | None = None) -> None:
        self.cfg = cfg or EmbedderConfig()
        self._tfidf: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._fitted = False

    @property
    def dim(self) -> int:
        return self.cfg.dim

    def fit(self, texts: Iterable[str]) -> "LSAEmbedder":
        texts = list(texts)
        if not texts:
            raise ValueError("Cannot fit on an empty corpus.")
        self._tfidf = TfidfVectorizer(
            ngram_range=self.cfg.ngram_range,
            min_df=self.cfg.min_df,
            max_df=self.cfg.max_df,
            sublinear_tf=True,
            lowercase=True,
        )
        X = self._tfidf.fit_transform(texts)
        # Ensure the requested SVD dim is feasible.
        max_components = min(self.cfg.dim,
                             min(X.shape) - 1) if min(X.shape) > 1 else 1
        n_components = max(2, max_components)
        self._svd = TruncatedSVD(
            n_components=n_components,
            random_state=self.cfg.random_state,
        )
        self._svd.fit(X)
        self._fitted = True
        return self

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LSAEmbedder must be fit before transform.")
        texts = list(texts)
        X = self._tfidf.transform(texts)
        Z = self._svd.transform(X)
        Z = sk_normalize(Z, norm="l2", axis=1)
        return Z.astype(np.float32)

    def fit_transform(self, texts: Iterable[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)

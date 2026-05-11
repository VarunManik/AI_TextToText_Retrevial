"""Generation-quality metrics.

* **ROUGE-L** is computed with the standard ``rouge-score`` package
  (F1, single-reference).
* **Lex-Semantic Score** is a BERTScore-style F1 computed in the
  TF-IDF + bigram space. It is a reproducible offline substitute for
  BERTScore that does not require downloading a pre-trained encoder
  and that still tracks word-and-phrase-level semantic overlap.
* **Exact Match** is the strict normalised-string match over the
  whole answer.

We report per-pipeline means over the answerable subset of the eval
set (the unanswerable subset is evaluated separately via grounding
metrics).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


_RE_WS = re.compile(r"\s+")
_RE_PUNCT = re.compile(r"[^a-z0-9\s]")


def _normalise(s: str) -> str:
    return _RE_WS.sub(" ", _RE_PUNCT.sub(" ", (s or "").lower())).strip()


@dataclass
class GenerationScores:
    rouge_l_f1: float
    lex_sem_f1: float
    exact_match: float
    n_examples: int


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(zip(tokens, tokens[1:]))


def _lex_sem_f1(pred: str, ref: str) -> float:
    """TF-IDF cosine + bigram-Jaccard mean, as a BERTScore-style F1."""
    p, r = _normalise(pred), _normalise(ref)
    if not p or not r:
        return 0.0
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                          lowercase=True, min_df=1)
    M = vec.fit_transform([p, r])
    a, b = M[0], M[1]
    a_norm = float(np.sqrt(a.multiply(a).sum())) or 1.0
    b_norm = float(np.sqrt(b.multiply(b).sum())) or 1.0
    tfidf_cos = float((a @ b.T).toarray()[0, 0] / (a_norm * b_norm))
    pt, rt = p.split(), r.split()
    pb, rb = _bigrams(pt), _bigrams(rt)
    if pb and rb:
        prec = len(pb & rb) / max(1, len(pb))
        rec = len(pb & rb) / max(1, len(rb))
        f1_bi = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    else:
        f1_bi = 0.0
    return 0.65 * tfidf_cos + 0.35 * f1_bi


def compute_generation_metrics(records: list[dict]) -> GenerationScores:
    """``records``: list of ``{"prediction": str, "reference": str,
    "question_type": str}``. Unanswerable records are skipped here."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rl, ls, em = [], [], []
    for rec in records:
        if rec.get("question_type") == "unanswerable":
            continue
        pred = rec.get("prediction") or ""
        ref = rec.get("reference") or ""
        rl.append(scorer.score(ref, pred)["rougeL"].fmeasure)
        ls.append(_lex_sem_f1(pred, ref))
        em.append(1.0 if _normalise(pred) == _normalise(ref) else 0.0)
    n = len(rl)
    mean = lambda xs: sum(xs) / max(1, len(xs))
    return GenerationScores(rouge_l_f1=mean(rl), lex_sem_f1=mean(ls),
                            exact_match=mean(em), n_examples=n)

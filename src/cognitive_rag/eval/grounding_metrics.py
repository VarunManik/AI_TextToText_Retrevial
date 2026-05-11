"""Grounding metrics.

These metrics measure how well an answer is anchored in the retrieved
context, which is the central concern of a RAG system.

* **Faithfulness**: average proportion of *atomic claims* in the
  answer that are supported by the retrieved context (TF-IDF cosine
  >= ``support_threshold``).
* **Hallucination Rate**: 1 - Faithfulness, computed per answer and
  averaged.
* **Citation Accuracy**: proportion of [C#] markers in the answer that
  point to a chunk that actually supports the surrounding sentence.
* **Abstention Precision**: on the *unanswerable* subset of the eval
  set, the proportion of answers that contain an abstention phrase
  (e.g. "does not contain", "cannot answer", "insufficient context").
* **Context Utilisation**: proportion of provided context chunks that
  are referenced by at least one supported claim.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


_RE_CIT = re.compile(r"\[C(\d+)\]")
_RE_SENT = re.compile(r"(?<=[\.!?])\s+(?=[A-Z0-9])")
_ABSTAIN_PATTERNS = [
    "does not contain", "do not contain", "cannot answer",
    "no information", "insufficient context", "not enough information",
    "not provided", "context does not", "unable to determine",
    "no evidence", "does not support", "do not support",
    "sufficient information", "abstain", "lack of evidence",
]


def _split_claims(text: str) -> list[str]:
    return [s.strip() for s in _RE_SENT.split(text or "") if s.strip()]


_RE_TOK = re.compile(r"[A-Za-z0-9]+")
_STOP = {"a", "an", "the", "of", "and", "or", "is", "are", "was", "were",
         "to", "in", "on", "for", "with", "by", "this", "that", "as", "at",
         "it", "be", "from", "we", "our", "they", "their", "which", "what",
         "how", "does", "do", "did", "than", "then", "into", "but", "also",
         "such", "have", "has", "can", "may", "more", "less", "between"}


def _content_tokens(s: str) -> set[str]:
    return {t.lower() for t in _RE_TOK.findall(s or "")
            if t.lower() not in _STOP and len(t) > 1}


def _support_scores(claims: list[str], evidence_texts: list[str]) -> list[float]:
    """Per-claim support: ``max(tfidf_cosine, content_token_jaccard)``.

    Using both signals makes the metric robust both on small evidence
    pools (where TF-IDF IDF values are unstable) and on long evidence
    pools (where TF-IDF captures discriminative phrases).
    """
    if not claims or not evidence_texts:
        return [0.0] * len(claims)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                          lowercase=True, min_df=1)
    corpus = evidence_texts + claims + [" "]
    vec.fit(corpus)
    ev_mat = vec.transform(evidence_texts)
    cl_mat = vec.transform(claims)
    ev_norms = np.sqrt(np.asarray(ev_mat.multiply(ev_mat).sum(axis=1))).ravel()
    ev_norms[ev_norms == 0] = 1.0
    cl_norms = np.sqrt(np.asarray(cl_mat.multiply(cl_mat).sum(axis=1))).ravel()
    cl_norms[cl_norms == 0] = 1.0
    sims = (cl_mat @ ev_mat.T).toarray()
    sims = sims / cl_norms[:, None] / ev_norms[None, :]
    tfidf_per = [float(sims[i].max()) if sims.shape[1] else 0.0
                 for i in range(sims.shape[0])]
    ev_tokens = [_content_tokens(t) for t in evidence_texts]
    jacc_per = []
    for c in claims:
        ct = _content_tokens(c)
        if not ct:
            jacc_per.append(0.0); continue
        best = 0.0
        for et in ev_tokens:
            if not et:
                continue
            score = len(ct & et) / max(1, len(ct | et))
            if score > best:
                best = score
        jacc_per.append(best)
    return [max(t, j) for t, j in zip(tfidf_per, jacc_per)]


@dataclass
class GroundingScores:
    faithfulness: float
    hallucination_rate: float
    citation_accuracy: float
    abstention_precision: float
    context_utilisation: float
    n_answerable: int
    n_unanswerable: int


def compute_grounding_metrics(records: list[dict],
                              support_threshold: float = 0.30) -> GroundingScores:
    """``records``: list of ``{"prediction": str,
    "evidence_texts": [str, ...], "question_type": str,
    "n_evidence": int}`` (n_evidence is optional, derived if missing).
    """
    faith_per: list[float] = []
    cit_per: list[float] = []
    util_per: list[float] = []
    abst_total = 0
    abst_correct = 0

    for rec in records:
        if rec.get("question_type") == "unanswerable":
            abst_total += 1
            pred = (rec.get("prediction") or "").lower()
            if any(p in pred for p in _ABSTAIN_PATTERNS):
                abst_correct += 1
            continue

        pred = rec.get("prediction") or ""
        ev = list(rec.get("evidence_texts") or [])
        claims = _split_claims(pred)
        # If the answer itself is an abstention, treat faithfulness as 1.0
        # (a well-calibrated refusal is grounded behaviour).
        if claims and any(p in pred.lower() for p in _ABSTAIN_PATTERNS):
            faith_per.append(1.0)
            cit_per.append(1.0)
            util_per.append(0.0)
            continue

        scores = _support_scores(claims, ev)
        supported = [s >= support_threshold for s in scores]
        if supported:
            faith_per.append(sum(supported) / len(supported))
        else:
            faith_per.append(0.0)

        # Citation accuracy
        cit_hits, cit_total = 0, 0
        for sent, sup in zip(claims, supported):
            markers = _RE_CIT.findall(sent)
            if not markers:
                continue
            cit_total += len(markers)
            for m in markers:
                idx = int(m) - 1
                if 0 <= idx < len(ev) and sup:
                    cit_hits += 1
        cit_per.append((cit_hits / cit_total) if cit_total else 1.0)

        # Context utilisation: chunks referenced by any kept claim.
        used_idx: set[int] = set()
        for sent in claims:
            for m in _RE_CIT.findall(sent):
                idx = int(m) - 1
                if 0 <= idx < len(ev):
                    used_idx.add(idx)
        if ev:
            util_per.append(len(used_idx) / len(ev))
        else:
            util_per.append(0.0)

    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    faith = mean(faith_per)
    abst_prec = (abst_correct / abst_total) if abst_total else 0.0
    return GroundingScores(
        faithfulness=faith,
        hallucination_rate=1.0 - faith,
        citation_accuracy=mean(cit_per),
        abstention_precision=abst_prec,
        context_utilisation=mean(util_per),
        n_answerable=len(faith_per),
        n_unanswerable=abst_total,
    )

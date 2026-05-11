"""Retrieval metrics: Recall@k, Precision@k, MRR, NDCG@k.

A retrieved evidence list is matched at the *document* level — i.e. a
retrieved chunk counts as a hit if its parent document ID is in the
gold-document set. This is the convention used by the BEIR benchmark
and avoids penalising the system for retrieving a different chunk of
the correct source.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class RetrievalScores:
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    precision_at_5: float
    mrr: float
    ndcg_at_10: float
    n_examples: int


def _per_query_recall_at_k(retrieved_docs: list[str],
                           gold_docs: set[str], k: int) -> float:
    if not gold_docs:
        return float("nan")  # excluded from averages
    hits = 0
    for d in retrieved_docs[:k]:
        if d in gold_docs:
            hits += 1
    return hits / len(gold_docs)


def _per_query_precision_at_k(retrieved_docs: list[str],
                              gold_docs: set[str], k: int) -> float:
    if not gold_docs:
        return float("nan")
    if k == 0:
        return 0.0
    sliced = retrieved_docs[:k]
    if not sliced:
        return 0.0
    hits = sum(1 for d in sliced if d in gold_docs)
    return hits / len(sliced)


def _per_query_mrr(retrieved_docs: list[str], gold_docs: set[str]) -> float:
    if not gold_docs:
        return float("nan")
    for rank, d in enumerate(retrieved_docs, start=1):
        if d in gold_docs:
            return 1.0 / rank
    return 0.0


def _per_query_ndcg(retrieved_docs: list[str],
                    gold_docs: set[str], k: int) -> float:
    if not gold_docs:
        return float("nan")
    dcg = 0.0
    for rank, d in enumerate(retrieved_docs[:k], start=1):
        if d in gold_docs:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(gold_docs), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _mean_ignore_nan(values: list[float]) -> float:
    finite = [v for v in values if not (v != v)]  # exclude NaN
    return sum(finite) / len(finite) if finite else 0.0


def compute_retrieval_metrics(per_query_records: list[dict]) -> RetrievalScores:
    """``per_query_records``: list of ``{"retrieved_doc_ids": [...],
    "gold_doc_ids": [...]}``."""
    r1, r3, r5, r10, p5, mrrs, ndcgs = [], [], [], [], [], [], []
    used = 0
    for rec in per_query_records:
        gold = set(rec.get("gold_doc_ids") or [])
        retrieved = list(rec.get("retrieved_doc_ids") or [])
        if not gold:
            continue
        used += 1
        r1.append(_per_query_recall_at_k(retrieved, gold, 1))
        r3.append(_per_query_recall_at_k(retrieved, gold, 3))
        r5.append(_per_query_recall_at_k(retrieved, gold, 5))
        r10.append(_per_query_recall_at_k(retrieved, gold, 10))
        p5.append(_per_query_precision_at_k(retrieved, gold, 5))
        mrrs.append(_per_query_mrr(retrieved, gold))
        ndcgs.append(_per_query_ndcg(retrieved, gold, 10))
    return RetrievalScores(
        recall_at_1=_mean_ignore_nan(r1),
        recall_at_3=_mean_ignore_nan(r3),
        recall_at_5=_mean_ignore_nan(r5),
        recall_at_10=_mean_ignore_nan(r10),
        precision_at_5=_mean_ignore_nan(p5),
        mrr=_mean_ignore_nan(mrrs),
        ndcg_at_10=_mean_ignore_nan(ndcgs),
        n_examples=used,
    )

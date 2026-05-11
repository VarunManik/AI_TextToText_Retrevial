from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cognitive_rag.eval.retrieval_metrics import compute_retrieval_metrics
from cognitive_rag.eval.generation_metrics import compute_generation_metrics
from cognitive_rag.eval.grounding_metrics import compute_grounding_metrics


def test_retrieval_perfect_recall():
    recs = [{"retrieved_doc_ids": ["d1", "d2"], "gold_doc_ids": ["d1"]}]
    s = compute_retrieval_metrics(recs)
    assert s.recall_at_1 == 1.0
    assert s.mrr == 1.0


def test_retrieval_missed():
    recs = [{"retrieved_doc_ids": ["x", "y"], "gold_doc_ids": ["d1"]}]
    s = compute_retrieval_metrics(recs)
    assert s.recall_at_5 == 0.0
    assert s.mrr == 0.0


def test_generation_exact_match():
    recs = [{"prediction": "The system improves recall.",
             "reference": "The system improves recall.",
             "question_type": "factual"}]
    s = compute_generation_metrics(recs)
    assert s.exact_match == 1.0
    assert s.rouge_l_f1 > 0.95


def test_grounding_faithfulness_supported():
    recs = [{"prediction": "BM25 ranks documents by term frequency.",
             "evidence_texts": ["BM25 is a term-frequency-based ranking algorithm."],
             "question_type": "factual"}]
    s = compute_grounding_metrics(recs)
    assert s.faithfulness > 0.0  # at least one supported claim


def test_grounding_abstention_unanswerable():
    recs = [{"prediction": "The provided context does not contain information.",
             "evidence_texts": ["unrelated"],
             "question_type": "unanswerable"}]
    s = compute_grounding_metrics(recs)
    assert s.abstention_precision == 1.0

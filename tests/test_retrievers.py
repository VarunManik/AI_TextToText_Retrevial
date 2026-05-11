from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cognitive_rag.retrieval.bm25_retriever import BM25Retriever
from cognitive_rag.retrieval.dense_retriever import DenseRetriever
from cognitive_rag.retrieval.hybrid_retriever import HybridRetriever
from cognitive_rag.retrieval.reranker import LexSemReranker


CORPUS = [
    "BM25 is a sparse retrieval algorithm based on term frequency",
    "Transformers are neural network architectures used in NLP",
    "Reciprocal rank fusion combines multiple ranking systems",
    "Federated learning trains models on decentralised data",
    "Vision transformers replace convolutional kernels with attention",
    "Attention mechanisms in transformers compute weighted token representations",
    "Sparse retrieval with BM25 ranks documents by term frequency and document frequency",
    "Dense retrieval relies on neural bi-encoders to embed queries and documents",
    "RRF aggregates ranks from heterogeneous retrieval systems robustly",
    "Federated averaging is the canonical aggregation rule for federated learning",
    "Neural transformers for natural language processing tasks dominate NLP benchmarks",
    "Convolutional networks were superseded by transformer models in vision tasks",
]


def test_bm25_top_hit_makes_sense():
    r = BM25Retriever().fit(CORPUS)
    hits = r.query("rank fusion ranking systems", top_k=3)
    top_ids = {h.chunk_index for h in hits}
    assert 2 in top_ids or 8 in top_ids


def test_dense_top_hit_makes_sense():
    r = DenseRetriever().fit(CORPUS)
    hits = r.query("transformer model for natural language", top_k=3)
    top_ids = {h.chunk_index for h in hits}
    # Any transformer-related entry should appear in top-3.
    assert top_ids & {1, 4, 5, 10, 11}


def test_hybrid_combines_signals():
    r = HybridRetriever().fit(CORPUS)
    hits = r.query("transformer attention", top_k=3, candidate_pool=6)
    assert any(h.chunk_index in (1, 4, 5, 10) for h in hits)


def test_reranker_orders_by_overlap():
    r = LexSemReranker().fit(CORPUS)
    out = r.score("rank fusion", list(range(len(CORPUS))))
    assert out[0].chunk_index in (2, 8)

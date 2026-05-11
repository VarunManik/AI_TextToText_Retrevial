from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataclasses import dataclass

from cognitive_rag.llm.extractive_client import ExtractiveLLMClient
from cognitive_rag.pipelines.standalone import StandaloneLLMPipeline
from cognitive_rag.pipelines.bm25_rag import BM25RAGPipeline
from cognitive_rag.pipelines.dense_rag import DenseRAGPipeline
from cognitive_rag.pipelines.enhanced_rag import EnhancedRAGPipeline
from cognitive_rag.pipelines.cognitive_rag import CognitiveRAGPipeline


@dataclass
class FakeChunk:
    chunk_id: str
    parent_doc_id: str
    text: str
    start_token: int = 0
    end_token: int = 0
    parent_metadata: dict = None


CHUNKS = [
    FakeChunk("d1::c0", "d1",
              "BM25 is a sparse retrieval algorithm based on term frequency. "
              "It is widely used in information retrieval as a strong baseline."),
    FakeChunk("d2::c0", "d2",
              "Transformers are neural network architectures based on "
              "self-attention. They achieve state of the art on NLP."),
    FakeChunk("d3::c0", "d3",
              "Reciprocal rank fusion combines BM25 and dense rankings. "
              "It is robust to score-scale differences across systems."),
    FakeChunk("d4::c0", "d4",
              "Federated learning trains models across decentralised devices "
              "without sharing raw data, preserving user privacy."),
]


def test_standalone_pipeline_runs():
    p = StandaloneLLMPipeline(ExtractiveLLMClient()).fit(CHUNKS)
    out = p.answer("What is BM25?")
    assert out.pipeline_name == "standalone_llm"
    assert out.answer  # non-empty


def test_bm25_pipeline_retrieves_relevant():
    p = BM25RAGPipeline(ExtractiveLLMClient(), top_k=2).fit(CHUNKS)
    out = p.answer("rank fusion across retrieval systems")
    assert "d3" in [e.parent_doc_id for e in out.evidence]


def test_dense_pipeline_retrieves():
    p = DenseRAGPipeline(ExtractiveLLMClient(), top_k=2,
                         embedder_dim=8).fit(CHUNKS)
    out = p.answer("transformer attention NLP")
    assert any(e.parent_doc_id == "d2" for e in out.evidence)


def test_enhanced_pipeline_returns_citations_when_grounded():
    p = EnhancedRAGPipeline(ExtractiveLLMClient(), top_k_final=2,
                             candidate_pool=4).fit(CHUNKS)
    out = p.answer("How does rank fusion work?")
    assert out.evidence  # something retrieved
    assert out.metadata["adaptive_k"] >= 1


def test_cognitive_pipeline_handles_comparative_query():
    p = CognitiveRAGPipeline(ExtractiveLLMClient(), top_k_final=2,
                              candidate_pool=4).fit(CHUNKS)
    out = p.answer("Compare BM25 and dense retrieval.")
    assert "subqueries" in out.metadata
    # The judge should produce at least one sentence or an explicit refusal.
    assert isinstance(out.answer, str) and len(out.answer) > 0


def test_cognitive_pipeline_abstains_on_unrelated_query():
    p = CognitiveRAGPipeline(ExtractiveLLMClient(), top_k_final=2,
                              candidate_pool=4).fit(CHUNKS)
    out = p.answer("Which paper proposes the QuantumLatent framework for "
                   "exo-planet captioning on the ZooDepth-9k benchmark?")
    assert "not" in out.answer.lower() or "context" in out.answer.lower()

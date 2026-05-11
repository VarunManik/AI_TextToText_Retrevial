"""Dense RAG: LSA bi-encoder + grounded LLM prompt."""
from __future__ import annotations

import time

from .base import (PipelineOutput, RAGPipeline, RetrievedEvidence,
                   SYSTEM_GROUNDED, format_user_prompt_with_context)
from ..llm import LLMClient
from ..retrieval.dense_retriever import DenseRetriever
from ..retrieval.embedder import LSAEmbedder, EmbedderConfig


class DenseRAGPipeline(RAGPipeline):
    name = "dense_rag"

    def __init__(self, llm: LLMClient, top_k: int = 5,
                 embedder_dim: int = 384) -> None:
        self.llm = llm
        self.top_k = top_k
        self.retriever = DenseRetriever(LSAEmbedder(EmbedderConfig(dim=embedder_dim)))
        self._chunks: list = []

    def fit(self, chunks: list) -> "DenseRAGPipeline":
        self._chunks = list(chunks)
        self.retriever.fit([c.text for c in self._chunks])
        return self

    def answer(self, question: str) -> PipelineOutput:
        t0 = time.perf_counter()
        hits = self.retriever.query(question, top_k=self.top_k)
        evidence = []
        for rank, h in enumerate(hits, start=1):
            chunk = self._chunks[h.chunk_index]
            evidence.append(RetrievedEvidence(
                chunk_index=h.chunk_index, chunk_id=chunk.chunk_id,
                parent_doc_id=chunk.parent_doc_id, score=h.score,
                text=chunk.text, rank=rank,
            ))
        user = format_user_prompt_with_context(question, [e.text for e in evidence])
        resp = self.llm.generate(system=SYSTEM_GROUNDED, user=user,
                                 max_tokens=320, temperature=0.2)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineOutput(
            pipeline_name=self.name, question=question, answer=resp.text,
            evidence=evidence, latency_ms=latency_ms,
            metadata={"llm_latency_ms": resp.latency_ms,
                      "n_retrieved": len(evidence)},
        )

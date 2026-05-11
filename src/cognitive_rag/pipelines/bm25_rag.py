"""BM25 + LLM baseline.

Sparse retrieval over chunk text, top-k passed to the LLM under a basic
grounding prompt. This isolates the contribution of dense semantic
retrieval over traditional keyword matching.
"""
from __future__ import annotations

import time

from .base import (PipelineOutput, RAGPipeline, RetrievedEvidence,
                   SYSTEM_GROUNDED, format_user_prompt_with_context)
from ..llm import LLMClient
from ..retrieval.bm25_retriever import BM25Retriever


class BM25RAGPipeline(RAGPipeline):
    name = "bm25_rag"

    def __init__(self, llm: LLMClient, top_k: int = 5) -> None:
        self.llm = llm
        self.top_k = top_k
        self.retriever = BM25Retriever()
        self._chunks: list = []

    def fit(self, chunks: list) -> "BM25RAGPipeline":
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

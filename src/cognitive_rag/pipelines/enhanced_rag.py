"""Enhanced RAG: hybrid retrieval + cross-encoder-style reranker +
adaptive-k + citation-enforced grounded prompting.

Addresses three of the four gaps from the Phase 2 literature review:
* Gap 2 (limited retrieval optimisation) — hybrid + reranker + adaptive-k
* Gap 3 (weak grounding enforcement)    — citation-enforced prompt
* Gap 4 (evaluation transparency)        — emits per-chunk citation metadata
  that the evaluator can audit (see ``eval/grounding_metrics.py``).
"""
from __future__ import annotations

import time

from .base import (PipelineOutput, RAGPipeline, RetrievedEvidence,
                   SYSTEM_GROUNDED_CITE, format_user_prompt_with_context)
from ..llm import LLMClient
from ..retrieval.hybrid_retriever import HybridRetriever
from ..retrieval.reranker import LexSemReranker


class EnhancedRAGPipeline(RAGPipeline):
    name = "enhanced_rag"

    def __init__(self, llm: LLMClient, *,
                 top_k_final: int = 5, candidate_pool: int = 20,
                 rrf_k: int = 60, adaptive_threshold: float = 0.15) -> None:
        self.llm = llm
        self.top_k_final = top_k_final
        self.candidate_pool = candidate_pool
        self.adaptive_threshold = adaptive_threshold
        self.retriever = HybridRetriever(rrf_k=rrf_k)
        self.reranker = LexSemReranker()
        self._chunks: list = []

    def fit(self, chunks: list) -> "EnhancedRAGPipeline":
        self._chunks = list(chunks)
        texts = [c.text for c in self._chunks]
        self.retriever.fit(texts)
        self.reranker.fit(texts)
        return self

    def _adaptive_k(self, reranked) -> int:
        """Cut off at the first drop below the threshold of the top score."""
        if not reranked:
            return 0
        top = reranked[0].score
        if top <= 0:
            return min(self.top_k_final, len(reranked))
        cutoff = top * self.adaptive_threshold
        keep = 0
        for r in reranked:
            if r.score >= cutoff and keep < self.top_k_final:
                keep += 1
            else:
                break
        return max(1, keep)

    def answer(self, question: str) -> PipelineOutput:
        t0 = time.perf_counter()
        first_stage = self.retriever.query(question,
                                           top_k=self.candidate_pool,
                                           candidate_pool=self.candidate_pool)
        candidate_indices = [h.chunk_index for h in first_stage]
        reranked = self.reranker.score(question, candidate_indices)
        k = self._adaptive_k(reranked)
        final = reranked[:k]
        evidence = []
        for rank, r in enumerate(final, start=1):
            chunk = self._chunks[r.chunk_index]
            evidence.append(RetrievedEvidence(
                chunk_index=r.chunk_index, chunk_id=chunk.chunk_id,
                parent_doc_id=chunk.parent_doc_id, score=r.score,
                text=chunk.text, rank=rank,
            ))
        user = format_user_prompt_with_context(question, [e.text for e in evidence])
        resp = self.llm.generate(system=SYSTEM_GROUNDED_CITE, user=user,
                                 max_tokens=320, temperature=0.2)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineOutput(
            pipeline_name=self.name, question=question, answer=resp.text,
            evidence=evidence, latency_ms=latency_ms,
            metadata={"llm_latency_ms": resp.latency_ms,
                      "n_retrieved": len(evidence),
                      "adaptive_k": k,
                      "candidate_pool": self.candidate_pool},
        )

"""Standalone LLM baseline: no retrieval, no grounding.

This pipeline isolates the parametric knowledge of the LLM, providing a
lower bound on grounded factuality. The system prompt is intentionally
neutral so this variant cannot accidentally benefit from retrieval-style
instructions.
"""
from __future__ import annotations

import time

from .base import (PipelineOutput, RAGPipeline, SYSTEM_BASIC)
from ..llm import LLMClient


class StandaloneLLMPipeline(RAGPipeline):
    name = "standalone_llm"

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def fit(self, chunks) -> "StandaloneLLMPipeline":
        # No indexing required.
        return self

    def answer(self, question: str) -> PipelineOutput:
        t0 = time.perf_counter()
        resp = self.llm.generate(system=SYSTEM_BASIC, user=question,
                                 max_tokens=256, temperature=0.2)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineOutput(
            pipeline_name=self.name,
            question=question,
            answer=resp.text,
            evidence=[],
            latency_ms=latency_ms,
            metadata={"llm_latency_ms": resp.latency_ms},
        )

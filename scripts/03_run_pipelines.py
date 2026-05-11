#!/usr/bin/env python3
"""Run every pipeline against the eval set and compute metrics.

Usage:
    python scripts/03_run_pipelines.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cognitive_rag.config import get_settings
from cognitive_rag.data.corpus_builder import load_corpus
from cognitive_rag.data.eval_set_builder import load_eval_set
from cognitive_rag.llm import make_llm
from cognitive_rag.pipelines.standalone import StandaloneLLMPipeline
from cognitive_rag.pipelines.bm25_rag import BM25RAGPipeline
from cognitive_rag.pipelines.dense_rag import DenseRAGPipeline
from cognitive_rag.pipelines.enhanced_rag import EnhancedRAGPipeline
from cognitive_rag.pipelines.cognitive_rag import CognitiveRAGPipeline
from cognitive_rag.eval.runner import evaluate_all


def main() -> None:
    llm_settings, pipe_settings, run_settings = get_settings()
    print(f"[03_run_pipelines] LLM provider = {llm_settings.provider}")
    llm = make_llm(llm_settings)
    print(f"[03_run_pipelines] Using LLM client: {llm}")

    corpus = load_corpus()
    eval_examples = load_eval_set()
    print(f"[03_run_pipelines] {len(corpus)} docs, {len(eval_examples)} eval qs")

    pipelines = [
        StandaloneLLMPipeline(llm),
        BM25RAGPipeline(llm, top_k=pipe_settings.top_k_retrieve),
        DenseRAGPipeline(llm, top_k=pipe_settings.top_k_retrieve,
                          embedder_dim=pipe_settings.embedding_dim),
        EnhancedRAGPipeline(llm, top_k_final=pipe_settings.top_k_retrieve,
                             candidate_pool=pipe_settings.top_k_rerank,
                             rrf_k=pipe_settings.rrf_k,
                             adaptive_threshold=pipe_settings.similarity_threshold),
        CognitiveRAGPipeline(llm, top_k_final=pipe_settings.top_k_retrieve,
                              candidate_pool=pipe_settings.top_k_rerank,
                              rrf_k=pipe_settings.rrf_k,
                              adaptive_threshold=pipe_settings.similarity_threshold,
                              decompose_max_subqs=pipe_settings.decompose_max_subqs,
                              reflection_threshold=pipe_settings.reflection_threshold),
    ]
    result = evaluate_all(pipelines, corpus, eval_examples,
                          chunk_size=pipe_settings.chunk_size_tokens,
                          overlap=pipe_settings.chunk_overlap_tokens)
    print(f"[03_run_pipelines] run_id={result['run_id']}")
    print(f"[03_run_pipelines] tables: {result['tables']}")
    for name, ps in result["pipelines"].items():
        print(f"  - {name}: "
              f"R@5={ps['recall_at_5']:.3f}  MRR={ps['mrr']:.3f}  "
              f"ROUGE-L={ps['rouge_l_f1']:.3f}  Faith={ps['faithfulness']:.3f}  "
              f"Lat(ms)={ps['latency_mean_ms']:.1f}")


if __name__ == "__main__":
    main()

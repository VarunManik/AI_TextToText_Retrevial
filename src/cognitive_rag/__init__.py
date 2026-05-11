"""Cognitive RAG — Phase 4 reference implementation.

A modular text-to-text Retrieval Augmented Generation framework that
extends classical RAG with three orchestration enhancements:

1. Adaptive Query Decomposition (QD)
2. Multi-Agent Debate over retrieved evidence (MAD)
3. Self-Reflective Refinement with NLI-style claim verification (SR)

Together these constitute the "Cognitive RAG" pipeline, which is
benchmarked against four baselines: a standalone LLM, BM25 + LLM,
Dense RAG, and an Enhanced RAG (hybrid + reranker + adaptive-k +
citation-enforced prompting).
"""

__version__ = "1.0.0"

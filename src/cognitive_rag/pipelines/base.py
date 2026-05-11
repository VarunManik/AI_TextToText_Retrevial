"""Base types shared by every RAG pipeline."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class RetrievedEvidence:
    chunk_index: int
    chunk_id: str
    parent_doc_id: str
    score: float
    text: str
    rank: int


@dataclass
class PipelineOutput:
    pipeline_name: str
    question: str
    answer: str
    evidence: list[RetrievedEvidence] = field(default_factory=list)
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------- Prompt templates ----------
SYSTEM_BASIC = (
    "You are a careful research assistant. Answer the user's question "
    "directly and concisely."
)

SYSTEM_GROUNDED = (
    "You are a research assistant. Answer the user's question using "
    "ONLY the provided context. If the context does not contain enough "
    "information, say that explicitly. Do not introduce facts that are "
    "not supported by the context."
)

SYSTEM_GROUNDED_CITE = (
    "You are a research assistant. Answer the user's question using "
    "ONLY the provided context. Cite which numbered chunks support "
    "each statement using bracket markers like [C1]. If the context "
    "does not contain enough information, say so."
)


def format_user_prompt_with_context(question: str,
                                    chunks: list[str]) -> str:
    blocks = []
    for i, ch in enumerate(chunks, start=1):
        blocks.append(f"[C{i}]\n{ch}")
    return ("Context:\n" + "\n\n".join(blocks) + "\n\nQuestion: " + question)


class RAGPipeline(ABC):
    """Common interface implemented by every pipeline variant."""

    name: str = "abstract"

    @abstractmethod
    def fit(self, chunks: list) -> "RAGPipeline":
        """Index ``chunks`` (a list of ``preprocessing.chunker.Chunk``)."""

    @abstractmethod
    def answer(self, question: str) -> PipelineOutput:
        """Answer a question end to end."""

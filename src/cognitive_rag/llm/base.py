"""Abstract LLM client.

Every backend (extractive offline, OpenAI, Gemini) implements the same
interface so pipelines can swap providers without changing logic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMResponse:
    text: str
    latency_ms: float
    provider: str
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class LLMClient(ABC):
    """Common interface implemented by every backend."""

    name: str = "abstract"

    @abstractmethod
    def generate(self, *, system: str, user: str,
                 max_tokens: int = 512, temperature: float = 0.2,
                 stop: Optional[list[str]] = None) -> LLMResponse:
        """Synchronous single-shot completion."""

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r}>"

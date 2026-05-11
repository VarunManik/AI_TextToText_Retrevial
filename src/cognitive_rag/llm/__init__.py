"""LLM factory.

Returns the configured backend, falling back to the extractive
deterministic backend whenever the requested provider is unavailable
(missing SDK or missing API key). This guarantees that the pipeline is
always runnable.
"""
from __future__ import annotations

from .base import LLMClient, LLMResponse
from .extractive_client import ExtractiveLLMClient
from ..config import LLMSettings


def make_llm(settings: LLMSettings | None = None) -> LLMClient:
    settings = settings or LLMSettings()
    provider = (settings.provider or "extractive").lower()

    if provider == "openai" and settings.openai_api_key:
        try:
            from .openai_client import OpenAIClient
            return OpenAIClient(api_key=settings.openai_api_key,
                                model=settings.openai_model)
        except ImportError:
            pass  # fall through to extractive

    if provider == "gemini" and settings.gemini_api_key:
        try:
            from .gemini_client import GeminiClient
            return GeminiClient(api_key=settings.gemini_api_key,
                                model=settings.gemini_model)
        except ImportError:
            pass

    return ExtractiveLLMClient()


__all__ = ["LLMClient", "LLMResponse", "make_llm", "ExtractiveLLMClient"]

"""OpenAI chat-completions backend.

This client is a thin wrapper around the OpenAI Python SDK. It is
imported lazily so that the project remains fully usable without the
``openai`` package installed; if the package or API key is missing the
factory in ``__init__.py`` falls back to the extractive backend.
"""
from __future__ import annotations

import time
from typing import Optional

from .base import LLMClient, LLMResponse


class OpenAIClient(LLMClient):
    name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:
            raise ImportError(
                "openai is required for the OpenAI backend. Install with "
                "`pip install openai` or use LLM_PROVIDER=extractive."
            ) from e
        self._client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, *, system: str, user: str,
                 max_tokens: int = 512, temperature: float = 0.2,
                 stop: Optional[list[str]] = None) -> LLMResponse:
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=choice.message.content or "",
            latency_ms=latency_ms,
            provider="openai",
            model=self.model,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )

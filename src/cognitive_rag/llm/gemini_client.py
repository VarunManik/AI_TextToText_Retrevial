"""Google Gemini backend.

Thin wrapper around the ``google-generativeai`` SDK. Lazy import keeps
the project usable without the SDK installed.
"""
from __future__ import annotations

import time
from typing import Optional

from .base import LLMClient, LLMResponse


class GeminiClient(LLMClient):
    name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash") -> None:
        try:
            import google.generativeai as genai  # type: ignore
        except ImportError as e:
            raise ImportError(
                "google-generativeai is required for the Gemini backend. "
                "Install with `pip install google-generativeai` or use "
                "LLM_PROVIDER=extractive."
            ) from e
        genai.configure(api_key=api_key)
        self._genai = genai
        self.model = model
        self._client = genai.GenerativeModel(model)

    def generate(self, *, system: str, user: str,
                 max_tokens: int = 512, temperature: float = 0.2,
                 stop: Optional[list[str]] = None) -> LLMResponse:
        t0 = time.perf_counter()
        prompt = f"{system}\n\n{user}"
        resp = self._client.generate_content(
            prompt,
            generation_config={
                "max_output_tokens": max_tokens,
                "temperature": temperature,
                "stop_sequences": stop or [],
            },
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = getattr(resp, "text", "") or ""
        usage = getattr(resp, "usage_metadata", None)
        return LLMResponse(
            text=text,
            latency_ms=latency_ms,
            provider="gemini",
            model=self.model,
            prompt_tokens=getattr(usage, "prompt_token_count", None),
            completion_tokens=getattr(usage, "candidates_token_count", None),
        )

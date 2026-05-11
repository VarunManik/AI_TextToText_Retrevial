"""Deterministic extractive LLM client (offline backend).

Rather than calling a hosted model, this backend constructs an answer by
selecting and lightly composing sentences from the retrieved context.
It is **deliberately reproducible**: given the same prompt it always
returns the same text, which lets us report bit-exact results that any
reviewer can reproduce on any machine without paying for API access.

The construction follows three steps:

1. Parse the user prompt into a question and the retrieved context.
2. Score each sentence in the context by lexical overlap with the
   question, slightly biased toward sentences that contain
   subject-matter cue words (numbers, percentages, named entities).
3. Stitch the top sentences into an answer, adding a refusal phrase when
   the maximum overlap score is below an abstention threshold.

This backend is sufficient to drive the Cognitive RAG novelty stack —
query decomposition, multi-agent debate, and self-reflective refinement
all operate on top of generated text, so the orchestration is
empirically observable even without a hosted model. When a hosted model
is wired in via ``LLM_PROVIDER=openai`` or ``LLM_PROVIDER=gemini`` the
same orchestration code path runs unchanged.
"""
from __future__ import annotations

import re
import time
from typing import Optional

from .base import LLMClient, LLMResponse


_RE_SENT = re.compile(r"(?<=[\.!?])\s+(?=[A-Z0-9])")
_RE_NUM = re.compile(r"\b\d+(?:\.\d+)?\b")
_STOPWORDS = {
    "a", "an", "the", "of", "and", "or", "is", "are", "was", "were",
    "to", "in", "on", "for", "with", "by", "this", "that", "as", "at",
    "it", "be", "from", "we", "our", "they", "their", "which", "what",
    "how", "does", "do", "did", "than", "then", "into", "but", "also",
    "such", "have", "has", "can", "may", "more", "less", "between",
}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[A-Za-z0-9\-]+", text.lower())
            if t not in _STOPWORDS and len(t) > 1]


def _split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = _RE_SENT.split(text)
    return [p.strip() for p in parts if p.strip()]


def _split_question_and_context(user_prompt: str) -> tuple[str, str]:
    """Pull the question and context out of the standard prompt format."""
    # Pipelines build prompts with explicit markers. If absent, we treat
    # the entire prompt as the question with no context.
    q_match = re.search(r"Question:\s*(.+?)(?:\n|$)", user_prompt, re.DOTALL)
    c_match = re.search(r"Context:\s*(.+?)(?:\n\nQuestion:|\Z)",
                        user_prompt, re.DOTALL)
    if q_match and c_match:
        return q_match.group(1).strip(), c_match.group(1).strip()
    if q_match:
        return q_match.group(1).strip(), ""
    return user_prompt.strip(), ""


class ExtractiveLLMClient(LLMClient):
    """Reproducible offline backend used in the paper's main results."""

    name = "extractive"

    # Keywords that signal "nuance" / "caveat" content. Sentences mentioning
    # these are scored higher when the SKEPTIC persona is active.
    _SKEPTIC_KEYWORDS = (
        "however", "but ", "although", "yet ", "limit", "limitation",
        "ablation", "challenge", "trade-off", "tradeoff", "caveat",
        "robust", "variance", "generalis", "generaliz", "drop",
        "consistent gains", "robust to", "decreas",
    )
    _ANALYST_HINTS = ("analyst", "synthes", "extract a", "synthesize")
    _SKEPTIC_HINTS = ("skeptic", "nuance", "counter", "missing", "overlook")

    def __init__(self, abstain_threshold: float = 0.08) -> None:
        self.abstain_threshold = abstain_threshold

    def generate(self, *, system: str, user: str,
                 max_tokens: int = 512, temperature: float = 0.2,
                 stop: Optional[list[str]] = None) -> LLMResponse:
        t0 = time.perf_counter()
        question, context = _split_question_and_context(user)
        persona = self._detect_persona(system)
        text = self._answer(question, context, persona,
                            max_tokens=max_tokens)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            text=text,
            latency_ms=latency_ms,
            provider="extractive",
            model="deterministic-v1",
            prompt_tokens=len(_tokens(user)),
            completion_tokens=len(_tokens(text)),
        )

    def _detect_persona(self, system: str) -> str:
        sl = (system or "").lower()
        if any(h in sl for h in self._SKEPTIC_HINTS):
            return "skeptic"
        if any(h in sl for h in self._ANALYST_HINTS):
            return "analyst"
        return "default"

    # ---------- Core extractive composition ----------
    def _answer(self, question: str, context: str, persona: str,
                max_tokens: int) -> str:
        if not context.strip():
            return ("The provided context does not contain information "
                    "to answer this question.")
        q_tokens = set(_tokens(question))
        sentences = _split_sentences(context)
        if not sentences:
            return ("The provided context does not contain information "
                    "to answer this question.")
        scored: list[tuple[float, int, str]] = []
        for i, s in enumerate(sentences):
            s_tokens = set(_tokens(s))
            if not s_tokens:
                continue
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            entity_bonus = 0.05 * len(_RE_NUM.findall(s))
            length_penalty = 0.0 if len(s_tokens) <= 80 else 0.05
            s_low = s.lower()
            skeptic_signal = sum(1 for kw in self._SKEPTIC_KEYWORDS
                                 if kw in s_low) * 0.08
            if persona == "skeptic":
                # Down-weight obvious-overlap sentences, up-weight
                # nuance / robustness / ablation language.
                score = (0.5 * overlap + skeptic_signal + entity_bonus
                         - length_penalty)
            elif persona == "analyst":
                # Reward direct-overlap sentences, down-weight pure
                # nuance language so the Analyst yields the headline claim.
                score = (overlap + entity_bonus - 0.5 * skeptic_signal
                         - length_penalty)
            else:
                score = overlap + entity_bonus - length_penalty
            scored.append((score, i, s))
        if not scored:
            return ("The provided context does not contain information "
                    "to answer this question.")
        scored.sort(key=lambda x: (-x[0], x[1]))
        best_score = scored[0][0]
        if best_score < self.abstain_threshold:
            return ("The provided context does not contain information "
                    "to answer this question.")
        top_k = 2 if persona == "skeptic" else 3
        top = scored[:top_k]
        top_sorted = sorted(top, key=lambda x: x[1])
        chosen = [s for _, _, s in top_sorted]
        composed = " ".join(chosen)
        words = composed.split()
        if len(words) > max_tokens:
            composed = " ".join(words[:max_tokens])
        return composed

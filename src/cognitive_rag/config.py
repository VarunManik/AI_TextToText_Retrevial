"""Centralized configuration for the Cognitive RAG project.

All paths, seeds, model names, and provider switches live here so that
scripts, pipelines, and tests share one source of truth.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:  # dotenv is optional at import time
    pass


# ---------- Project paths ----------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
EVAL_DIR = DATA_DIR / "eval_set"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
RUNS_DIR = RESULTS_DIR / "runs"
PAPER_FIG_DIR = PROJECT_ROOT / "paper" / "figures"

for _d in (DATA_DIR, CORPUS_DIR, EVAL_DIR, RESULTS_DIR, TABLES_DIR,
          FIGURES_DIR, RUNS_DIR, PAPER_FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------- Provider configuration ----------
@dataclass(frozen=True)
class LLMSettings:
    """LLM provider selection.

    `provider` is one of: ``extractive`` (default offline backend),
    ``openai``, or ``gemini``. The extractive backend is deterministic
    and requires no network access, so all results in this paper are
    reproducible without API keys.
    """
    provider: str = field(default_factory=lambda: os.environ.get("LLM_PROVIDER", "extractive").lower())
    openai_api_key: Optional[str] = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY") or None)
    openai_model: str = field(default_factory=lambda: os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    gemini_api_key: Optional[str] = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY") or None)
    gemini_model: str = field(default_factory=lambda: os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"))
    temperature: float = 0.2
    max_output_tokens: int = 512


# ---------- Pipeline configuration ----------
@dataclass(frozen=True)
class PipelineSettings:
    """Default hyperparameters; can be overridden per-run."""
    chunk_size_tokens: int = 256
    chunk_overlap_tokens: int = 40
    embedding_dim: int = 384
    top_k_retrieve: int = 5
    top_k_rerank: int = 20
    rrf_k: int = 60                       # Reciprocal Rank Fusion constant
    similarity_threshold: float = 0.15    # for adaptive-k cutoff
    decompose_max_subqs: int = 3          # cap for Cognitive RAG query decomposition
    debate_rounds: int = 2                # multi-agent debate rounds
    reflection_threshold: float = 0.22   # min context overlap to keep a claim
    citation_required: bool = True


# ---------- Run configuration ----------
@dataclass(frozen=True)
class RunSettings:
    seed: int = field(default_factory=lambda: int(os.environ.get("RANDOM_SEED", "42")))
    corpus_size: int = field(default_factory=lambda: int(os.environ.get("CORPUS_SIZE", "500")))
    eval_set_size: int = field(default_factory=lambda: int(os.environ.get("EVAL_SET_SIZE", "100")))


def get_settings() -> tuple[LLMSettings, PipelineSettings, RunSettings]:
    return LLMSettings(), PipelineSettings(), RunSettings()


# Public path constants for scripts and tests.
__all__ = [
    "PROJECT_ROOT", "SRC_DIR", "DATA_DIR", "CORPUS_DIR", "EVAL_DIR",
    "RESULTS_DIR", "TABLES_DIR", "FIGURES_DIR", "RUNS_DIR", "PAPER_FIG_DIR",
    "LLMSettings", "PipelineSettings", "RunSettings", "get_settings",
]

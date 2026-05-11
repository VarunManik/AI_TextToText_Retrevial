#!/usr/bin/env python3
"""Run the entire pipeline end-to-end.

    python scripts/run_all.py

This is the canonical "reproduce the paper's results from scratch" entry
point. With the default ``LLM_PROVIDER=extractive`` it runs entirely
offline and produces deterministic results.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    "01_build_corpus.py",
    "02_build_eval_set.py",
    "03_run_pipelines.py",
    "04_ablation.py",
    "05_generate_figures.py",
]


def main() -> None:
    for step in STEPS:
        print(f"\n=== running {step} ===")
        rc = subprocess.call([sys.executable, str(HERE / step)])
        if rc != 0:
            raise SystemExit(f"step {step} failed with code {rc}")
    print("\n[run_all] complete")


if __name__ == "__main__":
    main()

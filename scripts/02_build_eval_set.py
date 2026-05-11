#!/usr/bin/env python3
"""Build the evaluation question-answer set.

Usage:
    python scripts/02_build_eval_set.py [--size 100] [--seed 7]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cognitive_rag.data.corpus_builder import load_corpus
from cognitive_rag.data.eval_set_builder import build_eval_set, save_eval_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    corpus = load_corpus()
    examples = build_eval_set(corpus, n_total=args.size, seed=args.seed)
    path = save_eval_set(examples)
    print(f"[02_build_eval_set] wrote {len(examples)} examples to {path}")
    # quick mix breakdown
    from collections import Counter
    print("[02_build_eval_set] type distribution: "
          + ", ".join(f"{k}={v}" for k, v in
                      Counter(e.question_type for e in examples).items()))


if __name__ == "__main__":
    main()

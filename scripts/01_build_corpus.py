#!/usr/bin/env python3
"""Build the AI/ML research-paper corpus.

Usage:
    python scripts/01_build_corpus.py [--size 500] [--seed 42]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make sibling `src/` importable without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cognitive_rag.data.corpus_builder import build_corpus, save_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    docs = build_corpus(n_docs=args.size, seed=args.seed)
    path = save_corpus(docs)
    print(f"[01_build_corpus] wrote {len(docs)} documents to {path}")


if __name__ == "__main__":
    main()

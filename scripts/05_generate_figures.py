#!/usr/bin/env python3
"""Generate figures from the produced tables.

Reads ``results/tables/main_results.csv``,
``results/tables/per_question_type.csv``, and
``results/tables/ablation.csv``; writes PDF figures to
``results/figures/`` and copies them to ``paper/figures/``.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cognitive_rag.viz.figures import make_all_figures


def main() -> None:
    out = make_all_figures()
    print("[05_generate_figures] wrote figures:")
    for k, v in out.items():
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()

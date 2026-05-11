"""Plotting routines for the Phase 4 paper.

All figures use a colour-blind-safe palette and a consistent style.
Each figure is saved both under ``results/figures/`` and copied to
``paper/figures/`` for LaTeX inclusion.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import FIGURES_DIR, PAPER_FIG_DIR, TABLES_DIR


PIPELINE_ORDER = ["standalone_llm", "bm25_rag", "dense_rag",
                  "enhanced_rag", "cognitive_rag"]
PIPELINE_LABEL = {
    "standalone_llm": "Standalone LLM",
    "bm25_rag": "BM25 RAG",
    "dense_rag": "Dense RAG",
    "enhanced_rag": "Enhanced RAG",
    "cognitive_rag": "Cognitive RAG",
}
PALETTE = {
    "standalone_llm": "#999999",
    "bm25_rag": "#1f77b4",
    "dense_rag": "#2ca02c",
    "enhanced_rag": "#ff7f0e",
    "cognitive_rag": "#d62728",
}


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def _save(fig, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / name
    fig.savefig(out)
    shutil.copy(out, PAPER_FIG_DIR / name)
    plt.close(fig)
    return out


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------- Figures ----------
def figure_retrieval_metrics(main_csv: Path) -> Path:
    rows = _read_csv(main_csv)
    rows = [r for r in rows if r["pipeline"] in PIPELINE_ORDER
            and r["pipeline"] != "standalone_llm"]
    rows.sort(key=lambda r: PIPELINE_ORDER.index(r["pipeline"]))
    metrics = [("recall_at_5", "Recall@5"),
               ("mrr", "MRR"),
               ("ndcg_at_10", "nDCG@10")]
    x = np.arange(len(metrics))
    width = 0.18
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for i, r in enumerate(rows):
        vals = [float(r[k]) for k, _ in metrics]
        ax.bar(x + i * width, vals, width=width,
               label=PIPELINE_LABEL[r["pipeline"]],
               color=PALETTE[r["pipeline"]])
    ax.set_xticks(x + width * (len(rows) - 1) / 2)
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_ylabel("Score")
    ax.set_title("Retrieval Quality Across Pipelines")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", ncol=2, fontsize=8, frameon=False)
    return _save(fig, "fig_retrieval_metrics.pdf")


def figure_generation_grounding(main_csv: Path) -> Path:
    rows = _read_csv(main_csv)
    rows.sort(key=lambda r: PIPELINE_ORDER.index(r["pipeline"]))
    metrics = [("rouge_l_f1", "ROUGE-L"),
               ("lex_sem_f1", "Lex-Sem F1"),
               ("faithfulness", "Faithfulness"),
               ("citation_accuracy", "Citation Acc.")]
    x = np.arange(len(metrics))
    width = 0.16
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, r in enumerate(rows):
        vals = [float(r[k]) for k, _ in metrics]
        ax.bar(x + i * width, vals, width=width,
               label=PIPELINE_LABEL[r["pipeline"]],
               color=PALETTE[r["pipeline"]])
    ax.set_xticks(x + width * (len(rows) - 1) / 2)
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_ylabel("Score")
    ax.set_title("Generation and Grounding Quality Across Pipelines")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", ncol=2, fontsize=8, frameon=False)
    return _save(fig, "fig_generation_grounding.pdf")


def figure_per_question_type(per_type_csv: Path) -> Path:
    rows = _read_csv(per_type_csv)
    # Pivot into pipeline x question_type
    pipelines = sorted({r["pipeline"] for r in rows},
                       key=lambda p: PIPELINE_ORDER.index(p))
    qtypes = sorted({r["question_type"] for r in rows})
    matrix = np.zeros((len(pipelines), len(qtypes)))
    for r in rows:
        i = pipelines.index(r["pipeline"])
        j = qtypes.index(r["question_type"])
        matrix[i, j] = float(r["lex_sem_f1"])

    x = np.arange(len(qtypes))
    width = 0.16
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    for i, p in enumerate(pipelines):
        ax.bar(x + i * width, matrix[i], width=width,
               label=PIPELINE_LABEL[p], color=PALETTE[p])
    ax.set_xticks(x + width * (len(pipelines) - 1) / 2)
    ax.set_xticklabels([q.replace("_", " ") for q in qtypes])
    ax.set_ylabel("Lex-Sem F1")
    ax.set_title("Quality by Question Type")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", ncol=2, fontsize=8, frameon=False)
    return _save(fig, "fig_per_question_type.pdf")


def figure_latency_quality(main_csv: Path) -> Path:
    rows = _read_csv(main_csv)
    rows.sort(key=lambda r: PIPELINE_ORDER.index(r["pipeline"]))
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for r in rows:
        ax.scatter(float(r["latency_mean_ms"]), float(r["rouge_l_f1"]),
                   s=110, color=PALETTE[r["pipeline"]],
                   label=PIPELINE_LABEL[r["pipeline"]],
                   edgecolors="white", linewidths=1.2, zorder=3)
        ax.annotate(PIPELINE_LABEL[r["pipeline"]],
                    (float(r["latency_mean_ms"]), float(r["rouge_l_f1"])),
                    xytext=(7, 4), textcoords="offset points",
                    fontsize=8)
    ax.set_xlabel("Mean Latency (ms / query)")
    ax.set_ylabel("ROUGE-L F1")
    ax.set_title("Latency vs Quality Trade-off")
    ax.grid(alpha=0.3, zorder=0)
    return _save(fig, "fig_latency_quality.pdf")


def figure_ablation(ablation_csv: Path) -> Path:
    rows = _read_csv(ablation_csv)
    variants = [r["variant"] for r in rows]
    metric_keys = ["faithfulness", "citation_accuracy", "lex_sem_f1"]
    metric_labels = ["Faithfulness", "Citation Acc.", "Lex-Sem F1"]
    x = np.arange(len(metric_keys))
    width = 0.13
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    palette = plt.cm.viridis(np.linspace(0.15, 0.85, len(variants)))
    for i, r in enumerate(rows):
        vals = [float(r[k]) for k in metric_keys]
        ax.bar(x + i * width, vals, width=width, label=r["variant"],
               color=palette[i])
    ax.set_xticks(x + width * (len(rows) - 1) / 2)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study: Cognitive RAG Components")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", ncol=2, fontsize=8, frameon=False)
    return _save(fig, "fig_ablation.pdf")


def figure_architecture() -> Path:
    """Render a text-based architecture diagram via matplotlib boxes."""
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, label, color="#eef3fa", edge="#1f4e79", bold=False):
        from matplotlib.patches import FancyBboxPatch
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                           linewidth=1.2, edgecolor=edge, facecolor=color)
        ax.add_patch(p)
        weight = "bold" if bold else "normal"
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=9, weight=weight, wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.1,
                                    color="#444444"))

    # Row 1: question + corpus
    box(0.2, 5.1, 1.9, 0.9, "User\nQuestion", color="#fef6e7", edge="#c6873f")
    box(7.9, 5.1, 1.9, 0.9, "Corpus\n(500 abstracts)", color="#fef6e7",
        edge="#c6873f")

    # Row 2: QD + chunker
    box(0.2, 3.8, 2.4, 0.9, "Query Decomposition\n(QD)",
        color="#e7f6ef", edge="#2a7d4f", bold=True)
    box(7.4, 3.8, 2.4, 0.9, "Chunker +\nIndex (BM25 + LSA)",
        color="#eef3fa", edge="#1f4e79")

    # Row 3: hybrid + rerank + adaptive k
    box(2.9, 2.5, 4.2, 0.9, "Hybrid Retrieval (RRF) +\nReranker + Adaptive-k",
        color="#eef3fa", edge="#1f4e79", bold=True)

    # Row 4: MAD
    box(0.2, 1.2, 2.4, 0.9, "Analyst LLM",
        color="#fdeeee", edge="#a33", bold=True)
    box(2.9, 1.2, 2.0, 0.9, "Skeptic LLM",
        color="#fdeeee", edge="#a33", bold=True)
    box(5.2, 1.2, 1.9, 0.9, "Judge\n(reconcile)",
        color="#fdeeee", edge="#a33", bold=True)

    # Row 5: SR + output
    box(7.4, 1.2, 2.4, 0.9, "Self-Reflective\nRefinement (SR)",
        color="#f3eafc", edge="#5e2ca5", bold=True)
    box(3.6, 0.0, 2.8, 0.9, "Grounded Answer\n+ [C#] Citations",
        color="#eaeaea", edge="#444")

    # Arrows
    arrow(1.15, 5.1, 1.4, 4.7)              # question -> QD
    arrow(8.85, 5.1, 8.6, 4.7)              # corpus -> chunker
    arrow(1.4, 3.8, 4.6, 3.4)               # QD -> retriever
    arrow(8.6, 3.8, 5.6, 3.4)               # index -> retriever
    arrow(5.0, 2.5, 1.4, 2.1)               # retriever -> Analyst
    arrow(5.0, 2.5, 3.9, 2.1)               # retriever -> Skeptic
    arrow(2.6, 1.65, 2.9, 1.65)             # Analyst -> Skeptic? for chain
    arrow(2.6, 1.65, 5.2, 1.65)             # Analyst -> Judge
    arrow(4.9, 1.65, 5.2, 1.65)             # Skeptic -> Judge
    arrow(7.1, 1.65, 7.4, 1.65)             # Judge -> SR
    arrow(8.0, 1.2, 5.5, 0.9)               # SR -> answer

    ax.set_title("Cognitive RAG Architecture", fontsize=11, weight="bold")
    return _save(fig, "fig_architecture.pdf")


def make_all_figures(main_csv: Path | None = None,
                     per_type_csv: Path | None = None,
                     ablation_csv: Path | None = None) -> dict:
    _setup_style()
    main_csv = main_csv or (TABLES_DIR / "main_results.csv")
    per_type_csv = per_type_csv or (TABLES_DIR / "per_question_type.csv")
    ablation_csv = ablation_csv or (TABLES_DIR / "ablation.csv")
    out = {}
    out["architecture"] = str(figure_architecture())
    if main_csv.exists():
        out["retrieval"] = str(figure_retrieval_metrics(main_csv))
        out["gen_grounding"] = str(figure_generation_grounding(main_csv))
        out["latency_quality"] = str(figure_latency_quality(main_csv))
    if per_type_csv.exists():
        out["per_type"] = str(figure_per_question_type(per_type_csv))
    if ablation_csv.exists():
        out["ablation"] = str(figure_ablation(ablation_csv))
    return out

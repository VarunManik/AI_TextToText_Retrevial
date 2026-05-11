"""End-to-end evaluation orchestrator.

Given a corpus, an eval set, and a set of pipelines, this module:

1. Chunks the corpus and fits every pipeline on the chunks.
2. Iterates the eval set, calling each pipeline's ``answer()``.
3. Records per-query outputs (prediction, retrieved doc IDs, evidence
   texts, latency) under ``results/runs/<pipeline>/<run_id>/``.
4. Computes the three metric families (retrieval, generation,
   grounding) per pipeline and writes a CSV summary plus per-question
   breakdowns to ``results/tables/``.
"""
from __future__ import annotations

import csv
import json
import statistics
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from ..config import RUNS_DIR, TABLES_DIR
from ..preprocessing.chunker import chunk_corpus
from .retrieval_metrics import compute_retrieval_metrics
from .generation_metrics import compute_generation_metrics
from .grounding_metrics import compute_grounding_metrics


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _save_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def run_pipeline(pipeline, eval_examples: list, run_root: Path) -> dict:
    rows: list[dict] = []
    latencies: list[float] = []
    by_type_latency: dict[str, list[float]] = {}
    for ex in eval_examples:
        t0 = time.perf_counter()
        out = pipeline.answer(ex.question)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(wall_ms)
        by_type_latency.setdefault(ex.question_type, []).append(wall_ms)
        rows.append({
            "qid": ex.qid,
            "question": ex.question,
            "question_type": ex.question_type,
            "target_domain": ex.target_domain,
            "reference": ex.reference_answer,
            "gold_doc_ids": list(ex.gold_doc_ids),
            "prediction": out.answer,
            "retrieved_doc_ids": [e.parent_doc_id for e in out.evidence],
            "retrieved_chunk_ids": [e.chunk_id for e in out.evidence],
            "evidence_texts": [e.text for e in out.evidence],
            "wall_ms": wall_ms,
            "pipeline_metadata": out.metadata,
        })
    _save_jsonl(run_root / "per_query.jsonl", rows)
    summary = {
        "pipeline": pipeline.name,
        "n_examples": len(rows),
        "latency_mean_ms": statistics.fmean(latencies) if latencies else 0.0,
        "latency_p50_ms": statistics.median(latencies) if latencies else 0.0,
        "latency_p95_ms": statistics.quantiles(latencies, n=20)[-1]
                          if len(latencies) >= 20 else max(latencies, default=0.0),
        "latency_by_type": {k: statistics.fmean(v) for k, v in by_type_latency.items()},
    }
    (run_root / "latency.json").write_text(json.dumps(summary, indent=2))
    return {"rows": rows, "latency_summary": summary}


def evaluate_all(pipelines: list, corpus: list, eval_examples: list,
                 chunk_size: int = 256, overlap: int = 40) -> dict:
    chunks = chunk_corpus(corpus, chunk_size=chunk_size, overlap=overlap)
    print(f"[runner] chunked {len(corpus)} docs -> {len(chunks)} chunks")

    rid = _run_id()
    out = {"run_id": rid, "chunks": len(chunks),
           "pipelines": {}, "tables": {}}

    summary_rows = []
    per_type_rows = []

    for pipe in pipelines:
        print(f"[runner] fitting {pipe.name}")
        pipe.fit(chunks)
        print(f"[runner] running {pipe.name} on {len(eval_examples)} questions")
        run_root = RUNS_DIR / rid / pipe.name
        result = run_pipeline(pipe, eval_examples, run_root)

        # Aggregate metric records
        ret_records = [{"retrieved_doc_ids": r["retrieved_doc_ids"],
                        "gold_doc_ids": r["gold_doc_ids"]} for r in result["rows"]]
        gen_records = [{"prediction": r["prediction"],
                        "reference": r["reference"],
                        "question_type": r["question_type"]} for r in result["rows"]]
        grd_records = [{"prediction": r["prediction"],
                        "evidence_texts": r["evidence_texts"],
                        "question_type": r["question_type"]} for r in result["rows"]]

        ret_scores = compute_retrieval_metrics(ret_records)
        gen_scores = compute_generation_metrics(gen_records)
        grd_scores = compute_grounding_metrics(grd_records)

        # Per-type breakdown for the headline metric (Lex-Sem F1)
        by_type: dict[str, list[float]] = {}
        from .generation_metrics import _lex_sem_f1
        for r in result["rows"]:
            if r["question_type"] == "unanswerable":
                continue
            by_type.setdefault(r["question_type"], []).append(
                _lex_sem_f1(r["prediction"], r["reference"]))
        for qt, vs in by_type.items():
            per_type_rows.append({
                "pipeline": pipe.name, "question_type": qt,
                "lex_sem_f1": sum(vs) / max(1, len(vs)),
                "n": len(vs),
            })

        ps = {
            "pipeline": pipe.name,
            **{k: round(v, 4) for k, v in asdict(ret_scores).items()
               if isinstance(v, (int, float))},
            **{k: round(v, 4) for k, v in asdict(gen_scores).items()
               if isinstance(v, (int, float))},
            **{k: round(v, 4) for k, v in asdict(grd_scores).items()
               if isinstance(v, (int, float))},
            "latency_mean_ms": round(result["latency_summary"]["latency_mean_ms"], 2),
            "latency_p95_ms": round(result["latency_summary"]["latency_p95_ms"], 2),
        }
        summary_rows.append(ps)
        out["pipelines"][pipe.name] = ps

    # Write summary tables
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    main_csv = TABLES_DIR / "main_results.csv"
    if summary_rows:
        cols = list(summary_rows[0].keys())
        with main_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in summary_rows:
                w.writerow(r)
        out["tables"]["main"] = str(main_csv)

    per_type_csv = TABLES_DIR / "per_question_type.csv"
    if per_type_rows:
        cols = ["pipeline", "question_type", "lex_sem_f1", "n"]
        with per_type_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in per_type_rows:
                w.writerow(r)
        out["tables"]["per_type"] = str(per_type_csv)

    (RUNS_DIR / rid / "summary.json").write_text(json.dumps(out, indent=2))
    return out

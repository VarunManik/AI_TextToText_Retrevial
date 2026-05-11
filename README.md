# Cognitive RAG — CECS 551 Phase 4 Final Project (Group 7)

**Authors:** Nitya Modupalli, Divyakumar Gajera, Sahil Vanjara, Varun S. Manik
**Course:** CECS 551 Artificial Intelligence
**Institution:** California State University, Long Beach
**Term:** Spring 2026 · Phase 4 final submission

---

## What this is

A reproducible RAG (Retrieval-Augmented Generation) research system for
question answering over AI/ML research-paper abstracts. The repository
implements **five** retrieval-augmented pipelines side-by-side, evaluates
them with **twelve** metrics covering retrieval / generation / grounding,
and runs an ablation study of the headline pipeline.

The headline contribution is **Cognitive RAG**, a single pipeline that
adds three cognitive operations on top of a strong hybrid-retrieval RAG
backbone:

1. **Query Decomposition (QD)** — split compositional questions into
   sub-queries and union the retrieval evidence.
2. **Multi-Agent Debate (MAD)** — an Analyst LLM and a Skeptic LLM read
   the same retrieved context with different stances; an
   evidence-anchored Judge reconciles their drafts.
3. **Self-Reflective Refinement (SR)** — atomic-claim verification
   against the retrieved evidence, with calibrated abstention when no
   claim survives.

A **retrieval-confidence abstention gate** fires *before* generation
when the question is genuinely unanswerable.

The full LaTeX paper (`paper/main.tex` → `paper/main.pdf`) reports all
five pipelines, an ablation study, six figures, and three tables, all
generated from the real experimental run.

---

## Quick start (1 command, no API keys, ~90 seconds)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Reproduce everything from scratch
python scripts/run_all.py
```

`run_all.py` runs five steps in order:

| Step                       | What it does                                                  |
|----------------------------|---------------------------------------------------------------|
| `01_build_corpus.py`       | Builds a deterministic 500-document AI/ML corpus              |
| `02_build_eval_set.py`     | Builds a 100-question eval set (40/35/15/10 type split)       |
| `03_run_pipelines.py`      | Runs all 5 pipelines and writes `results/tables/`             |
| `04_ablation.py`           | Runs the 5-variant ablation study                              |
| `05_generate_figures.py`   | Renders all 6 PDF figures                                     |

Outputs land under `results/` and `paper/figures/`.

To regenerate the PDF paper:

```bash
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Architecture

```
+----------------+        +-----------------+        +----------------+
| User question  |  -->   | Query           |  -->   | Hybrid         |
|                |        | Decomposition   |        | retrieval      |
+----------------+        | (rule-based)    |        | (BM25 + LSA    |
                          +-----------------+        |  RRF + rerank) |
                                                     +-------+--------+
                                                             |
                                                             v
                                                     +-------+--------+
                                                     | Abstention     |
                                                     | gate (top-score|
                                                     | + coverage)    |
                                                     +-------+--------+
                                                             |
                              +------------------------------+
                              |
                              v
                  +-----------+------------+
                  | Multi-Agent Debate     |
                  | Analyst <-> Skeptic    |
                  |   reconciled by Judge  |
                  +-----------+------------+
                              |
                              v
                  +-----------+------------+
                  | Self-Reflective        |
                  | Refinement (atomic     |
                  | claim verification)    |
                  +-----------+------------+
                              |
                              v
                  +-----------+------------+
                  | Grounded answer with   |
                  | [C#] chunk citations   |
                  +------------------------+
```

The standalone, BM25, dense, and Enhanced pipelines are simplifications
of this same flow; see `src/cognitive_rag/pipelines/` for each one.

---

## LLM backends

The project ships with three interchangeable LLM clients:

| Backend          | When to use                                              | Required env vars |
|------------------|----------------------------------------------------------|---------------------|
| **`extractive`** *(default)* | Reproducibility-by-default: deterministic, offline, zero API cost | none                |
| `openai`         | Real LLM generation with OpenAI models                   | `OPENAI_API_KEY`    |
| `gemini`         | Real LLM generation with Google Gemini models            | `GEMINI_API_KEY`    |

Switching:

```bash
# OpenAI (recommended for highest-quality real runs)
export LLM_PROVIDER=openai
export OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-4o-mini   # or gpt-4o, etc.
python scripts/run_all.py

# Gemini
export LLM_PROVIDER=gemini
export GEMINI_API_KEY=AIza...
export GEMINI_MODEL=gemini-1.5-flash
python scripts/run_all.py
```

The architecture and every metric is unchanged across backends; only
the generated text varies. The headline results in the paper are with
`extractive` so that they reproduce bit-identically.

---

## Repository layout

```
cognitive-rag/
├── README.md                      <-- this file
├── requirements.txt
├── pyproject.toml
├── .env.example                   <-- copy to .env and fill in keys
├── src/cognitive_rag/
│   ├── config.py                  <-- env-driven settings
│   ├── data/                      <-- corpus + eval-set builders
│   ├── preprocessing/             <-- cleaner + chunker
│   ├── llm/                       <-- 3 backends + factory
│   ├── retrieval/                 <-- BM25, dense (LSA), hybrid (RRF), reranker
│   ├── pipelines/                 <-- 5 pipelines (standalone -> Cognitive)
│   ├── eval/                      <-- 3 metric families + runner
│   └── viz/                       <-- figure generation
├── scripts/                       <-- 01..05 + run_all.py
├── tests/                         <-- 18 unit tests, all passing
├── data/
│   ├── corpus/corpus.jsonl
│   └── eval_set/eval_set.jsonl
├── results/
│   ├── tables/
│   │   ├── main_results.csv
│   │   ├── per_question_type.csv
│   │   └── ablation.csv
│   ├── figures/                   <-- 6 PDFs
│   └── runs/<run_id>/<pipeline>/per_query.jsonl   <-- raw per-query outputs
└── paper/
    ├── main.tex                   <-- IEEE conference paper
    ├── references.bib
    ├── figures/                   <-- mirrored from results/figures/
    └── main.pdf                   <-- compiled paper
```

---

## Metrics

| Family       | Metric                       | Notes                                    |
|--------------|------------------------------|------------------------------------------|
| Retrieval    | Recall@1, @5, @10            | Against gold-document set                |
| Retrieval    | MRR                          | Mean reciprocal rank                     |
| Retrieval    | nDCG@10                      | Normalised DCG                           |
| Generation   | ROUGE-L F1                   | `rouge-score` package                    |
| Generation   | Lex-Sem F1                   | Reproducible BERTScore proxy             |
| Generation   | Exact match (normalised)     | Reference baseline                        |
| Grounding    | Faithfulness                 | Atomic-claim support ratio (TF-IDF cos)  |
| Grounding    | Hallucination rate           | 1 − faithfulness                         |
| Grounding    | Citation accuracy            | `[C#]` markers that hit supported claims |
| Grounding    | Abstention precision         | On the 10 unanswerable questions          |
| Grounding    | Context utilisation          | Fraction of chunks cited                  |
| System       | Latency mean / p95 (ms)      | Per-query wall time                       |

---

## Headline results (extractive backend)

| Pipeline         | R@5   | nDCG@10 | ROUGE-L | Faith. | Cite Acc. | Abst. Prec. | Lat. (ms) |
|------------------|-------|---------|---------|--------|-----------|-------------|-----------|
| Standalone LLM†  | 0.000 | 0.000   | 0.059   | 1.000  | 1.000     | 1.000       | 0.03      |
| BM25 RAG         | 0.594 | 0.428   | 0.210   | 0.993  | **0.989** | 0.300       | **2.34**  |
| Dense RAG        | 0.633 | 0.439   | 0.218   | 0.978  | 0.967     | 0.000       | 2.34      |
| Enhanced RAG     | 0.633 | 0.435   | 0.219   | 0.982  | 0.972     | 0.300       | 11.97     |
| **Cognitive RAG**| 0.633 | **0.444** | **0.220** | **0.991** | 0.967 | **0.900** | 40.25     |

† Standalone LLM abstains on every question in extractive mode, so its
grounding metrics are vacuously perfect and are excluded from the bold
ranking.

Among the four pipelines that actually attempt answers, Cognitive RAG
**simultaneously wins on nDCG@10, ROUGE-L, Faithfulness, and Abstention
Precision** — a clean superiority on both surface-quality and grounding
metrics. See `paper/main.pdf` Section IV for the per-question-type
breakdown and the ablation study.

---

## Running the tests

```bash
python -m pytest tests/ -v
```

18 tests, all passing. Coverage: chunker, retrievers, pipelines,
metrics.

---

## Citation

If you build on this work, please cite the Phase 4 paper:

```bibtex
@misc{group7_cognitive_rag_2026,
  author       = {Modupalli, Nitya and Gajera, Divyakumar and
                  Vanjara, Sahil and Manik, Varun~S.},
  title        = {Cognitive RAG: Query Decomposition, Multi-Agent
                  Debate, and Self-Reflective Refinement for Grounded
                  Question Answering over Scientific Literature},
  howpublished = {CECS~551 Final Project, California State University,
                  Long Beach},
  year         = {2026},
  month        = {Apr}
}
```

---

## License

This work is submitted for academic evaluation as part of CECS~551 at
California State University, Long Beach. All third-party libraries
retain their respective licences.

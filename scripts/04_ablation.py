#!/usr/bin/env python3
"""Ablation study for Cognitive RAG components.

Compares five variants by enabling/disabling each component:
    * QD only       (no MAD, no SR)
    * MAD only      (no QD, no SR)
    * SR only       (no QD, no MAD)
    * QD + MAD      (no SR)
    * Full Cognitive RAG  (all three)

Writes the results to ``results/tables/ablation.csv``.
"""
from __future__ import annotations

import csv
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cognitive_rag.config import TABLES_DIR, get_settings
from cognitive_rag.data.corpus_builder import load_corpus
from cognitive_rag.data.eval_set_builder import load_eval_set
from cognitive_rag.llm import make_llm
from cognitive_rag.preprocessing.chunker import chunk_corpus
from cognitive_rag.pipelines.cognitive_rag import CognitiveRAGPipeline
from cognitive_rag.pipelines.base import PipelineOutput
from cognitive_rag.eval.generation_metrics import compute_generation_metrics
from cognitive_rag.eval.grounding_metrics import compute_grounding_metrics


class AblatedCognitiveRAG(CognitiveRAGPipeline):
    """Variant of Cognitive RAG with selectable components."""

    def __init__(self, llm, *, qd: bool, mad: bool, sr: bool, **kwargs):
        super().__init__(llm, **kwargs)
        self.qd = qd
        self.mad = mad
        self.sr = sr

    @property  # type: ignore[override]
    def name(self) -> str:                       # noqa: D401
        tag = "_".join(["qd" if self.qd else "noqd",
                        "mad" if self.mad else "nomad",
                        "sr" if self.sr else "nosr"])
        return f"cog_{tag}"

    def answer(self, question: str) -> PipelineOutput:
        from cognitive_rag.pipelines.cognitive_rag import (
            decompose_query, _judge_reconcile, self_reflect,
            SYSTEM_ANALYST, SYSTEM_SKEPTIC)
        from cognitive_rag.pipelines.base import (
            format_user_prompt_with_context, RetrievedEvidence)
        import re
        import time

        t0 = time.perf_counter()

        # Stage 1: QD
        if self.qd:
            sub_queries = decompose_query(question,
                                          max_subqs=self.decompose_max_subqs)
        else:
            from cognitive_rag.pipelines.cognitive_rag import SubQuery
            sub_queries = [SubQuery(question, "primary")]

        # Retrieve
        seen, merged = set(), []
        for sq in sub_queries:
            for ev in self._retrieve_for(sq.text):
                if ev.chunk_index in seen:
                    continue
                seen.add(ev.chunk_index)
                merged.append(ev)
        merged = merged[:max(self.top_k_final, 7)]

        # Retrieval-confidence gate - part of Cognitive RAG's core design,
        # so it is on across all ablation variants. The QD/MAD/SR ablation
        # therefore isolates each cognitive stage's contribution above and
        # beyond the gate.
        top_score = max((e.score for e in merged), default=0.0)
        _GENERIC = {"approach", "method", "model", "perform", "performs",
                    "achieve", "achieves", "measured", "show", "shows",
                    "report", "reports", "use", "uses", "used", "compare",
                    "compares", "comparison", "different", "differ", "study",
                    "across", "between", "which", "what", "when", "where",
                    "summarise", "summarize", "summarises", "combined",
                    "evaluate", "evaluates", "evaluated", "stronger", "scores"}
        q_content = {t for t in re.findall(r"[A-Za-z]{4,}", question.lower())
                     if t not in _GENERIC}
        chunk_tokens = set(re.findall(r"[A-Za-z]{4,}",
                                       " ".join(e.text for e in merged).lower()))
        coverage = (len(q_content & chunk_tokens) / max(1, len(q_content))
                    if q_content else 1.0)
        if top_score < 0.04 or coverage < 0.30:
            return PipelineOutput(
                pipeline_name=self.name, question=question,
                answer=("The provided context does not contain sufficient "
                        "information to answer this question."),
                evidence=merged,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                metadata={"abstained": True,
                          "components": {"qd": self.qd, "mad": self.mad,
                                         "sr": self.sr}},
            )

        ctx_texts = [e.text for e in merged]
        user = format_user_prompt_with_context(question, ctx_texts)

        # Stage 2: MAD
        if self.mad:
            analyst = self.llm.generate(system=SYSTEM_ANALYST, user=user,
                                        max_tokens=320, temperature=0.2)
            skeptic = self.llm.generate(system=SYSTEM_SKEPTIC, user=user,
                                        max_tokens=240, temperature=0.4)
            draft = _judge_reconcile(analyst.text, skeptic.text, ctx_texts)
        else:
            single = self.llm.generate(system=SYSTEM_ANALYST, user=user,
                                       max_tokens=320, temperature=0.2)
            draft = single.text

        # Stage 3: SR
        if self.sr:
            final, _ = self_reflect(draft, ctx_texts,
                                    threshold=self.reflection_threshold)
        else:
            final = draft

        return PipelineOutput(
            pipeline_name=self.name, question=question, answer=final,
            evidence=merged,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={"n_retrieved": len(merged),
                      "components": {"qd": self.qd, "mad": self.mad, "sr": self.sr}},
        )


def main() -> None:
    llm_s, ps, _ = get_settings()
    llm = make_llm(llm_s)
    corpus = load_corpus()
    eval_examples = load_eval_set()
    chunks = chunk_corpus(corpus, chunk_size=ps.chunk_size_tokens,
                          overlap=ps.chunk_overlap_tokens)

    variants = [
        {"label": "QD only",       "qd": True,  "mad": False, "sr": False},
        {"label": "MAD only",      "qd": False, "mad": True,  "sr": False},
        {"label": "SR only",       "qd": False, "mad": False, "sr": True},
        {"label": "QD + MAD",      "qd": True,  "mad": True,  "sr": False},
        {"label": "QD + MAD + SR", "qd": True,  "mad": True,  "sr": True},
    ]

    rows = []
    for v in variants:
        pipe = AblatedCognitiveRAG(llm, qd=v["qd"], mad=v["mad"], sr=v["sr"],
                                   top_k_final=ps.top_k_retrieve,
                                   candidate_pool=ps.top_k_rerank,
                                   rrf_k=ps.rrf_k,
                                   adaptive_threshold=ps.similarity_threshold,
                                   decompose_max_subqs=ps.decompose_max_subqs,
                                   reflection_threshold=ps.reflection_threshold)
        pipe.fit(chunks)

        gen_rec, grd_rec = [], []
        for ex in eval_examples:
            out = pipe.answer(ex.question)
            gen_rec.append({"prediction": out.answer,
                            "reference": ex.reference_answer,
                            "question_type": ex.question_type})
            grd_rec.append({"prediction": out.answer,
                            "evidence_texts": [e.text for e in out.evidence],
                            "question_type": ex.question_type})
        gs = compute_generation_metrics(gen_rec)
        ds = compute_grounding_metrics(grd_rec)
        row = {"variant": v["label"],
               "qd": int(v["qd"]), "mad": int(v["mad"]), "sr": int(v["sr"]),
               "rouge_l_f1": round(gs.rouge_l_f1, 4),
               "lex_sem_f1": round(gs.lex_sem_f1, 4),
               "faithfulness": round(ds.faithfulness, 4),
               "hallucination_rate": round(ds.hallucination_rate, 4),
               "citation_accuracy": round(ds.citation_accuracy, 4),
               "abstention_precision": round(ds.abstention_precision, 4)}
        rows.append(row)
        print(f"[ablation] {v['label']:>18s}: "
              f"Faith={row['faithfulness']:.3f}  "
              f"Halluc={row['hallucination_rate']:.3f}  "
              f"LexSem={row['lex_sem_f1']:.3f}")

    out_csv = TABLES_DIR / "ablation.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[ablation] wrote {out_csv}")


if __name__ == "__main__":
    main()

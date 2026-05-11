"""Build the evaluation question-answer set with gold document IDs.

Each evaluation example contains:

* ``qid``: unique identifier
* ``question``: a natural-language question
* ``reference_answer``: a manually-templated gold answer
* ``gold_doc_ids``: list of corpus document IDs that contain the answer
* ``question_type``: one of ``factual``, ``multi_hop``,
  ``comparative``, or ``unanswerable``

The construction is deterministic given a fixed seed, so the eval set
is reproducible. The mix follows the Phase 3 plan: ~40% factual,
~35% multi-hop, ~15% comparative, ~10% unanswerable.

Unanswerable items ask about an entity that is not present in any
abstract; they are used to measure abstention behaviour and false
grounding.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List

from ..config import EVAL_DIR
from .corpus_builder import Document, DOMAINS, DOMAIN_PROFILES


@dataclass
class EvalExample:
    qid: str
    question: str
    reference_answer: str
    gold_doc_ids: list[str]
    question_type: str  # factual | multi_hop | comparative | unanswerable
    target_domain: str

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- Question templates ----------
_FACTUAL_TEMPLATES = [
    "What does the {method} approach achieve on {dataset}?",
    "Which dataset is used to evaluate the {method} method?",
    "What is the reported result of {method} for {task}?",
    "How does {method} perform when measured by {metric}?",
]

_MULTIHOP_TEMPLATES = [
    "How do the {method_a} and {method_b} approaches differ in their use of {dataset}?",
    "Across the two papers on {task}, which method reports stronger {metric} scores?",
    "Summarise the combined findings of {method_a} and {method_b} for {task}.",
]

_COMPARATIVE_TEMPLATES = [
    "Compare {method_a} and {method_b} on {task} using {metric}.",
    "Which is better suited for {task}: {method_a} or {method_b}, and why?",
]

_UNANSWERABLE_TEMPLATES = [
    "Which paper proposes the {fake_method} framework for {fake_task}?",
    "What does the {fake_method} model achieve on the {fake_dataset} benchmark?",
    "How does {fake_method} compare to FlamingoNet for {fake_task}?",
]

_FAKE_NAMES = [
    "QuantumLatent", "HyperGromit", "NebulaProbe", "AetherFusion",
    "OmniDriftQA", "Stratocaster-V", "ChronoQuill", "MetaWeaver-XL",
]


def _index_by_domain(corpus: list[Document]) -> dict[str, list[Document]]:
    out: dict[str, list[Document]] = {d: [] for d in DOMAINS}
    for doc in corpus:
        out[doc.domain].append(doc)
    return out


def _make_factual(rng: random.Random, qid: str, doc: Document) -> EvalExample:
    # Use the gold document's actual method/task/dataset/metric/finding so
    # the question's lexical content is genuinely discriminative for retrieval.
    method = doc.method
    dataset = doc.dataset_a
    task = doc.task
    metric = doc.metric
    finding = doc.finding
    template = rng.choice(_FACTUAL_TEMPLATES)
    question = template.format(method=method, dataset=dataset,
                               task=task, metric=metric)
    reference_answer = (
        f"According to the {doc.title!r} paper, the {method} approach "
        f"shows that {finding} on {dataset}, evaluated with {metric}."
    )
    return EvalExample(qid=qid, question=question,
                       reference_answer=reference_answer,
                       gold_doc_ids=[doc.doc_id],
                       question_type="factual",
                       target_domain=doc.domain)


def _make_multihop(rng: random.Random, qid: str,
                   docs_in_domain: list[Document]) -> EvalExample:
    a, b = rng.sample(docs_in_domain, 2)
    # Anchor on actual method/dataset combinations of BOTH gold docs.
    method_a = a.method
    method_b = b.method if b.method != a.method else \
        rng.choice([m for m in DOMAIN_PROFILES[a.domain]["methods"]
                    if m != a.method])
    dataset = a.dataset_a
    task = a.task
    metric = a.metric
    template = rng.choice(_MULTIHOP_TEMPLATES)
    question = template.format(method_a=method_a, method_b=method_b,
                               dataset=dataset, task=task, metric=metric)
    reference_answer = (
        f"The first paper reports that {a.finding}, while the second paper "
        f"reports that {b.finding}. Both findings concern {task} and use "
        f"{metric} for evaluation."
    )
    return EvalExample(qid=qid, question=question,
                       reference_answer=reference_answer,
                       gold_doc_ids=[a.doc_id, b.doc_id],
                       question_type="multi_hop",
                       target_domain=a.domain)


def _make_comparative(rng: random.Random, qid: str,
                      docs_in_domain: list[Document]) -> EvalExample:
    a, b = rng.sample(docs_in_domain, 2)
    method_a = a.method
    method_b = b.method if b.method != a.method else \
        rng.choice([m for m in DOMAIN_PROFILES[a.domain]["methods"]
                    if m != a.method])
    task = a.task
    metric = a.metric
    template = rng.choice(_COMPARATIVE_TEMPLATES)
    question = template.format(method_a=method_a, method_b=method_b,
                               task=task, metric=metric)
    reference_answer = (
        f"For {task}, the {method_a} approach shows that {a.finding}, "
        f"whereas the {method_b} approach shows that {b.finding}. "
        f"The choice depends on the priority placed on {metric}."
    )
    return EvalExample(qid=qid, question=question,
                       reference_answer=reference_answer,
                       gold_doc_ids=[a.doc_id, b.doc_id],
                       question_type="comparative",
                       target_domain=a.domain)


def _make_unanswerable(rng: random.Random, qid: str) -> EvalExample:
    fake_method = rng.choice(_FAKE_NAMES)
    fake_task = rng.choice([
        "tactile language alignment", "exo-planet captioning",
        "subterranean object grounding", "quantum prompt distillation",
    ])
    fake_dataset = rng.choice([
        "ZooDepth-9k", "Mythos-LM", "ArcaneBench", "GlimmerQA-3",
    ])
    template = rng.choice(_UNANSWERABLE_TEMPLATES)
    question = template.format(fake_method=fake_method,
                               fake_task=fake_task,
                               fake_dataset=fake_dataset)
    reference_answer = (
        "The provided context does not contain information about this "
        "entity. A grounded system should abstain from answering."
    )
    return EvalExample(qid=qid, question=question,
                       reference_answer=reference_answer,
                       gold_doc_ids=[],
                       question_type="unanswerable",
                       target_domain="(none)")


# ---------- Public API ----------
def build_eval_set(corpus: list[Document], n_total: int = 100,
                   seed: int = 7) -> list[EvalExample]:
    rng = random.Random(seed)
    domain_index = _index_by_domain(corpus)

    n_factual = round(n_total * 0.40)
    n_multihop = round(n_total * 0.35)
    n_comparative = round(n_total * 0.15)
    n_unans = n_total - n_factual - n_multihop - n_comparative

    examples: list[EvalExample] = []
    qid_counter = 0

    # Factual
    for _ in range(n_factual):
        doc = rng.choice(corpus)
        examples.append(_make_factual(rng, f"q_{qid_counter:03d}", doc))
        qid_counter += 1

    # Multi-hop within the same domain
    multihop_candidates = [d for d in DOMAINS
                           if len(domain_index[d]) >= 2]
    for _ in range(n_multihop):
        domain = rng.choice(multihop_candidates)
        examples.append(_make_multihop(rng, f"q_{qid_counter:03d}",
                                       domain_index[domain]))
        qid_counter += 1

    # Comparative
    for _ in range(n_comparative):
        domain = rng.choice(multihop_candidates)
        examples.append(_make_comparative(rng, f"q_{qid_counter:03d}",
                                          domain_index[domain]))
        qid_counter += 1

    # Unanswerable
    for _ in range(n_unans):
        examples.append(_make_unanswerable(rng, f"q_{qid_counter:03d}"))
        qid_counter += 1

    rng.shuffle(examples)
    return examples


def save_eval_set(examples: Iterable[EvalExample],
                  out_path: Path | None = None) -> Path:
    if out_path is None:
        out_path = EVAL_DIR / "eval_set.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict()) + "\n")
    return out_path


def load_eval_set(path: Path | None = None) -> List[EvalExample]:
    if path is None:
        path = EVAL_DIR / "eval_set.jsonl"
    out: list[EvalExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            out.append(EvalExample(**data))
    return out

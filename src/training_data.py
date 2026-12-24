"""Construction of supervised (text pair, label) examples from SciFact claims.

Verifier premises are built to resemble what the verifier sees at inference
time: gold rationales (sometimes with a distractor sentence, mimicking an
imperfect rationale selector) for SUPPORT/CONTRADICT, and the claim's most
similar sentences from non-evidence abstracts for NEI.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from models.baseline import TfidfSentenceScorer
from src.preprocessing import LABELS, Claim, Document


@dataclass(frozen=True)
class PairExample:
    """A labelled text pair. ``label`` is a class index (task-specific meaning)."""

    text_a: str
    text_b: str
    label: int


def rationale_examples(
    claims: Iterable[Claim], corpus: Mapping[int, Document]
) -> list[PairExample]:
    """(claim, sentence) pairs from cited and evidence abstracts; label 1 = gold rationale."""
    examples = []
    for claim in claims:
        for doc_id in sorted(set(claim.cited_doc_ids) | claim.gold_doc_ids):
            gold = claim.rationale_sentences(doc_id)
            for idx, sentence in enumerate(corpus[doc_id].sentences):
                if sentence:
                    examples.append(PairExample(claim.claim, sentence, int(idx in gold)))
    return examples


def _top_sentences(
    scorer: TfidfSentenceScorer, claim: str, doc: Document, k: int, exclude: set[int]
) -> list[int]:
    """Indices (document order) of the ``k`` sentences most similar to ``claim``."""
    candidates = [i for i, s in enumerate(doc.sentences) if s and i not in exclude]
    if not candidates:
        return []
    scores = scorer.score(claim, [doc.sentences[i] for i in candidates])
    best = np.argsort(-scores, kind="stable")[:k]
    return sorted(candidates[i] for i in best)


def _join(doc: Document, indices: Sequence[int]) -> str:
    return " ".join(doc.sentences[i] for i in indices)


def verifier_examples(
    claims: Iterable[Claim],
    corpus: Mapping[int, Document],
    scorer: TfidfSentenceScorer,
    retrieved: Mapping[int, Sequence[int]],
    negatives_per_claim: int,
    seed: int,
) -> list[PairExample]:
    """(evidence, claim) pairs labelled with indices into ``LABELS``.

    Args:
        retrieved: claim id -> doc ids ranked by a retriever, used for hard NEI negatives.
        negatives_per_claim: NEI examples sampled per claim from the hard-negative pool.
    """
    rng = random.Random(seed)
    nei = LABELS.index("NEI")
    examples: list[PairExample] = []
    for claim in claims:
        for doc_id in sorted(claim.gold_doc_ids):
            doc, label = corpus[doc_id], LABELS.index(claim.doc_label(doc_id))
            gold = sorted(claim.rationale_sentences(doc_id))
            examples.append(PairExample(_join(doc, gold), claim.claim, label))
            for rationale in claim.rationale_sets(doc_id):
                if len(rationale) < len(gold):  # a partial (single) rationale is still evidence
                    examples.append(PairExample(_join(doc, sorted(rationale)), claim.claim, label))
            noise = _top_sentences(scorer, claim.claim, doc, 1, set(gold))
            if noise:
                examples.append(PairExample(_join(doc, sorted(gold + noise)), claim.claim, label))

        pool: list[str] = []
        k = rng.randint(1, 3)
        for doc_id in sorted(set(claim.cited_doc_ids) - claim.gold_doc_ids):
            pool.append(
                _join(corpus[doc_id], _top_sentences(scorer, claim.claim, corpus[doc_id], k, set()))
            )
        for doc_id in sorted(claim.gold_doc_ids):
            rest = _top_sentences(
                scorer, claim.claim, corpus[doc_id], k, claim.rationale_sentences(doc_id)
            )
            if rest:
                pool.append(_join(corpus[doc_id], rest))
        distractors = [
            d
            for d in retrieved.get(claim.id, ())
            if d not in claim.gold_doc_ids and d not in claim.cited_doc_ids
        ][:1]
        for doc_id in distractors:
            pool.append(
                _join(corpus[doc_id], _top_sentences(scorer, claim.claim, corpus[doc_id], k, set()))
            )
        pool = [p for p in pool if p]
        for premise in rng.sample(pool, min(negatives_per_claim, len(pool))):
            examples.append(PairExample(premise, claim.claim, nei))
    return examples

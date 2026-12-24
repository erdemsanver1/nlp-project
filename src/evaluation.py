"""Evaluation metrics for retrieval, SciFact abstract/sentence-level verification and claim labels.

The SciFact metrics follow the official definitions (Wadden et al., 2020):

* Abstract-level, label-only: a predicted (claim, abstract, label) is correct if the
  abstract is gold evidence and the label matches.
* Abstract-level, rationalized: additionally, the first three predicted sentences
  must contain at least one complete gold rationale.
* Sentence-level, selection: a predicted sentence is correct if it belongs to a gold
  rationale whose sentences are *all* predicted.
* Sentence-level, selection+label: additionally, the abstract label must match.

All micro-averaged metrics are ratios of per-claim counts, so they are computed
from a per-claim table (:func:`per_claim_table`). Resampling rows of that table
gives an exact paired bootstrap (see ``src/significance.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from src.preprocessing import LABELS, Claim

ScifactPrediction = Mapping[int, Mapping[str, object]]  # doc_id -> {"label", "sentences"}
HEADLINE = (
    "abstract_label_f1",
    "abstract_rationalized_f1",
    "sentence_selection_f1",
    "sentence_label_f1",
    "claim_accuracy",
    "claim_macro_f1",
    "fever_score",
)


def _rationale_found(predicted: set[int], gold_sets: Sequence[frozenset[int]]) -> bool:
    return any(g <= predicted for g in gold_sets)


def scifact_counts(pred: ScifactPrediction, claim: Claim) -> dict[str, int]:
    """Per-claim counts behind the four official SciFact metrics."""
    counts = dict.fromkeys(
        ("abs_pred", "abs_label", "abs_rationale", "sent_pred", "sent_select", "sent_label"), 0
    )
    counts["abs_gold"] = len(claim.evidence)
    counts["sent_gold"] = sum(len(r.sentences) for rs in claim.evidence.values() for r in rs)
    for doc_id, out in pred.items():
        label, sentences = out["label"], list(out["sentences"])
        if label == "NEI":
            continue
        counts["abs_pred"] += 1
        counts["sent_pred"] += len(sentences)
        gold_sets = claim.rationale_sets(doc_id)
        if not gold_sets:
            continue
        label_ok = label == claim.doc_label(doc_id)
        if label_ok:
            counts["abs_label"] += 1
            counts["abs_rationale"] += _rationale_found(set(sentences[:3]), gold_sets)
        chosen = set(sentences)
        for sentence in chosen:
            containing = [g for g in gold_sets if sentence in g]
            if containing and _rationale_found(chosen, containing):
                counts["sent_select"] += 1
                counts["sent_label"] += label_ok
    return counts


def fever_correct(label: str, pred: ScifactPrediction, claim: Claim) -> bool:
    """FEVER-style strict score: right claim label and (if not NEI) one complete gold rationale."""
    if label != claim.label:
        return False
    if claim.label == "NEI":
        return True
    return any(
        _rationale_found(set(out["sentences"]), claim.rationale_sets(doc_id))
        for doc_id, out in pred.items()
        if doc_id in claim.evidence
    )


def per_claim_table(
    labels: Sequence[str], preds: Sequence[ScifactPrediction], claims: Sequence[Claim]
) -> dict[str, np.ndarray]:
    """Column table (one row per claim) from which every headline metric is derived."""
    if not len(labels) == len(preds) == len(claims):
        raise ValueError("labels, predictions and claims must have the same length")
    rows = [scifact_counts(p, c) for p, c in zip(preds, claims, strict=True)]
    table = (
        {key: np.array([r[key] for r in rows], dtype=np.float64) for key in rows[0]} if rows else {}
    )
    table["claim_gold"] = np.array([LABELS.index(c.label) for c in claims])
    table["claim_pred"] = np.array([LABELS.index(label) for label in labels])
    table["fever"] = np.array(
        [fever_correct(lab, p, c) for lab, p, c in zip(labels, preds, claims, strict=True)],
        dtype=np.float64,
    )
    return table


def _prf(correct: np.ndarray, n_pred: np.ndarray, n_gold: np.ndarray) -> tuple[np.ndarray, ...]:
    precision = np.divide(
        correct, n_pred, out=np.zeros_like(correct, dtype=float), where=n_pred > 0
    )
    recall = np.divide(correct, n_gold, out=np.zeros_like(correct, dtype=float), where=n_gold > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return precision, recall, f1


def metrics_from_table(
    table: dict[str, np.ndarray], idx: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Headline metrics from a per-claim table.

    Args:
        idx: optional row indices; 1-D for one sample, 2-D ``(B, n)`` for ``B``
            bootstrap resamples (each metric is then an array of length ``B``).
    """
    idx = np.arange(len(table["claim_gold"])) if idx is None else np.asarray(idx)

    def total(col: str) -> np.ndarray:
        return table[col][idx].sum(axis=-1)

    out: dict[str, np.ndarray] = {}
    for prefix, correct, n_pred, n_gold in (
        ("abstract_label", "abs_label", "abs_pred", "abs_gold"),
        ("abstract_rationalized", "abs_rationale", "abs_pred", "abs_gold"),
        ("sentence_selection", "sent_select", "sent_pred", "sent_gold"),
        ("sentence_label", "sent_label", "sent_pred", "sent_gold"),
    ):
        p, r, f = _prf(total(correct), total(n_pred), total(n_gold))
        out[f"{prefix}_precision"], out[f"{prefix}_recall"], out[f"{prefix}_f1"] = p, r, f
    gold, pred = table["claim_gold"][idx], table["claim_pred"][idx]
    out["claim_accuracy"] = (gold == pred).mean(axis=-1)
    f1s = []
    for c in range(len(LABELS)):
        tp = ((gold == c) & (pred == c)).sum(axis=-1)
        _, _, f = _prf(tp.astype(float), (pred == c).sum(axis=-1), (gold == c).sum(axis=-1))
        out[f"claim_f1_{LABELS[c]}"] = f
        f1s.append(f)
    out["claim_macro_f1"] = np.mean(f1s, axis=0)
    out["fever_score"] = table["fever"][idx].mean(axis=-1)
    return out


def summarize(table: dict[str, np.ndarray]) -> dict[str, float]:
    """Point estimates of every metric, rounded for reporting."""
    return {k: round(float(v), 4) for k, v in metrics_from_table(table).items()}


def confusion_matrix(table: dict[str, np.ndarray]) -> list[list[int]]:
    """Claim-level confusion matrix, rows = gold, columns = predicted, in ``LABELS`` order."""
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(matrix, (table["claim_gold"], table["claim_pred"]), 1)
    return matrix.tolist()


def retrieval_table(
    rankings: Sequence[Sequence[int]],
    claims: Sequence[Claim],
    ks: Sequence[int] = (1, 3, 5, 10, 20),
) -> dict[str, np.ndarray]:
    """Per-claim retrieval scores (claims with gold evidence only).

    Columns: ``recall@k``, ``precision@k``, ``hit@k`` (any gold abstract in top-k),
    ``mrr`` and ``ndcg@10`` (binary relevance).
    """
    cols: dict[str, list[float]] = {}
    for ranking, claim in zip(rankings, claims, strict=True):
        gold = claim.gold_doc_ids
        if not gold:
            continue
        for k in ks:
            hits = len(set(ranking[:k]) & gold)
            cols.setdefault(f"recall@{k}", []).append(hits / len(gold))
            cols.setdefault(f"precision@{k}", []).append(hits / k)
            cols.setdefault(f"hit@{k}", []).append(float(hits > 0))
        first = next((r for r, d in enumerate(ranking, start=1) if d in gold), None)
        cols.setdefault("mrr", []).append(0.0 if first is None else 1.0 / first)
        dcg = sum(1.0 / np.log2(r + 1) for r, d in enumerate(ranking[:10], start=1) if d in gold)
        ideal = sum(1.0 / np.log2(r + 1) for r in range(1, min(len(gold), 10) + 1))
        cols.setdefault("ndcg@10", []).append(dcg / ideal)
    return {k: np.array(v) for k, v in cols.items()}


def retrieval_metrics(
    rankings: Sequence[Sequence[int]], claims: Sequence[Claim]
) -> dict[str, float]:
    """Mean of each per-claim retrieval score."""
    return {k: round(float(v.mean()), 4) for k, v in retrieval_table(rankings, claims).items()}

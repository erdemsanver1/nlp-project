"""Hyper-parameter and threshold selection on the validation split (the test split is never used).

Stages are tuned one after another, each with the metric of the stage itself:
retrieval with nDCG@10, the rationale selector with sentence-level F1 on the
cited abstracts, and the verdict threshold / depth with abstract-level
label-only F1, then the claim aggregation with claim-level macro F1.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

import numpy as np

from models.advanced import CrossEncoderReranker, RationaleSelector
from models.utils import top_k_indices
from src.components import ComponentFactory, Retriever
from src.config import AggregationConfig, RerankerConfig, RetrievalConfig
from src.evaluation import per_claim_table, retrieval_metrics, summarize
from src.inference import ClaimPrediction, relabel
from src.preprocessing import Claim, Document

THRESHOLD_GRID = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DECISION_GRID = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DOCS_GRID = (1, 2, 3, 5)


def rankings(
    retriever: Retriever,
    claims: Sequence[Claim],
    documents: Sequence[Document],
    depth: int,
    reranker: CrossEncoderReranker | None = None,
) -> list[list[int]]:
    """Doc-id rankings (top ``depth``) for each claim, optionally reranked."""
    queries = [c.claim for c in claims]
    first = retriever.score_batch(queries)["first_stage"]
    cands = [[(int(i), float(row[i])) for i in top_k_indices(row, depth)] for row in first]
    if reranker is None:
        return [[documents[i].doc_id for i, _ in c] for c in cands]
    texts = [d.text for d in documents]
    return [
        [documents[i].doc_id for i, _, _ in r] for r in reranker.rerank_many(queries, cands, texts)
    ]


def _best(rows: list[dict], key: str) -> dict:
    """Highest ``key``; ties keep the earliest (simplest) grid point."""
    return max(rows, key=lambda r: r[key])


def tune_bm25(
    factory: ComponentFactory,
    claims: Sequence[Claim],
    cfg: RetrievalConfig,
    k1_grid: Sequence[float] = (0.6, 0.9, 1.2, 1.5, 2.0),
    b_grid: Sequence[float] = (0.3, 0.5, 0.75, 0.9),
) -> dict:
    """Grid search over BM25 ``k1`` x ``b``."""
    rows = []
    for k1, b in itertools.product(k1_grid, b_grid):
        bm25 = factory.bm25(cfg.bm25.model_copy(update={"k1": k1, "b": b}))
        metrics = retrieval_metrics(
            rankings(bm25, claims, factory.documents, cfg.candidates), claims
        )
        rows.append({"k1": k1, "b": b, **metrics})
    return {"grid": rows, "best": _best(rows, "ndcg@10")}


def tune_hybrid(
    factory: ComponentFactory,
    claims: Sequence[Claim],
    cfg: RetrievalConfig,
    alpha_grid: Sequence[float] = tuple(round(0.1 * i, 1) for i in range(11)),
    rrf_grid: Sequence[int] = (10, 30, 60),
) -> dict:
    """Grid search over linear-fusion ``alpha`` and reciprocal-rank-fusion ``k``."""
    rows = []
    settings = [("linear", a, cfg.hybrid.rrf_k) for a in alpha_grid] + [
        ("rrf", cfg.hybrid.alpha, k) for k in rrf_grid
    ]
    for fusion, alpha, rrf_k in settings:
        hybrid = cfg.model_copy(
            update={
                "method": "hybrid",
                "hybrid": cfg.hybrid.model_copy(
                    update={"fusion": fusion, "alpha": alpha, "rrf_k": rrf_k}
                ),
            }
        )
        metrics = retrieval_metrics(
            rankings(factory.retriever(hybrid), claims, factory.documents, cfg.candidates), claims
        )
        rows.append({"fusion": fusion, "alpha": alpha, "rrf_k": rrf_k, **metrics})
    return {"grid": rows, "best": _best(rows, "ndcg@10")}


def tune_reranker(
    factory: ComponentFactory,
    claims: Sequence[Claim],
    retrieval: RetrievalConfig,
    cfg: RerankerConfig,
    depth_grid: Sequence[int] = (10, 20, 50),
    weight_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict:
    """Grid search over reranking depth x interpolation weight (pair scores are cached)."""
    retriever, rows = factory.retriever(retrieval), []
    for depth, weight in itertools.product(depth_grid, weight_grid):
        reranker = factory.reranker(
            cfg.model_copy(update={"enabled": True, "depth": depth, "weight": weight})
        )
        metrics = retrieval_metrics(
            rankings(retriever, claims, factory.documents, retrieval.candidates, reranker), claims
        )
        rows.append({"depth": depth, "weight": weight, **metrics})
    return {"grid": rows, "best": _best(rows, "ndcg@10")}


def tune_rationale_threshold(
    selector: RationaleSelector,
    claims: Sequence[Claim],
    corpus: Mapping[int, Document],
    grid: Sequence[float] = THRESHOLD_GRID,
) -> dict:
    """Sentence-level precision/recall/F1 of the selector on every cited/evidence abstract."""
    items, gold = [], []
    for claim in claims:
        for doc_id in sorted(set(claim.cited_doc_ids) | claim.gold_doc_ids):
            items.append((claim.claim, corpus[doc_id].sentences))
            gold.append(claim.rationale_sentences(doc_id))
    scores = selector.score_many(items)
    rows, original = [], selector.threshold
    for threshold in grid:
        selector.threshold = threshold
        chosen = [set(selector.select(s)) for s in scores]
        tp = sum(len(c & g) for c, g in zip(chosen, gold, strict=True))
        n_pred, n_gold = sum(map(len, chosen)), sum(map(len, gold))
        p = tp / n_pred if n_pred else 0.0
        r = tp / n_gold if n_gold else 0.0
        rows.append(
            {
                "threshold": threshold,
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r) if p + r else 0.0, 4),
            }
        )
    selector.threshold = original
    return {"grid": rows, "best": _best(rows, "f1")}


def evaluate_predictions(
    preds: Sequence[ClaimPrediction], claims: Sequence[Claim]
) -> dict[str, float]:
    """Headline metrics of a list of predictions."""
    table = per_claim_table([p.label for p in preds], [p.scifact_output() for p in preds], claims)
    return summarize(table)


def tune_decision(
    preds: Sequence[ClaimPrediction],
    claims: Sequence[Claim],
    base: AggregationConfig,
    docs_grid: Sequence[int] = DOCS_GRID,
    threshold_grid: Sequence[float] = DECISION_GRID,
    methods: Sequence[str] = ("top1", "max", "weighted"),
    temperatures: Sequence[float] = (0.1, 1.0),
) -> dict:
    """Select depth and verdict threshold, then the claim aggregation, from stored probabilities.

    ``preds`` must have been computed with ``docs_per_claim >= max(docs_grid)``.
    """
    depth_rows = []
    for k, t in itertools.product(docs_grid, threshold_grid):
        agg = base.model_copy(update={"docs_per_claim": k, "doc_threshold": t})
        m = evaluate_predictions([relabel(p, agg) for p in preds], claims)
        depth_rows.append({"docs_per_claim": k, "doc_threshold": t, **m})
    best = _best(depth_rows, "abstract_label_f1")
    agg_rows = []
    for method, temp in itertools.product(methods, temperatures):
        if method != "weighted" and temp != temperatures[0]:
            continue  # temperature only matters for the weighted vote
        agg = base.model_copy(
            update={
                "docs_per_claim": best["docs_per_claim"],
                "doc_threshold": best["doc_threshold"],
                "method": method,
                "temperature": temp,
            }
        )
        m = evaluate_predictions([relabel(p, agg) for p in preds], claims)
        agg_rows.append({"method": method, "temperature": temp, **m})
    best_agg = _best(agg_rows, "claim_macro_f1")
    chosen = base.model_copy(
        update={
            "docs_per_claim": best["docs_per_claim"],
            "doc_threshold": best["doc_threshold"],
            "method": best_agg["method"],
            "temperature": best_agg["temperature"],
        }
    )
    return {"depth_grid": depth_rows, "aggregation_grid": agg_rows, "best": chosen.model_dump()}


def oracle_rationale_accuracy(
    verifier: object, claims: Sequence[Claim], corpus: Mapping[int, Document]
) -> dict:
    """Verifier accuracy on gold (claim, abstract) pairs given the gold rationale sentences."""
    texts, gold = [], []
    for claim in claims:
        for doc_id in sorted(claim.gold_doc_ids):
            sentences = sorted(claim.rationale_sentences(doc_id))
            texts.append((claim.claim, " ".join(corpus[doc_id].sentences[i] for i in sentences)))
            gold.append(0 if claim.doc_label(doc_id) == "SUPPORT" else 1)
    probs = verifier.predict_proba([c for c, _ in texts], [e for _, e in texts])
    gold_arr = np.array(gold)
    return {
        "n_pairs": len(gold),
        "accuracy_3way": round(float((probs.argmax(axis=1) == gold_arr).mean()), 4),
        "accuracy_support_vs_contradict": round(
            float((probs[:, :2].argmax(axis=1) == gold_arr).mean()), 4
        ),
    }

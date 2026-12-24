"""Tests for validation-split tuning, oracle retrieval and result serialisation (offline)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from conftest import offline_config

from src.components import ComponentFactory
from src.experiments import OracleRetriever, _clean, save_predictions
from src.inference import FactVerificationPipeline, build_pipeline
from src.preprocessing import Claim, Document
from src.tuning import tune_bm25, tune_decision, tune_rationale_threshold


def test_tune_decision_selects_from_grids(
    offline_factory: ComponentFactory, toy_claims: list[Claim]
) -> None:
    cfg = offline_config(**{"aggregation.docs_per_claim": 3, "reranker.depth": 4})
    preds = build_pipeline(cfg, offline_factory.documents, offline_factory).predict_many(
        [c.claim for c in toy_claims]
    )
    result = tune_decision(
        preds, toy_claims, cfg.aggregation, docs_grid=(1, 3), threshold_grid=(0.3, 0.6)
    )
    assert len(result["depth_grid"]) == 4
    assert {r["method"] for r in result["aggregation_grid"]} == {"top1", "max", "weighted"}
    assert result["best"]["docs_per_claim"] in (1, 3) and result["best"]["doc_threshold"] in (
        0.3,
        0.6,
    )
    best = max(result["depth_grid"], key=lambda r: r["abstract_label_f1"])
    assert best["abstract_label_f1"] == max(r["abstract_label_f1"] for r in result["depth_grid"])


def test_tune_rationale_threshold_reports_monotone_selection(
    offline_factory: ComponentFactory, toy_claims: list[Claim], toy_corpus: dict[int, Document]
) -> None:
    selector = offline_factory.selector(
        offline_config().rationale.model_copy(update={"method": "tfidf"})
    )
    result = tune_rationale_threshold(selector, toy_claims, toy_corpus, grid=(0.0, 0.2, 0.99))
    recalls = [r["recall"] for r in result["grid"]]
    assert recalls == sorted(recalls, reverse=True)  # higher threshold never selects more
    assert result["best"]["f1"] == max(r["f1"] for r in result["grid"])
    assert selector.threshold == offline_config().rationale.threshold  # restored


def test_tune_bm25_grid(offline_factory: ComponentFactory, toy_claims: list[Claim]) -> None:
    result = tune_bm25(
        offline_factory, toy_claims, offline_config().retrieval, k1_grid=(0.9, 1.5), b_grid=(0.5,)
    )
    assert [(r["k1"], r["b"]) for r in result["grid"]] == [(0.9, 0.5), (1.5, 0.5)]
    assert 0.0 <= result["best"]["ndcg@10"] <= 1.0


def test_oracle_retriever_limits_candidates(
    offline_factory: ComponentFactory, toy_claims: list[Claim]
) -> None:
    claim = toy_claims[0].claim
    retriever = OracleRetriever({claim: [2, 0]}, n_docs=4)
    scores = retriever.score_batch([claim])["first_stage"][0]
    assert np.isinf(scores[[1, 3]]).all() and scores[2] > scores[0]
    cfg = offline_config()
    pipeline = FactVerificationPipeline(
        offline_factory.documents,
        retriever,
        None,
        offline_factory.selector(cfg.rationale),
        offline_factory.verifier(cfg.verifier),
        cfg.aggregation,
        candidates=4,
    )
    pred = pipeline.predict(claim)
    assert pred.ranking == [3, 1] and [d.doc_id for d in pred.documents] == [3, 1]


def test_clean_and_save_predictions_produce_strict_json(
    offline_factory: ComponentFactory, toy_claims: list[Claim], tmp_path: Path
) -> None:
    assert _clean({"a": [float("nan"), 1.0, {"b": float("-inf")}]}) == {
        "a": [None, 1.0, {"b": None}]
    }
    cfg = offline_config(**{"reranker.enabled": False})
    preds = build_pipeline(cfg, offline_factory.documents, offline_factory).predict_many(
        [c.claim for c in toy_claims]
    )
    path = tmp_path / "preds.jsonl"
    save_predictions(path, preds, toy_claims)
    rows = [
        json.loads(line, parse_constant=lambda c: math.nan)
        for line in path.read_text().splitlines()
    ]
    assert [r["id"] for r in rows] == [10, 11, 12] and rows[2]["gold_label"] == "NEI"
    assert all(r["documents"][0]["scores"]["cross_encoder"] is None for r in rows)

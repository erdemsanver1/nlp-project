"""End-to-end pipeline tests using only offline fallbacks, plus input validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from models.baseline import TfidfVerifier
from src.components import TFIDF_VERIFIER_FILE, ComponentFactory
from src.config import ExperimentConfig
from src.inference import (
    ClaimPrediction,
    InvalidClaimError,
    build_pipeline,
    parse_claims_file,
    relabel,
    validate_claim,
)
from src.preprocessing import LABELS, Document

MISSING = "/nonexistent/model"  # forces every pretrained component onto its fallback


def _offline_config(**overrides: object) -> ExperimentConfig:
    base = {
        "device": "cpu",
        "retrieval.method": "hybrid",
        "retrieval.candidates": 4,
        "reranker.enabled": True,
        "reranker.depth": 4,
        "aggregation.docs_per_claim": 2,
        "aggregation.doc_threshold": 0.4,
    }
    cfg = ExperimentConfig().with_overrides(base | overrides)
    data = cfg.model_dump()
    data["retrieval"]["dense"]["model_name"] = MISSING
    data["retrieval"]["dense"]["fallback_dim"] = 3
    data["reranker"]["model_name"] = MISSING
    data["rationale"]["model_name"] = MISSING
    data["verifier"]["model_name"] = MISSING
    return ExperimentConfig.model_validate(data)


@pytest.fixture()
def offline_factory(toy_docs: list[Document], tmp_path: Path) -> ComponentFactory:
    claims = [
        "aspirin lowers heart attack risk",
        "vitamin d prevents fractures",
        "exercise causes insomnia",
    ] * 3
    evidence = [
        "daily aspirin reduced the risk of myocardial infarction",
        "supplementation did not reduce the incidence of fractures",
        "obese mice harbour a distinct gut microbiota",
    ] * 3
    TfidfVerifier(C=10.0, max_features=500).fit(claims, evidence, list(LABELS) * 3).save(
        tmp_path / "models" / TFIDF_VERIFIER_FILE
    )
    return ComponentFactory(toy_docs, "cpu", tmp_path / "models", tmp_path / "index")


def test_pipeline_runs_end_to_end_with_fallbacks(offline_factory: ComponentFactory) -> None:
    pipeline = build_pipeline(_offline_config(), offline_factory.documents, offline_factory)
    pred = pipeline.predict("Aspirin lowers the risk of myocardial infarction.")
    assert pred.label in LABELS and 0.0 <= pred.confidence <= 1.0
    assert pred.ranking[0] == 1 and sorted(pred.ranking) == [1, 2, 3, 4]
    assert len(pred.documents) == 2 and pred.documents[0].rank == 1
    assert {"bm25", "dense", "first_stage", "final"} <= set(pred.documents[0].scores)
    assert set(pred.latency_ms) >= {"retrieval", "rationale", "verification", "total"}
    info = pipeline.describe()
    assert info["dense"]["fallback"] and info["verifier"]["backend"] == "tfidf-logreg"
    assert info["reranker"]["backend"] == "disabled"
    for doc_id, out in pred.scifact_output().items():
        assert out["label"] in {"SUPPORT", "CONTRADICT"} and out["sentences"]
        assert doc_id in pred.ranking


def test_pipeline_batch_matches_single_and_serialises(offline_factory: ComponentFactory) -> None:
    pipeline = build_pipeline(_offline_config(), offline_factory.documents, offline_factory)
    claims = [
        "Aspirin lowers the risk of heart attack.",
        "Vitamin D prevents fractures in elderly people.",
    ]
    batch = pipeline.predict_many(claims)
    single = [pipeline.predict(c) for c in claims]
    assert [p.label for p in batch] == [p.label for p in single]
    assert [p.ranking for p in batch] == [p.ranking for p in single]
    restored = ClaimPrediction.from_dict(batch[0].to_dict())
    assert restored.label == batch[0].label and restored.documents == batch[0].documents


def test_relabel_respects_threshold_and_depth(offline_factory: ComponentFactory) -> None:
    cfg = _offline_config()
    pred = build_pipeline(cfg, offline_factory.documents, offline_factory).predict(
        "Aspirin lowers heart attack risk."
    )
    strict = relabel(pred, cfg.aggregation.model_copy(update={"doc_threshold": 1.0}))
    assert strict.label == "NEI" and all(d.label == "NEI" for d in strict.documents)
    shallow = relabel(pred, cfg.aggregation.model_copy(update={"docs_per_claim": 1}))
    assert len(shallow.documents) == 1


def test_bm25_only_pipeline_without_reranker(offline_factory: ComponentFactory) -> None:
    cfg = _offline_config(
        **{"retrieval.method": "bm25", "reranker.enabled": False, "rationale.method": "tfidf"}
    )
    pipeline = build_pipeline(cfg, offline_factory.documents, offline_factory)
    pred = pipeline.predict("Gut microbiota transfer increased fat mass.")
    assert pred.ranking[0] == 3 and "reranker" not in pipeline.describe()
    assert np.isnan(pred.documents[0].scores["cross_encoder"])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "enter a claim"),
        ("   ", "enter a claim"),
        ("12345 678 90", "words"),
        ("too short", "full statement"),
        ("x" * 1001, "too long"),
        (None, "must be text"),
    ],
)
def test_validate_claim_rejects_bad_input(text: object, message: str) -> None:
    with pytest.raises(InvalidClaimError, match=message):
        validate_claim(text)


def test_validate_claim_normalises() -> None:
    assert validate_claim("  Aspirin   reduces\nheart attacks ") == "Aspirin reduces heart attacks"


def test_parse_claims_file_formats_and_errors() -> None:
    assert parse_claims_file("a.txt", b"claim one is here\n\nclaim two is here\n") == [
        "claim one is here",
        "claim two is here",
    ]
    assert parse_claims_file("a.csv", b"claim,x\nfirst claim text,1\n") == ["first claim text"]
    assert parse_claims_file("a.jsonl", b'{"claim": "a json claim"}\n') == ["a json claim"]
    for name, content, message in [
        ("a.csv", b"text\nhello\n", "'claim' column"),
        ("a.jsonl", b"not json\n", "JSONL"),
        ("a.pdf", b"x", "Unsupported"),
        ("a.txt", b"\xff\xfe\x00", "UTF-8"),
        ("a.txt", b"\n\n", "does not contain"),
        ("a.txt", b"c\n" * 60, "Too many"),
    ]:
        with pytest.raises(InvalidClaimError, match=message):
            parse_claims_file(name, content)

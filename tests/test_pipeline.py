"""End-to-end pipeline tests using only offline fallbacks, plus input validation."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import offline_config as _offline_config

from models.utils import LOAD_ERRORS
from src.components import ComponentFactory
from src.inference import (
    ClaimPrediction,
    InvalidClaimError,
    build_pipeline,
    parse_claims_file,
    relabel,
    validate_claim,
)
from src.preprocessing import LABELS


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


def test_selector_fallback_uses_its_own_threshold(
    offline_factory: ComponentFactory, tiny_binary_scorer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without fine-tuned weights the zero-shot selector must not inherit their threshold."""

    def scorer(source, *_args):
        if str(source).startswith(str(offline_factory.models_dir)):
            raise next(iter(LOAD_ERRORS))("no fine-tuned selector")
        return tiny_binary_scorer

    monkeypatch.setattr(offline_factory, "scorer", scorer)
    cfg = _offline_config(**{"rationale.threshold": 0.2}).rationale.model_copy(
        update={"fallback_thresholds": {"zero_shot": 0.7}}
    )
    selector = offline_factory.selector(cfg)
    assert selector.name == "zero_shot" and selector.threshold == 0.7
    assert offline_factory.info["rationale"].fallback
    direct = offline_factory.selector(cfg.model_copy(update={"method": "zero_shot"}))
    assert direct.threshold == 0.2  # configured method: its own threshold is used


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
        ("a.csv", b"claim\n" + b"x" * 200_000 + b"\n", "could not be parsed"),  # csv.Error
        ("a.jsonl", b"[" * 100_000 + b"]" * 100_000 + b"\n", "nested too deeply"),
    ]:
        with pytest.raises(InvalidClaimError, match=message):
            parse_claims_file(name, content)


def test_no_selected_evidence_shows_no_confidence() -> None:
    from src.display import batch_rows, confidence_text
    from src.inference import DocumentPrediction

    nei = {"SUPPORT": 0.0, "CONTRADICT": 0.0, "NEI": 1.0}
    doc = DocumentPrediction(1, "t", 1, "NEI", nei, [], [0.1], {"final": 1.0})
    pred = ClaimPrediction("A claim with words.", "NEI", 1.0, nei, [doc], [1], [1])
    assert not pred.evidence_selected and confidence_text(pred) == "n/a"
    assert batch_rows([pred.claim], [pred])[0]["confidence"] is None
    probs = {"SUPPORT": 0.9, "CONTRADICT": 0.05, "NEI": 0.05}
    support = DocumentPrediction(1, "t", 1, "SUPPORT", probs, [0], [0.9], {"final": 1.0})
    pred = ClaimPrediction("A claim with words.", "SUPPORT", 0.9, probs, [support], [1], [1])
    assert pred.evidence_selected and confidence_text(pred) == "90.0%"

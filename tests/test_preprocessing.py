"""Tests for data loading, schema validation, normalisation, splitting and config."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import ExperimentConfig, load_config
from src.preprocessing import (
    Claim,
    Document,
    grouped_split,
    load_processed,
    normalize_text,
    parse_claim,
    parse_document,
    tokenize,
    validate_against_corpus,
)

ROOT = Path(__file__).resolve().parents[1]


def test_normalize_text_collapses_whitespace_and_unicode() -> None:
    assert normalize_text("  Ａspirin reduces\n\trisk ") == "Aspirin reduces risk"


def test_tokenize_keeps_numbers_and_hyphens_and_drops_stopwords() -> None:
    assert tokenize("The IL-6 level was 30% higher in 2 groups") == [
        "il-6",
        "level",
        "30",
        "higher",
        "2",
        "groups",
    ]
    assert "the" in tokenize("the cell", remove_stopwords=False)


def test_parse_document_keeps_empty_sentences_to_preserve_indices() -> None:
    doc = parse_document({"doc_id": 5, "title": " T ", "abstract": ["A.", "  ", "B."]})
    assert doc.sentences == ("A.", "", "B.")
    assert doc.title == "T"


def test_claim_labels_and_rationales(toy_claims: list[Claim]) -> None:
    support, contradict, nei = toy_claims
    assert (support.label, contradict.label, nei.label) == ("SUPPORT", "CONTRADICT", "NEI")
    assert support.gold_doc_ids == {1}
    assert support.doc_label(1) == "SUPPORT" and support.doc_label(2) == "NEI"
    assert support.rationale_sets(1) == [frozenset({1})]
    assert nei.rationale_sentences(4) == set()


def test_claim_schema_rejects_bad_label() -> None:
    with pytest.raises(ValidationError):
        parse_claim(
            {"id": 1, "claim": "x", "evidence": {"1": [{"sentences": [0], "label": "MAYBE"}]}}
        )


def test_claim_schema_rejects_empty_claim() -> None:
    with pytest.raises(ValidationError):
        Claim(id=1, claim="")


def test_validate_against_corpus_flags_out_of_range_sentences(
    toy_corpus: dict[int, Document],
) -> None:
    bad = parse_claim(
        {"id": 1, "claim": "x", "evidence": {"2": [{"sentences": [7], "label": "SUPPORT"}]}}
    )
    with pytest.raises(ValueError, match="out of range"):
        validate_against_corpus([bad], toy_corpus)


def test_validate_against_corpus_accepts_valid_claims(
    toy_claims: list[Claim], toy_corpus: dict[int, Document]
) -> None:
    validate_against_corpus(toy_claims, toy_corpus)


def _claims_for_split() -> list[Claim]:
    claims = []
    for i in range(40):
        label = ("SUPPORT", "CONTRADICT", None)[i % 3]
        doc = 100 + i // 2  # pairs of claims share a cited abstract
        evidence = {str(doc): [{"sentences": [0], "label": label}]} if label else {}
        claims.append(
            parse_claim({"id": i, "claim": f"c{i}", "evidence": evidence, "cited_doc_ids": [doc]})
        )
    return claims


def test_grouped_split_is_deterministic_disjoint_and_group_preserving() -> None:
    claims = _claims_for_split()
    fit_a, val_a = grouped_split(claims, 0.25, seed=7)
    fit_b, val_b = grouped_split(claims, 0.25, seed=7)
    assert [c.id for c in val_a] == [c.id for c in val_b]
    assert {c.id for c in fit_a}.isdisjoint({c.id for c in val_a})
    assert len(fit_a) + len(val_a) == len(claims)
    val_docs = {d for c in val_a for d in c.cited_doc_ids}
    assert not any(d in val_docs for c in fit_a for d in c.cited_doc_ids)
    assert 0 < len(val_a) <= 0.25 * len(claims) + 2


def test_load_processed_reports_missing_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make data"):
        load_processed(tmp_path)


def test_shipped_configs_validate() -> None:
    advanced = load_config(ROOT / "configs/config.yaml")
    baseline = load_config(ROOT / "configs/baseline.yaml")
    assert advanced.retrieval.method == "hybrid" and advanced.reranker.enabled
    assert baseline.verifier.method == "tfidf" and not baseline.reranker.enabled


def test_config_overrides_and_unknown_keys() -> None:
    cfg = ExperimentConfig()
    changed = cfg.with_overrides({"reranker.enabled": False, "aggregation.docs_per_claim": 1})
    assert not changed.reranker.enabled and changed.aggregation.docs_per_claim == 1
    assert cfg.reranker.enabled  # original untouched
    with pytest.raises(KeyError):
        cfg.with_overrides({"reranker.nope": 1})
    with pytest.raises(ValidationError):
        cfg.with_overrides({"retrieval.method": "magic"})

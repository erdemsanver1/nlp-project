"""Tests for the stage-based error taxonomy and phenomenon tags."""

from __future__ import annotations

import pytest

from src.error_analysis import (
    classify_gold_pair,
    collect_errors,
    phenomenon_tags,
    summarize_errors,
    to_markdown,
)
from src.preprocessing import Claim, Document


def _pred(docs: list[dict], first: list[int], final: list[int], label: str = "NEI") -> dict:
    return {"label": label, "documents": docs, "first_stage_ranking": first, "ranking": final}


def _doc(doc_id: int, label: str, rationale: list[int]) -> dict:
    return {
        "doc_id": doc_id,
        "label": label,
        "rationale": rationale,
        "probs": {"SUPPORT": 0.1, "CONTRADICT": 0.1, "NEI": 0.8},
    }


@pytest.mark.parametrize(
    ("pred", "expected"),
    [
        (_pred([], first=[2, 3], final=[2, 3]), "retrieval_miss"),
        (_pred([_doc(2, "NEI", [])], first=[1, 2], final=[2, 1]), "rerank_demotion"),
        (_pred([_doc(2, "NEI", [])], first=[2, 3, 1], final=[2, 3, 1]), "ranking_cutoff"),
        (_pred([_doc(1, "NEI", [0])], first=[1], final=[1]), "rationale_miss"),
        (_pred([_doc(1, "NEI", [1])], first=[1], final=[1]), "false_nei"),
        (_pred([_doc(1, "CONTRADICT", [1])], first=[1], final=[1]), "label_flip"),
        (_pred([_doc(1, "SUPPORT", [0])], first=[1], final=[1]), "incomplete_rationale"),
        (_pred([_doc(1, "SUPPORT", [1])], first=[1], final=[1]), None),
    ],
)
def test_classify_gold_pair_assigns_first_failing_stage(
    pred: dict, expected: str | None, toy_claims: list[Claim]
) -> None:
    assert classify_gold_pair(pred, toy_claims[0], doc_id=1, k=1) == expected


def test_collect_errors_counts_false_positives(
    toy_claims: list[Claim], toy_corpus: dict[int, Document]
) -> None:
    support, _, nei = toy_claims
    preds = [
        _pred([_doc(1, "SUPPORT", [1]), _doc(3, "SUPPORT", [0])], [1, 3], [1, 3], "SUPPORT"),
        _pred([_doc(4, "CONTRADICT", [0])], [4], [4], "CONTRADICT"),
    ]
    errors = collect_errors(preds, [support, nei], toy_corpus, k=2)
    assert [e["category"] for e in errors] == ["wrong_abstract", "spurious_nei_claim"]
    summary = summarize_errors(errors, [support, nei], toy_corpus, preds)
    assert summary["n_errors"] == 2 and summary["claim_level"]["confusions"] == {
        "NEI->CONTRADICT": 1
    }
    assert "wrong_abstract" in summary["examples"]
    assert "# Error analysis (2 errors" in to_markdown(summary)


def test_phenomenon_tags(toy_claims: list[Claim], toy_corpus: dict[int, Document]) -> None:
    claim = Claim(id=1, claim="IL-6 and TNF levels do not increase by 30% in mice.")
    tags = phenomenon_tags(claim, toy_corpus, None)
    assert {"negation", "quantitative", "directional", "acronym_heavy"} <= set(tags)
    paraphrase = toy_claims[0].model_copy(update={"claim": "Salicylates prevent cardiac events."})
    assert "low_lexical_overlap" in phenomenon_tags(paraphrase, toy_corpus, 1)
    assert "low_lexical_overlap" not in phenomenon_tags(toy_claims[0], toy_corpus, 1)

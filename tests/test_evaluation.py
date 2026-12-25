"""Tests for SciFact metrics, retrieval metrics and significance tests (hand-computed values)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation import (
    confusion_matrix,
    metrics_from_table,
    per_claim_table,
    retrieval_metrics,
    scifact_counts,
    summarize,
)
from src.preprocessing import Claim, parse_claim
from src.significance import (
    bootstrap_ci,
    holm,
    mcnemar_exact,
    paired_bootstrap,
    paired_bootstrap_mean,
)


@pytest.fixture()
def claim_a() -> Claim:
    return parse_claim(
        {
            "id": 1,
            "claim": "a",
            "cited_doc_ids": [1, 2],
            "evidence": {
                "1": [{"sentences": [1], "label": "SUPPORT"}],
                "2": [
                    {"sentences": [0, 2], "label": "SUPPORT"},
                    {"sentences": [4], "label": "SUPPORT"},
                ],
            },
        }
    )


@pytest.fixture()
def claim_nei() -> Claim:
    return parse_claim({"id": 2, "claim": "b", "evidence": {}, "cited_doc_ids": [9]})


PRED_A = {
    1: {"label": "SUPPORT", "sentences": [1]},
    2: {"label": "SUPPORT", "sentences": [0, 3]},  # incomplete rationale {0, 2}
    5: {"label": "CONTRADICT", "sentences": [2]},  # not an evidence abstract
    7: {"label": "NEI", "sentences": [0]},  # NEI predictions are ignored
}


def test_scifact_counts_match_official_definitions(claim_a: Claim) -> None:
    assert scifact_counts(PRED_A, claim_a) == {
        "abs_pred": 3,
        "abs_gold": 2,
        "abs_label": 2,
        "abs_rationale": 1,
        "sent_pred": 4,
        "sent_gold": 4,
        "sent_select": 1,
        "sent_label": 1,
    }


def test_headline_metrics_hand_computed(claim_a: Claim, claim_nei: Claim) -> None:
    table = per_claim_table(["SUPPORT", "NEI"], [PRED_A, {}], [claim_a, claim_nei])
    m = summarize(table)
    assert m["abstract_label_f1"] == pytest.approx(0.8)
    assert m["abstract_rationalized_f1"] == pytest.approx(0.4)
    assert m["sentence_selection_f1"] == pytest.approx(0.25)
    assert m["claim_accuracy"] == 1.0 and m["fever_score"] == 1.0
    assert confusion_matrix(table) == [[1, 0, 0], [0, 0, 0], [0, 0, 1]]


def test_wrong_label_scores_zero_and_rationalized_needs_label(claim_a: Claim) -> None:
    flipped = {1: {"label": "CONTRADICT", "sentences": [1]}}
    counts = scifact_counts(flipped, claim_a)
    assert counts["abs_label"] == 0 and counts["abs_rationale"] == 0
    assert counts["sent_select"] == 1 and counts["sent_label"] == 0
    table = per_claim_table(["CONTRADICT"], [flipped], [claim_a])
    assert summarize(table)["fever_score"] == 0.0


def test_rationalized_uses_only_first_three_sentences(claim_a: Claim) -> None:
    late = {2: {"label": "SUPPORT", "sentences": [5, 6, 7, 4]}}
    assert scifact_counts(late, claim_a)["abs_rationale"] == 0


def test_metrics_from_table_vectorises_over_resamples(claim_a: Claim, claim_nei: Claim) -> None:
    table = per_claim_table(["SUPPORT", "SUPPORT"], [PRED_A, {}], [claim_a, claim_nei])
    batch = metrics_from_table(table, np.array([[0, 1], [1, 1], [0, 0]]))
    assert batch["claim_accuracy"].tolist() == [0.5, 0.0, 1.0]
    assert np.isclose(batch["abstract_label_f1"][0], 0.8)


def test_per_claim_table_rejects_length_mismatch(claim_a: Claim) -> None:
    with pytest.raises(ValueError):
        per_claim_table(["SUPPORT"], [], [claim_a])


def test_retrieval_metrics_hand_computed(claim_a: Claim, claim_nei: Claim) -> None:
    m = retrieval_metrics([[3, 1, 2], [9, 8]], [claim_a, claim_nei])  # NEI claims are skipped
    assert m["recall@1"] == 0.0 and m["recall@3"] == 1.0 and m["hit@3"] == 1.0
    assert m["precision@3"] == pytest.approx(0.6667, abs=1e-4)
    assert m["mrr"] == 0.5
    expected = (1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3))
    assert m["ndcg@10"] == pytest.approx(expected, abs=1e-4)


def _random_table(seed: int, accuracy: float, n: int = 200) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    gold = rng.integers(0, 3, n)
    pred = np.where(rng.random(n) < accuracy, gold, (gold + 1) % 3)
    ones = np.ones(n)
    return {
        "abs_pred": ones,
        "abs_gold": ones,
        "abs_label": (gold == pred).astype(float),
        "abs_rationale": (gold == pred).astype(float),
        "sent_pred": ones,
        "sent_gold": ones,
        "sent_select": ones,
        "sent_label": (gold == pred).astype(float),
        "claim_gold": gold,
        "claim_pred": pred,
        "fever": (gold == pred).astype(float),
    }


def test_paired_bootstrap_identical_and_clearly_different_systems() -> None:
    weak = _random_table(0, 0.4)
    same = paired_bootstrap(weak, weak, n_resamples=500)
    assert same["claim_accuracy"]["diff"] == 0.0 and same["claim_accuracy"]["p_value"] == 1.0
    strong = {**weak, "claim_pred": weak["claim_gold"].copy()}
    strong["fever"] = np.ones_like(weak["fever"])
    result = paired_bootstrap(
        strong, weak, metrics=("claim_accuracy", "fever_score"), n_resamples=500
    )
    assert result["claim_accuracy"]["diff"] > 0 and result["claim_accuracy"]["p_value"] < 0.01
    assert result["claim_accuracy"]["ci_low"] > 0
    with pytest.raises(ValueError):
        paired_bootstrap(weak, _random_table(1, 0.4), n_resamples=10)


def test_bootstrap_ci_contains_point_estimate() -> None:
    table = _random_table(3, 0.6)
    low, high = bootstrap_ci(table, metrics=("claim_accuracy",), n_resamples=500)["claim_accuracy"]
    assert low <= summarize(table)["claim_accuracy"] <= high


def test_paired_bootstrap_mean() -> None:
    a, b = np.ones(50), np.zeros(50)
    assert paired_bootstrap_mean(a, b, n_resamples=200)["p_value"] == 0.0


def test_mcnemar_and_holm() -> None:
    a = np.array([True] * 10 + [False] * 5)
    b = np.array([False] * 10 + [False] * 5)
    result = mcnemar_exact(a, b)
    assert (result["a_only"], result["b_only"]) == (10, 0)
    assert result["p_value"] == pytest.approx(2 * 0.5**10, abs=1e-6)
    assert mcnemar_exact(a, a)["p_value"] == 1.0
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_latex_escaping_and_percent_format() -> None:
    from src.reporting import pct, tex

    assert tex("IL-6 & TNF_a 50% {x}") == r"IL-6 \& TNF\_a 50\% \{x\}"
    assert pct(0.61234) == "61.2" and pct(None) == "--"


def test_update_readme_replaces_only_marked_blocks(tmp_path) -> None:
    from src.readme_tables import update_readme

    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- BEGIN:main -->\nold\n<!-- END:main -->\noutro\n")
    update_readme(readme, {"main": "| a |\n| --- |"})
    assert (
        readme.read_text()
        == "intro\n<!-- BEGIN:main -->\n| a |\n| --- |\n<!-- END:main -->\noutro\n"
    )
    with pytest.raises(ValueError, match="missing"):
        update_readme(readme, {"missing": "x"})


def test_update_readme_fills_empty_blocks_idempotently(tmp_path) -> None:
    from src.readme_tables import update_readme

    readme = tmp_path / "README.md"
    readme.write_text("<!-- BEGIN:main -->\n<!-- END:main -->\n")
    update_readme(readme, {"main": "x"})
    update_readme(readme, {"main": "y"})
    assert readme.read_text() == "<!-- BEGIN:main -->\ny\n<!-- END:main -->\n"


def test_latex_unicode_mapping_and_p_text() -> None:
    from src.reporting import p_text, tex

    assert tex("211·8 – 5 ± 1 μg") == r"211$\cdot$8 -- 5 $\pm$ 1 $\mu$g"
    assert p_text(0.0) == "$p<0.001$" and p_text(0.3521) == "$p=0.352$"


def test_display_names_and_word_clipping() -> None:
    from src.error_analysis import CATEGORIES, DISPLAY_NAMES, display_name
    from src.reporting import clip_words

    assert set(CATEGORIES) <= set(DISPLAY_NAMES)  # every category has a readable name
    assert display_name("spurious_nei_claim") == "Spurious NEI claim"
    assert display_name("new_code") == "new code"
    text = "alpha beta gamma delta"
    assert clip_words(text, 100) == text
    assert clip_words(text, 13) == "alpha beta ..."  # never cuts "gamma" mid-word
    assert clip_words("one, two three", 6) == "one ..."

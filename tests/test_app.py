"""Headless tests of the Streamlit demo and its presentation helpers (offline toy setup)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from conftest import offline_config
from streamlit.testing.v1 import AppTest

from models.baseline import TfidfVerifier
from src.components import TFIDF_VERIFIER_FILE
from src.display import (
    batch_rows,
    csv_safe,
    example_claims,
    highlight_abstract,
    model_kind,
    pipeline_summary,
    score_rows,
)
from src.inference import DocumentPrediction
from src.preprocessing import LABELS, Claim, Document

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def app_config(tmp_path: Path, toy_docs: list[Document], toy_claims: list[Claim]) -> Path:
    """Processed toy data, a TF-IDF verifier and an offline config file on disk."""
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "corpus.jsonl").write_text("\n".join(d.model_dump_json() for d in toy_docs))
    for split in ("fit", "val", "test"):
        (processed / f"claims_{split}.jsonl").write_text(
            "\n".join(c.model_dump_json() for c in toy_claims)
        )
    TfidfVerifier(C=10.0, max_features=500).fit(
        [
            "aspirin lowers heart attack risk",
            "vitamin d prevents fractures",
            "exercise causes insomnia",
        ]
        * 3,
        [
            "aspirin reduced myocardial infarction",
            "did not reduce fractures",
            "gut microbiota in mice",
        ]
        * 3,
        list(LABELS) * 3,
    ).save(tmp_path / "artifacts" / "models" / TFIDF_VERIFIER_FILE)
    cfg = offline_config().model_dump(mode="json")
    cfg["paths"] = {
        "raw_dir": str(tmp_path / "raw"),
        "processed_dir": str(processed),
        "artifacts_dir": str(tmp_path / "artifacts"),
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _app(app_config: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("FV_CONFIG", str(app_config))
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()


def test_app_verifies_a_claim(app_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = _app(app_config, monkeypatch)
    assert not at.exception
    at.text_area[0].input("Aspirin lowers the risk of myocardial infarction.").run()
    at.button[0].click().run()
    assert not at.exception and not at.error
    rendered = " ".join(m.value for m in at.markdown)
    assert "Verdict" in rendered
    assert any(m.label == "Confidence" for m in at.metric)
    assert any(m.label == "total" for m in at.metric)  # latency display
    assert any("English claims only" in c.value for c in at.caption)
    assert "must be in English" in " ".join(m.value for m in at.tabs[2].markdown)


def test_app_rejects_invalid_input(app_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = _app(app_config, monkeypatch)
    at.text_area[0].input("hi").run()
    at.button[0].click().run()
    assert at.error and "full statement" in at.error[0].value


def test_app_reports_missing_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = offline_config().model_dump(mode="json")
    cfg["paths"]["processed_dir"] = str(tmp_path / "missing")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    at = _app(path, monkeypatch)
    assert at.error and "make data" in at.error[0].value


def test_app_hides_test_scores_when_fallbacks_are_loaded(
    app_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = Path(yaml.safe_load(app_config.read_text())["paths"]["artifacts_dir"])
    (artifacts / "metrics.json").write_text(
        json.dumps({"systems": {"advanced": {"test": {"abstract_label_f1": 0.575}}}})
    )
    at = _app(app_config, monkeypatch)
    assert not at.exception
    assert not any(m.label == "Abstract label F1" for m in at.sidebar.metric)
    assert any("does not use" in i.value for i in at.sidebar.info)
    about = " ".join(m.value for m in at.tabs[2].markdown)
    assert "fine-tuned" not in about and "TF-IDF verifier" in about


def test_app_warns_about_the_sample_corpus(
    app_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed = Path(yaml.safe_load(app_config.read_text())["paths"]["processed_dir"])
    (processed / "stats.json").write_text(json.dumps({"subset_fallback": True}))
    at = _app(app_config, monkeypatch)
    assert not at.exception
    assert any("data/sample" in w.value and "(4 abstracts" in w.value for w in at.warning)
    assert any("over 4 scientific abstracts" in c.value for c in at.caption)
    assert "limited to 4 biomedical abstracts" in " ".join(m.value for m in at.tabs[2].markdown)
    assert not any("5,183" in c.value for c in at.caption)


def test_pipeline_summary_names_the_loaded_models() -> None:
    models = Path("artifacts/models")
    assert model_kind("artifacts/models/verifier", models) == "fine-tuned"
    assert model_kind("cross-encoder/nli-deberta-v3-xsmall", models).startswith("zero-shot")
    assert model_kind("tfidf-logreg", models) == "TF-IDF"
    info = {
        "rationale": {"backend": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
        "verifier": {"backend": "artifacts/models/verifier"},
        "reranker": {"backend": "disabled"},
    }
    text = pipeline_summary(info, models)
    assert "zero-shot (pretrained, not fine-tuned) rationale selector" in text
    assert "fine-tuned verifier" in text and "no reranker" in text


def test_highlight_escapes_html_and_marks_rationale() -> None:
    doc = Document(doc_id=1, title="t", sentences=("<b>bold</b> claim.", "Other sentence."))
    pred = DocumentPrediction(
        1,
        "t",
        1,
        "SUPPORT",
        {"SUPPORT": 0.9, "CONTRADICT": 0.05, "NEI": 0.05},
        [0],
        [0.87, 0.1],
        {"bm25": 1.0, "cross_encoder": float("nan")},
    )
    out = highlight_abstract(doc, pred)
    assert "&lt;b&gt;bold&lt;/b&gt;" in out and "<b>" not in out
    assert out.count("<mark") == 1 and "0.87" in out
    assert [r["score"] for r in score_rows(pred)] == ["BM25"]  # NaN cross-encoder score omitted


def test_example_claims_and_batch_rows(toy_claims: list[Claim]) -> None:
    examples = example_claims(toy_claims, per_label=1)
    assert len(examples) == 3 and all(k.startswith("[gold: ") for k in examples)
    assert batch_rows([], []) == []


def test_csv_safe_neutralises_formula_cells() -> None:
    rows = [
        {"claim": '=HYPERLINK("http://x")', "verdict": "Supported", "n": 3},
        {"claim": "  +1 attack", "verdict": "-", "n": -1},
    ]
    safe = csv_safe(rows)
    assert safe[0]["claim"].startswith("'=") and safe[1]["claim"].startswith("'  +")
    assert safe[1]["verdict"] == "'-" and safe[1]["n"] == -1  # numbers untouched
    assert rows[0]["claim"].startswith("=")  # input not mutated

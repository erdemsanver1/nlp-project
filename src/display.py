"""Pure presentation helpers for the Streamlit demo (HTML highlighting, tables, examples)."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from pathlib import Path

from src.inference import ClaimPrediction, DocumentPrediction
from src.preprocessing import LABELS, Claim, Document

LABEL_COLORS = {"SUPPORT": "#1a7f37", "CONTRADICT": "#cf222e", "NEI": "#6e7781"}
HIGHLIGHT_COLORS = {"SUPPORT": "#dafbe1", "CONTRADICT": "#ffebe9", "NEI": "#eaeef2"}
LABEL_NAMES = {"SUPPORT": "Supported", "CONTRADICT": "Refuted", "NEI": "Not enough info"}


def verdict_badge(label: str) -> str:
    """Small coloured HTML badge for a label."""
    color = LABEL_COLORS.get(label, "#6e7781")
    return (
        f'<span style="background:{color};color:white;padding:2px 10px;border-radius:12px;'
        f'font-weight:600">{html.escape(LABEL_NAMES.get(label, label))}</span>'
    )


def highlight_abstract(document: Document, prediction: DocumentPrediction) -> str:
    """Abstract as HTML with the selected rationale sentences highlighted.

    Every sentence and the title are HTML-escaped, so corpus text cannot inject markup.
    Selected sentences carry their selector score as a tooltip and a superscript.
    """
    selected = set(prediction.rationale)
    background = HIGHLIGHT_COLORS[prediction.label]
    parts = []
    for idx, sentence in enumerate(document.sentences):
        text = html.escape(sentence)
        score = prediction.sentence_scores[idx] if idx < len(prediction.sentence_scores) else None
        if idx in selected:
            tip = f"rationale score {score:.2f}" if score is not None else "selected"
            sup = "" if score is None else f"{score:.2f}"
            parts.append(
                f'<mark title="{tip}" style="background:{background};padding:1px 2px;'
                f'border-radius:3px">{text}<sup>{sup}</sup></mark>'
            )
        else:
            parts.append(f"<span>{text}</span>")
    return '<div style="line-height:1.6">' + " ".join(parts) + "</div>"


def score_rows(prediction: DocumentPrediction) -> list[dict[str, object]]:
    """Retrieval/reranking scores of one abstract as table rows (missing scores omitted)."""
    names = {
        "bm25": "BM25",
        "dense": "Dense cosine",
        "first_stage": "First-stage (fused)",
        "cross_encoder": "Cross-encoder logit",
        "final": "Final rank score",
    }
    rows = []
    for key, name in names.items():
        value = prediction.scores.get(key)
        if value is not None and value == value and abs(value) != float("inf"):  # skip NaN / inf
            rows.append({"score": name, "value": round(float(value), 4)})
    return rows


def probability_rows(probs: dict[str, float]) -> list[dict[str, object]]:
    """Class probabilities in a fixed order."""
    return [
        {"label": LABEL_NAMES[label], "probability": round(probs.get(label, 0.0), 4)}
        for label in LABELS
    ]


def confidence_text(pred: ClaimPrediction) -> str:
    """Confidence for display; "n/a" when no evidence was selected and the verifier never ran."""
    return f"{pred.confidence:.1%}" if pred.evidence_selected else "n/a"


def batch_rows(
    claims: Sequence[str], predictions: Sequence[ClaimPrediction]
) -> list[dict[str, object]]:
    """One summary row per verified claim (for the batch table and CSV download)."""
    rows = []
    for claim, pred in zip(claims, predictions, strict=True):
        evidence = [d for d in pred.documents if d.label != "NEI"]
        top = evidence[0] if evidence else (pred.documents[0] if pred.documents else None)
        rows.append(
            {
                "claim": claim,
                "verdict": LABEL_NAMES[pred.label],
                "confidence": round(pred.confidence, 3) if pred.evidence_selected else None,
                "top_abstract_id": top.doc_id if top else None,
                "top_abstract_title": top.title if top else "",
                "latency_ms": pred.latency_ms.get("total"),
            }
        )
    return rows


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def csv_safe(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """Copy of ``rows`` safe to open in a spreadsheet.

    Text cells starting (after leading spaces) with a formula character get a
    leading single quote, so uploaded claims cannot run as spreadsheet formulas.
    """
    safe = []
    for row in rows:
        clean = {}
        for key, value in row.items():
            if isinstance(value, str) and value.lstrip(" ").startswith(_FORMULA_PREFIXES):
                value = "'" + value
            clean[key] = value
        safe.append(clean)
    return safe


def example_claims(claims: Sequence[Claim], per_label: int = 2) -> dict[str, str]:
    """Deterministic test-set examples per gold label, keyed by a display string."""
    examples: dict[str, str] = {}
    for label in LABELS:
        picked = sorted((c for c in claims if c.label == label), key=lambda c: (len(c.claim), c.id))
        for claim in picked[:per_label]:
            examples[f"[gold: {LABEL_NAMES[label]}] {claim.claim}"] = claim.claim
    return examples


def model_kind(backend: str, models_dir: Path) -> str:
    """Plain-language kind of a backend; fine-tuned only if loaded from ``models_dir``."""
    if backend.startswith("tfidf"):
        return "TF-IDF"
    if Path(backend).is_relative_to(models_dir):
        return "fine-tuned"
    return "zero-shot (pretrained, not fine-tuned)"


def pipeline_summary(info: dict[str, dict[str, object]], models_dir: Path) -> str:
    """Markdown description of the pipeline as actually loaded (fallbacks included)."""
    rationale = info.get("rationale", {}).get("backend", "")
    verifier = info.get("verifier", {}).get("backend", "")
    reranker = info.get("reranker", {}).get("backend", "disabled")
    rerank = (
        "a cross-encoder reranks the top candidates"
        if reranker != "disabled"
        else "no reranker is loaded, so the fused ranking is used as is"
    )
    return (
        "**Pipeline.** (1) BM25 and a dense bi-encoder retrieve candidate abstracts, fused "
        f"into one ranking; (2) {rerank}; (3) a {model_kind(str(rationale), models_dir)} "
        "rationale selector picks evidence sentences in each top abstract; (4) a "
        f"{model_kind(str(verifier), models_dir)} verifier labels each (claim, evidence) "
        "pair; (5) verdicts are aggregated across abstracts."
    )


def subset_fallback(stats_path: Path) -> bool:
    """Whether the processed data came from the ``data/sample`` subset (SciFact download failed)."""
    try:
        return bool(json.loads(stats_path.read_text(encoding="utf-8")).get("subset_fallback"))
    except (OSError, json.JSONDecodeError, AttributeError):
        return False


def headline_metrics(metrics_path: Path) -> dict[str, float]:
    """Test-set headline metrics of the advanced system from ``metrics.json`` (empty if absent)."""
    if not metrics_path.exists():
        return {}
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        return dict(data["systems"]["advanced"]["test"])
    except (KeyError, json.JSONDecodeError, TypeError):
        return {}

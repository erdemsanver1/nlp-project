"""Error analysis of test predictions: stage-based taxonomy, phenomenon tags and examples.

The error unit is the (claim, abstract) pair, the unit of the official
abstract-level metric. Each error gets one *primary category*, the first
pipeline stage that failed:

=====================  =======================================================
retrieval_miss         gold abstract not among the first-stage candidates
rerank_demotion        gold abstract was in the first-stage top-k, reranked out
ranking_cutoff         gold abstract retrieved but ranked below the top-k
rationale_miss         abstract verified, but no gold rationale sentence selected
false_nei              gold rationale (partly) selected, verdict NEI
label_flip             SUPPORT predicted for CONTRADICT or vice versa
incomplete_rationale   correct label, no complete gold rationale in top-3
spurious_nei_claim     verdict asserted for a claim without any gold evidence
wrong_abstract         verdict asserted on a non-evidence abstract
=====================  =======================================================

and any number of rule-based *phenomenon tags* (negation, numbers, ...).

Usage::

    python -m src.error_analysis --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from scipy.stats import fisher_exact

from src.config import load_config
from src.preprocessing import Claim, Document, load_processed, tokenize

CATEGORIES: dict[str, str] = {
    "retrieval_miss": "gold abstract not among first-stage candidates",
    "rerank_demotion": "gold abstract in first-stage top-k but reranked out of it",
    "ranking_cutoff": "gold abstract retrieved but ranked below the verified top-k",
    "rationale_miss": "abstract verified but no gold rationale sentence selected",
    "false_nei": "gold rationale (partly) selected but verdict NEI",
    "label_flip": "opposite verdict (SUPPORT vs CONTRADICT)",
    "incomplete_rationale": "correct label but no complete gold rationale in top-3 sentences",
    "spurious_nei_claim": "verdict asserted for a claim with no gold evidence",
    "wrong_abstract": "verdict asserted on a non-evidence abstract (claim has evidence elsewhere)",
}
# Readable names for figures and tables; the codes stay the identifiers in the artifacts.
DISPLAY_NAMES: dict[str, str] = {
    "retrieval_miss": "Retrieval miss",
    "rerank_demotion": "Rerank demotion",
    "ranking_cutoff": "Ranking cutoff",
    "rationale_miss": "Rationale miss",
    "false_nei": "False NEI",
    "label_flip": "Label flip",
    "incomplete_rationale": "Incomplete rationale",
    "spurious_nei_claim": "Spurious NEI claim",
    "wrong_abstract": "Wrong abstract",
    "acronym_heavy": "Acronym-heavy",
    "causal": "Causal",
    "directional": "Directional",
    "hedged_evidence": "Hedged evidence",
    "long_abstract": "Long abstract",
    "low_lexical_overlap": "Low lexical overlap",
    "multi_abstract": "Multi-abstract claim",
    "multi_sentence_rationale": "Multi-sentence rationale",
    "negation": "Negation",
    "quantitative": "Quantitative",
}


def display_name(code: str) -> str:
    """Readable name of an error category or phenomenon tag."""
    return DISPLAY_NAMES.get(code, code.replace("_", " "))


_NEGATION = re.compile(
    r"\b(not|no|never|without|lack\w*|fail\w*|cannot|absen\w*|neither|nor|none)\b", re.I
)
_QUANT = re.compile(r"\d|%|\b(percent|fold|half|twice|times|ratio|majority|minority)\b", re.I)
_DIRECTION = re.compile(
    r"\b(increas\w*|decreas\w*|higher|lower|more|less|reduc\w*|elevat\w*|enhanc\w*|inhibit\w*|"
    r"promot\w*|improv\w*|worse\w*|greater|fewer|suppress\w*|impair\w*|attenuat\w*)\b",
    re.I,
)
_CAUSAL = re.compile(
    r"\b(caus\w*|lead\w* to|induc\w*|result\w* in|due to|responsible|mediat\w*|driv\w*)\b", re.I
)
_HEDGE = re.compile(
    r"\b(may|might|suggest\w*|associat\w*|potential\w*|likely|could|possibl\w*)\b", re.I
)
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9-]{1,}\b")


def phenomenon_tags(claim: Claim, corpus: Mapping[int, Document], doc_id: int | None) -> list[str]:
    """Rule-based linguistic / evidence-structure tags of a (claim, abstract) pair."""
    text = claim.claim
    tags = [
        name
        for name, pattern in (
            ("negation", _NEGATION),
            ("quantitative", _QUANT),
            ("directional", _DIRECTION),
            ("causal", _CAUSAL),
        )
        if pattern.search(text)
    ]
    if len(_ACRONYM.findall(text)) >= 2:
        tags.append("acronym_heavy")
    if len(claim.evidence) > 1:
        tags.append("multi_abstract")
    if doc_id is not None and doc_id in claim.evidence:
        sets = claim.rationale_sets(doc_id)
        rationale = " ".join(
            corpus[doc_id].sentences[i] for i in sorted(claim.rationale_sentences(doc_id))
        )
        if any(len(s) > 1 for s in sets):
            tags.append("multi_sentence_rationale")
        c_tok, r_tok = set(tokenize(text)), set(tokenize(rationale))
        if c_tok and len(c_tok & r_tok) / len(c_tok | r_tok) < 0.1:
            tags.append("low_lexical_overlap")
        if _HEDGE.search(rationale):
            tags.append("hedged_evidence")
    if doc_id is not None and len(corpus[doc_id].sentences) > 15:
        tags.append("long_abstract")
    return tags


def _rank(ranking: Sequence[int], doc_id: int) -> int | None:
    return ranking.index(doc_id) + 1 if doc_id in ranking else None


def classify_gold_pair(pred: dict, claim: Claim, doc_id: int, k: int) -> str | None:
    """Primary category of a gold (claim, abstract) pair, or ``None`` if fully correct."""
    verified = {d["doc_id"]: d for d in pred["documents"]}
    if doc_id not in verified:
        first, final = _rank(pred["first_stage_ranking"], doc_id), _rank(pred["ranking"], doc_id)
        if first is None:
            return "retrieval_miss"
        if first <= k and (final is None or final > k):
            return "rerank_demotion"
        return "ranking_cutoff"
    doc = verified[doc_id]
    gold_label, selected = claim.doc_label(doc_id), set(doc["rationale"])
    if doc["label"] == "NEI":
        return "false_nei" if selected & claim.rationale_sentences(doc_id) else "rationale_miss"
    if doc["label"] != gold_label:
        return "label_flip"
    if not any(g <= set(doc["rationale"][:3]) for g in claim.rationale_sets(doc_id)):
        return "incomplete_rationale"
    return None


def _error_record(
    pred: dict, claim: Claim, corpus: Mapping[int, Document], doc_id: int, category: str
) -> dict:
    """Error entry with labels, ranks, probabilities, rationale texts and tags."""
    doc = next((d for d in pred["documents"] if d["doc_id"] == doc_id), None)
    selected = doc["rationale"] if doc else []
    gold = sorted(claim.rationale_sentences(doc_id))
    sentences = corpus[doc_id].sentences
    return {
        "claim_id": claim.id,
        "claim": claim.claim,
        "doc_id": doc_id,
        "category": category,
        "gold_label": claim.doc_label(doc_id),
        "pred_label": doc["label"] if doc else "NOT_VERIFIED",
        "claim_gold_label": claim.label,
        "claim_pred_label": pred["label"],
        "first_stage_rank": _rank(pred["first_stage_ranking"], doc_id),
        "final_rank": _rank(pred["ranking"], doc_id),
        "probs": doc["probs"] if doc else None,
        "selected_sentences": selected,
        "gold_sentences": gold,
        "selected_text": " ".join(sentences[i] for i in selected),
        "gold_text": " ".join(sentences[i] for i in gold),
        "title": corpus[doc_id].title,
        "tags": phenomenon_tags(claim, corpus, doc_id),
    }


def collect_errors(
    preds: Sequence[dict], claims: Sequence[Claim], corpus: Mapping[int, Document], k: int
) -> list[dict]:
    """Every abstract-level error of the predictions, with category, tags and trace."""
    errors = []
    for pred, claim in zip(preds, claims, strict=True):
        for doc_id in sorted(claim.gold_doc_ids):
            category = classify_gold_pair(pred, claim, doc_id, k)
            if category:
                errors.append(_error_record(pred, claim, corpus, doc_id, category))
        for doc in pred["documents"]:
            if doc["label"] != "NEI" and doc["doc_id"] not in claim.evidence:
                category = "wrong_abstract" if claim.evidence else "spurious_nei_claim"
                errors.append(_error_record(pred, claim, corpus, doc["doc_id"], category))
    return errors


def tag_association(
    errors: Sequence[dict], claims: Sequence[Claim], corpus: Mapping[int, Document]
) -> dict:
    """For gold pairs: miss rate with vs without each tag, and a two-sided Fisher exact test."""
    missed = {
        (e["claim_id"], e["doc_id"])
        for e in errors
        if e["category"] in CATEGORIES
        and e["category"] not in {"spurious_nei_claim", "wrong_abstract", "incomplete_rationale"}
    }
    pairs = [(c, d) for c in claims for d in sorted(c.gold_doc_ids)]
    tagged = [(set(phenomenon_tags(c, corpus, d)), (c.id, d) in missed) for c, d in pairs]
    out = {}
    for tag in sorted({t for tags, _ in tagged for t in tags}):
        with_tag = [m for tags, m in tagged if tag in tags]
        without = [m for tags, m in tagged if tag not in tags]
        if not with_tag or not without:
            continue
        table = [
            [sum(with_tag), len(with_tag) - sum(with_tag)],
            [sum(without), len(without) - sum(without)],
        ]
        odds, p_value = fisher_exact(table)
        out[tag] = {
            "n_pairs": len(with_tag),
            "miss_rate_with": round(sum(with_tag) / len(with_tag), 4),
            "miss_rate_without": round(sum(without) / len(without), 4),
            "odds_ratio": round(float(odds), 3),
            "p_value": round(float(p_value), 4),
        }
    return out


def _confidence(error: dict) -> float:
    probs = error["probs"] or {}
    return max(probs.get("SUPPORT", 0.0), probs.get("CONTRADICT", 0.0), probs.get("NEI", 0.0))


def summarize_errors(
    errors: Sequence[dict],
    claims: Sequence[Claim],
    corpus: Mapping[int, Document],
    preds: Sequence[dict],
    examples_per_category: int = 3,
) -> dict:
    """Counts per category and tag, cross-tabs, Fisher tests, claim-level errors and examples."""
    n = len(errors)
    cats = Counter(e["category"] for e in errors)
    tags = Counter(t for e in errors for t in e["tags"])
    examples = {}
    for cat in CATEGORIES:
        chosen = sorted(
            (e for e in errors if e["category"] == cat),
            key=lambda e: (-_confidence(e), e["claim_id"], e["doc_id"]),
        )[:examples_per_category]
        if chosen:
            examples[cat] = chosen
    claim_errors = Counter(
        (c.label, p["label"]) for p, c in zip(preds, claims, strict=True) if p["label"] != c.label
    )
    return {
        "unit": "(claim, abstract) pair",
        "n_errors": n,
        "n_claims_with_error": len({e["claim_id"] for e in errors}),
        "categories": {
            c: {"count": cats[c], "share": round(cats[c] / n, 4) if n else 0.0, "description": d}
            for c, d in CATEGORIES.items()
        },
        "tags": {t: {"count": v, "share": round(v / n, 4)} for t, v in tags.most_common()},
        "category_by_gold_label": {
            c: dict(Counter(e["gold_label"] for e in errors if e["category"] == c))
            for c in CATEGORIES
            if cats[c]
        },
        "category_by_tag": {
            t: dict(Counter(e["category"] for e in errors if t in e["tags"])) for t in tags
        },
        "tag_association_gold_pairs": tag_association(errors, claims, corpus),
        "claim_level": {
            "n_errors": sum(claim_errors.values()),
            "confusions": {f"{g}->{p}": v for (g, p), v in sorted(claim_errors.items())},
        },
        "examples": examples,
    }


def write_csv(path: Path, errors: Sequence[dict]) -> None:
    """One row per error (lists joined with ';')."""
    fields = [
        "claim_id",
        "doc_id",
        "category",
        "gold_label",
        "pred_label",
        "claim_gold_label",
        "claim_pred_label",
        "first_stage_rank",
        "final_rank",
        "p_support",
        "p_contradict",
        "p_nei",
        "tags",
        "selected_sentences",
        "gold_sentences",
        "claim",
        "title",
        "gold_text",
        "selected_text",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for e in errors:
            probs = e["probs"] or {}
            writer.writerow(
                {
                    **{k: e[k] for k in fields if k in e},
                    "p_support": probs.get("SUPPORT"),
                    "p_contradict": probs.get("CONTRADICT"),
                    "p_nei": probs.get("NEI"),
                    "tags": ";".join(e["tags"]),
                    "selected_sentences": ";".join(map(str, e["selected_sentences"])),
                    "gold_sentences": ";".join(map(str, e["gold_sentences"])),
                }
            )


def to_markdown(summary: dict) -> str:
    """Human-readable report of the error summary."""
    lines = [
        f"# Error analysis ({summary['n_errors']} errors, unit: {summary['unit']})",
        "",
        f"Claims with at least one error: {summary['n_claims_with_error']}.",
        "",
        "| Category | Count | Share | Description |",
        "|---|---:|---:|---|",
    ]
    for name, c in summary["categories"].items():
        lines.append(f"| {name} | {c['count']} | {c['share']:.1%} | {c['description']} |")
    lines += [
        "",
        "## Phenomenon tags among errors",
        "",
        "| Tag | Count | Share |",
        "|---|---:|---:|",
    ]
    lines += [f"| {t} | {v['count']} | {v['share']:.1%} |" for t, v in summary["tags"].items()]
    lines += [
        "",
        "## Tag association with missed gold pairs (Fisher exact test)",
        "",
        "| Tag | Gold pairs | Miss rate with | Miss rate without | Odds ratio | p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for t, v in summary["tag_association_gold_pairs"].items():
        lines.append(
            f"| {t} | {v['n_pairs']} | {v['miss_rate_with']:.1%} | {v['miss_rate_without']:.1%} | "
            f"{v['odds_ratio']} | {v['p_value']} |"
        )
    lines += ["", "## Claim-level confusions", ""]
    lines += [f"- {k}: {v}" for k, v in summary["claim_level"]["confusions"].items()]
    lines += ["", "## Examples (most confident errors per category)", ""]
    for cat, items in summary["examples"].items():
        lines += [f"### {cat}", ""]
        for e in items:
            probs = e["probs"] or {}
            lines += [
                f"- **Claim {e['claim_id']}** "
                f"({e['claim_gold_label']} -> {e['claim_pred_label']}): {e['claim']}",
                f"  - Abstract {e['doc_id']} *{e['title']}*; gold {e['gold_label']}, "
                f"predicted {e['pred_label']}; "
                f"ranks first/final {e['first_stage_rank']}/{e['final_rank']}; "
                f"p(S/C/N) = {probs.get('SUPPORT', 0):.2f}/{probs.get('CONTRADICT', 0):.2f}/"
                f"{probs.get('NEI', 0):.2f}",
                f"  - Gold rationale: {e['gold_text'] or '-'}",
                f"  - Selected: {e['selected_text'] or '-'}",
                "",
            ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point: analyse ``artifacts/predictions/<system>.jsonl``."""
    parser = argparse.ArgumentParser(description="Categorise test-set errors")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--system", default="advanced")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    data = load_processed(cfg.paths.processed_dir)
    art = cfg.paths.artifacts_dir
    metrics = json.loads((art / "metrics.json").read_text(encoding="utf-8"))
    k = metrics["systems"][args.system]["decision"]["docs_per_claim"]
    with (art / "predictions" / f"{args.system}.jsonl").open(encoding="utf-8") as handle:
        preds = [json.loads(line) for line in handle]
    by_id = {c.id: c for c in data.test}
    claims = [by_id[p["id"]] for p in preds]
    errors = collect_errors(preds, claims, data.corpus, k)
    summary = summarize_errors(errors, claims, data.corpus, preds)
    summary["system"], summary["verified_docs_per_claim"] = args.system, k
    (art / "error_analysis.json").write_text(
        json.dumps({**summary, "errors": errors}, indent=2), encoding="utf-8"
    )
    write_csv(art / "error_analysis.csv", errors)
    (art / "error_analysis.md").write_text(to_markdown(summary), encoding="utf-8")
    print(
        json.dumps(
            {c: v["count"] for c, v in summary["categories"].items()} | {"total": len(errors)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

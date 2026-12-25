"""Markdown result tables for README.md, generated from the experiment artifacts.

Each table replaces the text between ``<!-- BEGIN:<name> -->`` and
``<!-- END:<name> -->`` in the README, so the documentation can never drift
from ``artifacts/metrics.json`` and ``artifacts/error_analysis.json``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from src.error_analysis import display_name

ROWS_MAIN = (
    ("lexical_baseline", "Baseline 1: BM25 + TF-IDF logistic regression"),
    ("zeroshot_nli_baseline", "Baseline 2: BM25 + zero-shot NLI"),
    ("advanced", "**Advanced** (hybrid + rerank + fine-tuned selector & NLI)"),
)
ROWS_ABLATION = (
    ("ablation_bm25_only", "BM25 instead of hybrid retrieval"),
    ("ablation_dense_only", "Dense instead of hybrid retrieval"),
    ("ablation_no_reranker", "No cross-encoder reranker"),
    ("ablation_zero_shot_rationale", "Zero-shot rationale selector"),
    ("ablation_no_rationale_selection", "Whole abstract as evidence"),
    ("ablation_zero_shot_verifier", "Zero-shot NLI verifier"),
)
METRICS = (
    ("abstract_label_f1", "Abs. label F1"),
    ("abstract_rationalized_f1", "Abs. rationalized F1"),
    ("sentence_selection_f1", "Sent. selection F1"),
    ("sentence_label_f1", "Sent. sel.+label F1"),
    ("claim_accuracy", "Claim acc."),
    ("claim_macro_f1", "Claim macro-F1"),
    ("fever_score", "FEVER score"),
)


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _md(header: Sequence[str], rows: Sequence[Sequence[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    return "\n".join(
        [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(sep) + " |",
            *("| " + " | ".join(r) + " |" for r in rows),
        ]
    )


def data_section(m: dict) -> str:
    """Split statistics."""
    rows = []
    for split, name in (
        ("fit", "train (fit)"),
        ("val", "validation"),
        ("test", "test = official dev"),
    ):
        s = m["data"]["splits"][split]
        lab = s["claim_labels"]
        rows.append(
            [
                name,
                str(s["n_claims"]),
                str(lab.get("SUPPORT", 0)),
                str(lab.get("CONTRADICT", 0)),
                str(lab.get("NEI", 0)),
                str(sum(s["evidence_pairs"].values())),
            ]
        )
    return _md(["split", "claims", "SUPPORT", "CONTRADICT", "NEI", "evidence pairs"], rows)


def main_section(m: dict) -> str:
    """Baselines vs advanced system, plus the advanced system's CIs."""
    rows = [
        [name] + [_pct(m["systems"][k]["test"][c]) for c, _ in METRICS] for k, name in ROWS_MAIN
    ]
    ci = m["systems"]["advanced"]["test_ci95"]
    rows.append(
        ["  95% CI of advanced"] + [f"[{_pct(ci[c][0])}, {_pct(ci[c][1])}]" for c, _ in METRICS]
    )
    return _md(["system"] + [h for _, h in METRICS], rows)


def significance_section(m: dict) -> str:
    """Paired bootstrap / McNemar of advanced vs the baselines."""
    rows = []
    for key, name in ROWS_MAIN[:2]:
        sig = m["significance"][key]
        b = sig["bootstrap"]["abstract_label_f1"]
        c = sig["bootstrap"]["claim_macro_f1"]
        mc = sig["mcnemar_claim_label"]
        rows.append(
            [
                name,
                f"{100 * b['diff']:+.1f} [{100 * b['ci_low']:+.1f}, {100 * b['ci_high']:+.1f}]",
                _p(b["p_holm"]),
                f"{100 * c['diff']:+.1f}",
                _p(c["p_holm"]),
                f"{mc['a_only']} / {mc['b_only']}, p={_p(mc['p_value'])}",
            ]
        )
    return _md(
        [
            "advanced vs",
            "Δ abs. label F1 [95% CI]",
            "p (Holm)",
            "Δ claim macro-F1",
            "p (Holm)",
            "McNemar (only adv. / only base correct)",
        ],
        rows,
    )


def ablation_section(m: dict) -> str:
    """Ablation differences with Holm-adjusted p-values."""
    adv = m["systems"]["advanced"]["test"]
    cols = ("abstract_label_f1", "abstract_rationalized_f1", "sentence_label_f1", "claim_macro_f1")
    rows = [["full advanced system"] + [_pct(adv[c]) for c in cols] + [""]]
    for key, name in ROWS_ABLATION:
        s, sig = m["systems"][key]["test"], m["significance"][key]["bootstrap"]
        cells = [f"{_pct(s[c])} ({100 * (s[c] - adv[c]):+.1f})" for c in cols]
        rows.append([name] + cells + [_p(sig["abstract_label_f1"]["p_holm"])])
    return _md(
        [
            "variant",
            "Abs. label F1",
            "Abs. rat. F1",
            "Sent. sel.+label F1",
            "Claim macro-F1",
            "p (Holm), abs. label",
        ],
        rows,
    )


def retrieval_section(m: dict) -> str:
    """Retrieval metrics of the four retrievers."""
    s = m["systems"]
    variants = (
        ("BM25", s["ablation_bm25_only"]["retrieval_first_stage"]),
        ("Dense (BGE-small)", s["ablation_dense_only"]["retrieval_first_stage"]),
        ("Hybrid", s["advanced"]["retrieval_first_stage"]),
        ("Hybrid + cross-encoder", s["advanced"]["retrieval_final"]),
    )
    cols = ("recall@1", "recall@3", "recall@10", "recall@20", "ndcg@10", "mrr")
    return _md(
        ["retriever", "R@1", "R@3", "R@10", "R@20", "nDCG@10", "MRR"],
        [[n] + [_pct(v[c]) for c in cols] for n, v in variants],
    )


def tuning_section(m: dict) -> str:
    """Selected hyper-parameters."""
    t, tr = m["tuning"], m["training"]
    h, r, d = t["hybrid"]["best"], t["reranker"]["best"], m["systems"]["advanced"]["decision"]
    sweep = tr["verifier_sweep"]["best"]
    fusion = f"linear, α = {h['alpha']}" if h["fusion"] == "linear" else f"RRF, k = {h['rrf_k']}"
    rows = [
        [
            "BM25",
            f"k1 = {t['bm25']['best']['k1']}, b = {t['bm25']['best']['b']}",
            "val nDCG@10",
            _pct(t["bm25"]["best"]["ndcg@10"]),
        ],
        ["hybrid fusion", fusion, "val nDCG@10", _pct(h["ndcg@10"])],
        [
            "reranker",
            f"depth {r['depth']}, weight {r['weight']}",
            "val nDCG@10",
            _pct(r["ndcg@10"]),
        ],
        [
            "rationale threshold (fine-tuned)",
            str(t["rationale"]["trained"]["best"]["threshold"]),
            "val sentence F1",
            _pct(t["rationale"]["trained"]["best"]["f1"]),
        ],
        [
            "verifier",
            f"{sweep['model'].split('/')[-1]}, lr {sweep['learning_rate']:g}",
            "val pair macro-F1",
            _pct(max(x["val_score"] for x in tr["verifier_sweep"]["runs"])),
        ],
        [
            "TF-IDF LR",
            f"C = {tr['tfidf_verifier']['best']['C']}",
            "val pair macro-F1",
            _pct(tr["tfidf_verifier"]["best"]["val_macro_f1"]),
        ],
        [
            "decision rule",
            f"{d['docs_per_claim']} abstracts, threshold {d['doc_threshold']}, {d['method']}",
            "val abs. label F1",
            _pct(m["systems"]["advanced"]["val"]["abstract_label_f1"]),
        ],
    ]
    return _md(["component", "selected value", "selection metric", "val score"], rows, "llll")


def efficiency_section(m: dict) -> str:
    """Single-claim latency per device and model sizes."""
    lat = m.get("latency", {})
    if not lat:
        return "_Latency benchmark not run._"
    devices = list(lat)
    stages = ("retrieval", "rerank", "rationale", "verification", "aggregation", "total")
    table = _md(
        ["stage (ms, mean)"] + devices,
        [[s] + [f"{lat[d]['stages_ms'][s]['mean']:.1f}" for d in devices] for s in stages],
    )
    comps = lat[devices[0]]["components"]
    sizes = _md(
        ["stage", "model", "parameters", "fp32 weights"],
        [
            [
                k,
                f"`{v['backend']}`",
                f"{v['parameters'] / 1e6:.1f} M" if v["parameters"] else "-",
                f"{v['size_mb']} MB" if v["size_mb"] else "-",
            ]
            for k, v in comps.items()
        ],
        "llrr",
    )
    total_p = sum(v["parameters"] or 0 for v in comps.values()) / 1e6
    total_mb = sum(v["size_mb"] or 0 for v in comps.values())
    n = lat[devices[0]]["n_claims"]
    return (
        f"{table}\n\n{n} test claims, one at a time, after 3 warm-up claims.\n\n{sizes}\n\n"
        f"Total: {total_p:.1f} M parameters, {total_mb:.0f} MB of fp32 weights."
    )


def errors_section(e: dict) -> str:
    """Error categories."""
    rows = [
        [display_name(c), str(v["count"]), f"{100 * v['share']:.1f}%", v["description"]]
        for c, v in sorted(e["categories"].items(), key=lambda kv: -kv[1]["count"])
    ]
    return (
        _md(["category", "errors", "share", "definition"], rows, "lrrl")
        + f"\n\nTotal: {e['n_errors']} errors (claim-abstract pairs) involving "
        f"{e['n_claims_with_error']} test claims."
    )


def render_sections(metrics: dict, errors: dict) -> dict[str, str]:
    """All README sections keyed by marker name."""
    return {
        "data": data_section(metrics),
        "main": main_section(metrics),
        "significance": significance_section(metrics),
        "ablation": ablation_section(metrics),
        "retrieval": retrieval_section(metrics),
        "tuning": tuning_section(metrics),
        "efficiency": efficiency_section(metrics),
        "errors": errors_section(errors),
    }


def update_readme(path: Path, sections: dict[str, str]) -> None:
    """Replace each marked block of ``path`` with its generated section.

    Raises:
        ValueError: if a section has no BEGIN/END marker pair in the file.
    """
    text = path.read_text(encoding="utf-8")
    for name, body in sections.items():
        pattern = re.compile(rf"(<!-- BEGIN:{name} -->\n)(?:.*?\n)?(<!-- END:{name} -->)", re.S)
        if not pattern.search(text):
            raise ValueError(f"README marker for section {name!r} not found")
        text = pattern.sub(lambda match, b=body: match.group(1) + b + "\n" + match.group(2), text)
    path.write_text(text, encoding="utf-8")

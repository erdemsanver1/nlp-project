"""Generate the report's LaTeX tables and figures from the experiment artifacts.

Every number in ``report/tables`` and ``report/figures`` is read from
``artifacts/metrics.json`` or ``artifacts/error_analysis.json``; nothing is typed
by hand. Scores are printed x100 with one decimal.

Usage::

    python -m src.reporting --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from src.config import load_config
from src.error_analysis import CATEGORIES, display_name
from src.figures import render_all
from src.readme_tables import render_sections, update_readme

MAIN = (
    ("lexical_baseline", "BM25 + TF-IDF LR"),
    ("zeroshot_nli_baseline", "BM25 + zero-shot NLI"),
    ("advanced", "Advanced (full)"),
)
ABLATIONS = (
    ("ablation_bm25_only", "BM25 instead of hybrid"),
    ("ablation_dense_only", "Dense instead of hybrid"),
    ("ablation_no_reranker", "No cross-encoder reranker"),
    ("ablation_zero_shot_rationale", "Zero-shot rationale selector"),
    ("ablation_no_rationale_selection", "Whole abstract as evidence"),
    ("ablation_zero_shot_verifier", "Zero-shot NLI verifier"),
)
HEADLINE_COLS = (
    ("abstract_label_f1", "Abs.\\ label"),
    ("abstract_rationalized_f1", "Abs.\\ rat."),
    ("sentence_selection_f1", "Sent.\\ sel."),
    ("sentence_label_f1", "Sent.\\ sel.+lab."),
    ("claim_accuracy", "Claim acc."),
    ("claim_macro_f1", "Claim m-F1"),
    ("fever_score", "FEVER"),
)
# Abbreviations for the narrow "Gold / pred" column of the examples table.
_SHORT_LABEL = {"SUPPORT": "SUP", "CONTRADICT": "CON", "NEI": "NEI", "NOT_VERIFIED": "n.v."}
_LATEX_SPECIAL = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
}


_UNICODE = {
    "\u00b7": r"$\cdot$",
    "\u2013": "--",
    "\u2014": "---",
    "\u2212": "$-$",
    "\u00b1": r"$\pm$",
    "\u00d7": r"$\times$",
    "\u2264": r"$\leq$",
    "\u2265": r"$\geq$",
    "\u00b5": r"$\mu$",
    "\u03bc": r"$\mu$",
    "\u03b1": r"$\alpha$",
    "\u03b2": r"$\beta$",
    "\u03b3": r"$\gamma$",
    "\u03ba": r"$\kappa$",
    "\u00b0": r"$^{\circ}$",
    "\u2018": "`",
    "\u2019": "'",
    "\u201c": "``",
    "\u201d": "''",
}


def tex(text: object) -> str:
    """Escape LaTeX special characters and map common scientific Unicode symbols."""
    return "".join(_LATEX_SPECIAL.get(ch, _UNICODE.get(ch, ch)) for ch in str(text))


def p_text(p: float) -> str:
    """Inline p-value for captions, e.g. ``$p<0.001$`` or ``$p=0.352$``."""
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def clip_words(text: str, limit: int) -> str:
    """``text`` shortened to at most ``limit`` characters at a word boundary, with "..."."""
    if len(text) <= limit:
        return text
    cut = text[: limit + 1].rsplit(" ", 1)[0].rstrip(" ,;:")
    return cut + " ..."


def fmt_p(p: float) -> str:
    """p-value for print; bootstrap resolution makes values below 0.001 indistinguishable."""
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def pct(value: float | None, digits: int = 1) -> str:
    """Score in [0, 1] printed x100."""
    return "--" if value is None else f"{100 * value:.{digits}f}"


def _table(
    spec: str,
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    caption: str,
    label: str,
    size: str = "\\small",
    star: bool = False,
    fit: bool = False,
) -> str:
    """booktabs table; ``fit`` scales a wide tabular down to the line width."""
    env = "table*" if star else "table"
    lines = [
        f"\\begin{{{env}}}[!htbp]",
        "\\centering",
        size,
        "\\resizebox{\\linewidth}{!}{%" if fit else "",
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    lines += [" & ".join(r) + " \\\\" if r != ["MIDRULE"] else "\\midrule" for r in rows]
    lines += [
        "\\bottomrule",
        "\\end{tabular}" + ("}" if fit else ""),
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\end{{{env}}}",
        "",
    ]
    return "\n".join(lines)


def data_table(m: dict) -> str:
    """Split statistics."""
    rows = []
    for split, name in (
        ("fit", "Train (fit)"),
        ("val", "Validation"),
        ("test", "Test (official dev)"),
    ):
        s = m["data"]["splits"][split]
        lab = s["claim_labels"]
        multi = sum(v for k, v in s["rationale_size"].items() if int(k) > 1)
        rows.append(
            [
                name,
                str(s["n_claims"]),
                str(lab.get("SUPPORT", 0)),
                str(lab.get("CONTRADICT", 0)),
                str(lab.get("NEI", 0)),
                str(sum(s["evidence_pairs"].values())),
                str(multi),
            ]
        )
    return _table(
        "lrrrrrr",
        ["Split", "Claims", "SUP", "CON", "NEI", "Evid.\\ pairs", "Multi-sent.\\ rat."],
        rows,
        f"SciFact splits used in this work; corpus of {m['data']['n_documents']} abstracts "
        f"({m['data']['mean_sentences_per_doc']} sentences on average).",
        "tab:data",
    )


def main_table(m: dict) -> str:
    """Baselines vs advanced system with 95\\% bootstrap CIs."""
    n_test, n_boot = m["protocol"]["n_test_claims"], m["protocol"]["bootstrap_resamples"]
    rows = []
    for key, name in MAIN:
        s = m["systems"][key]
        rows.append([name] + [pct(s["test"][c]) for c, _ in HEADLINE_COLS])
        rows.append(
            ["\\quad\\scriptsize 95\\% CI"]
            + [
                f"\\scriptsize[{pct(s['test_ci95'][c][0])}, {pct(s['test_ci95'][c][1])}]"
                for c, _ in HEADLINE_COLS
            ]
        )
    return _table(
        "l" + "r" * len(HEADLINE_COLS),
        ["System"] + [h for _, h in HEADLINE_COLS],
        rows,
        f"Test results (x100, official SciFact dev split, {n_test} claims). F1 scores follow the "
        "official abstract- and sentence-level definitions; brackets give 95\\% bootstrap "
        f"confidence intervals ({n_boot} claim resamples).",
        "tab:main",
        star=True,
        fit=True,
    )


def ablation_table(m: dict) -> str:
    """One-component-removed ablations with differences and Holm-adjusted bootstrap p-values."""
    cols = ("abstract_label_f1", "abstract_rationalized_f1", "sentence_label_f1", "claim_macro_f1")
    adv = m["systems"]["advanced"]["test"]
    rows = [["Advanced (full)"] + [pct(adv[c]) for c in cols]]
    for key, name in ABLATIONS:
        s, sig = m["systems"][key]["test"], m["significance"][key]["bootstrap"]
        cells = []
        for c in cols:
            diff = s[c] - adv[c]
            mark = "$^{*}$" if sig[c]["p_holm"] < 0.05 else ""
            cells.append(f"{pct(s[c])} ({100 * diff:+.1f}){mark}")
        rows.append([name] + cells)
    return _table(
        "lrrrr",
        ["Variant", "Abs.\\ label F1", "Abs.\\ rat.\\ F1", "Sent.\\ sel.+lab.\\ F1", "Claim m-F1"],
        rows,
        "Ablations on test (x100). Each row changes one component of the advanced system; "
        "decision thresholds are re-tuned on validation for every variant. Parentheses: difference "
        "to the full system; $^{*}$: paired bootstrap $p<0.05$ after Holm correction.",
        "tab:ablation",
        star=True,
    )


def significance_table(m: dict) -> str:
    """Advanced vs each baseline: bootstrap differences and McNemar tests."""
    rows = []
    for key, name in MAIN[:2]:
        sig = m["significance"][key]
        for metric, label in (
            ("abstract_label_f1", "Abs.\\ label F1"),
            ("claim_macro_f1", "Claim m-F1"),
            ("fever_score", "FEVER"),
        ):
            b = sig["bootstrap"][metric]
            rows.append(
                [
                    name if metric == "abstract_label_f1" else "",
                    label,
                    f"{100 * b['diff']:+.1f}",
                    f"[{100 * b['ci_low']:+.1f}, {100 * b['ci_high']:+.1f}]",
                    fmt_p(b["p_value"]),
                    fmt_p(b["p_holm"]),
                ]
            )
        mc = sig["mcnemar_claim_label"]
        rows.append(
            [
                "",
                "McNemar (claim label)",
                f"{mc['a_only']} vs {mc['b_only']}",
                "",
                fmt_p(mc["p_value"]),
                "",
            ]
        )
    return _table(
        "llrrrr",
        ["Advanced vs", "Metric", "$\\Delta$", "95\\% CI", "$p$", "$p_{\\text{Holm}}$"],
        rows,
        "Significance of the advanced system over the baselines on test. $\\Delta$ = advanced "
        "$-$ baseline (x100); McNemar reports claims only the advanced system / only the baseline "
        "labels correctly.",
        "tab:significance",
    )


def retrieval_table(m: dict) -> str:
    """Abstract retrieval quality on test."""
    s = m["systems"]
    variants = (
        ("BM25", s["ablation_bm25_only"]["retrieval_first_stage"]),
        ("Dense (BGE-small)", s["ablation_dense_only"]["retrieval_first_stage"]),
        ("Hybrid", s["advanced"]["retrieval_first_stage"]),
        ("Hybrid + rerank", s["advanced"]["retrieval_final"]),
    )
    cols = ("recall@1", "recall@3", "recall@10", "hit@3", "ndcg@10", "mrr")
    rows = [[name] + [pct(v[c]) for c in cols] for name, v in variants]
    rs = m["retrieval_significance"]
    labels = m["data"]["splits"]["test"]["claim_labels"]
    n_with_evidence = labels.get("SUPPORT", 0) + labels.get("CONTRADICT", 0)
    note = "; ".join(
        f"{label}: $\\Delta$nDCG@10 {100 * rs[k]['ndcg@10']['diff']:+.1f} "
        f"({p_text(rs[k]['ndcg@10']['p_value'])})"
        for k, label in (
            ("hybrid_vs_bm25_first_stage", "hybrid vs BM25"),
            ("hybrid_vs_dense_first_stage", "hybrid vs dense"),
            ("reranked_vs_first_stage", "rerank vs hybrid"),
        )
    )
    return _table(
        "lrrrrrr",
        ["Retriever", "R@1", "R@3", "R@10", "Hit@3", "nDCG@10", "MRR"],
        rows,
        f"Abstract retrieval on the {n_with_evidence} test claims that have gold evidence "
        f"(x100). Paired bootstrap: {note}.",
        "tab:retrieval",
    )


def tuning_table(m: dict) -> str:
    """Hyper-parameters selected on the validation split."""
    t, train = m["tuning"], m["training"]
    best_h, best_r = t["hybrid"]["best"], t["reranker"]["best"]
    sweep = train["verifier_sweep"]["best"]
    adv = m["systems"]["advanced"]["decision"]
    rows = [
        [
            "BM25",
            "$k_1 \\in \\{0.6..2.0\\}$, $b \\in \\{0.3..0.9\\}$",
            f"$k_1={t['bm25']['best']['k1']}$, $b={t['bm25']['best']['b']}$",
            pct(t["bm25"]["best"]["ndcg@10"]),
        ],
        [
            "Hybrid fusion",
            "linear $\\alpha \\in \\{0,0.1..1\\}$, RRF $k \\in \\{10,30,60\\}$",
            f"{best_h['fusion']}, $\\alpha={best_h['alpha']}$"
            if best_h["fusion"] == "linear"
            else f"RRF, $k={best_h['rrf_k']}$",
            pct(best_h["ndcg@10"]),
        ],
        [
            "Reranking",
            "depth $\\in \\{10,20,50\\}$, weight $\\in \\{0..1\\}$",
            f"depth {best_r['depth']}, weight {best_r['weight']}",
            pct(best_r["ndcg@10"]),
        ],
    ]
    for method, name in (
        ("trained", "Rationale thr.\\ (trained)"),
        ("zero_shot", "Rationale thr.\\ (zero-shot)"),
        ("tfidf", "Rationale thr.\\ (TF-IDF)"),
    ):
        b = t["rationale"][method]["best"]
        rows.append([name, "11 values in $[0.01, 0.9]$", f"{b['threshold']}", pct(b["f1"])])
    best_run = max(train["verifier_sweep"]["runs"], key=lambda r: r["val_score"])
    rows += [
        [
            "Verifier",
            "backbone $\\in$ \\{xsmall, small\\}, lr $\\in \\{1,2,3\\}\\cdot10^{-5}$",
            f"{tex(sweep['model'].split('/')[-1])}, lr {sweep['learning_rate']:g}",
            pct(best_run["val_score"]),
        ],
        [
            "TF-IDF LR",
            "$C \\in \\{0.001..10\\}$",
            f"$C={train['tfidf_verifier']['best']['C']}$",
            pct(train["tfidf_verifier"]["best"]["val_macro_f1"]),
        ],
        [
            "Decision (advanced)",
            "abstracts $\\in \\{1,2,3,5\\}$, thr.\\ $\\in \\{0.3..0.9\\}$, 3 aggregators",
            f"{adv['docs_per_claim']} abstr., thr.\\ {adv['doc_threshold']}, {adv['method']}",
            pct(m["systems"]["advanced"]["val"]["abstract_label_f1"]),
        ],
    ]
    return _table(
        "llll",
        ["Component", "Grid", "Selected", "Val score"],
        rows,
        "Hyper-parameters selected on the validation split (never on test). Val score: nDCG@10 for "
        "retrieval, sentence F1 for rationale thresholds, pair macro-F1 for verifiers, abstract "
        "label-only F1 for the decision rule (x100).",
        "tab:tuning",
        star=True,
        fit=True,
    )


def sweep_table(m: dict) -> str:
    """Verifier backbone / learning-rate runs."""
    rows = []
    for r in m["training"]["verifier_sweep"]["runs"]:
        rows.append(
            [
                tex(r["init"].split("/")[-1]),
                f"{r['learning_rate']:g}",
                f"{r['trainable_parameters'] / 1e6:.1f}M",
                pct(r["val_score"]),
                str(r["best_epoch"]),
                f"{r['train_seconds'] / 60:.1f}",
            ]
        )
    seeds = m["training"]["verifier"]
    caption = (
        f"Verifier fine-tuning runs (validation pairs, seed {seeds['seeds'][0]['seed']}). "
        "The selected setting was re-trained with "
        f"{len(seeds['seeds'])} seeds: val macro-F1 {pct(seeds['val_score_mean'])} $\\pm$ "
        f"{pct(seeds['val_score_std'])}."
    )
    return _table(
        "lrrrrr",
        ["Backbone", "LR", "Trainable", "Val m-F1", "Best ep.", "Minutes"],
        rows,
        caption,
        "tab:sweep",
    )


def oracle_seed_table(m: dict) -> str:
    """Oracle settings and seed variance."""
    o, sv = m["oracle"], m["seed_variance"]
    adv = m["systems"]["advanced"]["test"]
    rows = [
        [
            "Full pipeline (retrieved abstracts)",
            pct(adv["abstract_label_f1"]),
            pct(adv["sentence_label_f1"]),
            pct(adv["claim_macro_f1"]),
        ],
        [
            "Oracle abstracts (cited + gold)",
            pct(o["abstracts_advanced"]["abstract_label_f1"]),
            pct(o["abstracts_advanced"]["sentence_label_f1"]),
            pct(o["abstracts_advanced"]["claim_macro_f1"]),
        ],
        [
            f"Seeds ({len(sv['per_seed'])}) mean $\\pm$ std",
            f"{pct(sv['mean']['abstract_label_f1'])} $\\pm$ {pct(sv['std']['abstract_label_f1'])}",
            f"{pct(sv['mean']['sentence_label_f1'])} $\\pm$ {pct(sv['std']['sentence_label_f1'])}",
            f"{pct(sv['mean']['claim_macro_f1'])} $\\pm$ {pct(sv['std']['claim_macro_f1'])}",
        ],
        ["MIDRULE"],
    ]
    for key, name in (
        ("fine_tuned_nli", "Gold rationale: fine-tuned NLI"),
        ("zero_shot_nli", "Gold rationale: zero-shot NLI"),
        ("tfidf_logreg", "Gold rationale: TF-IDF LR"),
    ):
        r = o["rationale"][key]
        rows.append(
            [
                name,
                f"acc.\\ {pct(r['accuracy_support_vs_contradict'])}",
                f"3-way {pct(r['accuracy_3way'])}",
                f"n={r['n_pairs']}",
            ]
        )
    return _table(
        "lrrr",
        ["Setting", "Abs.\\ label F1", "Sent.\\ sel.+lab.\\ F1", "Claim m-F1"],
        rows,
        "Oracle analyses and seed variance on test (x100). Bottom: label accuracy on gold "
        "(claim, abstract) pairs when the gold rationale is given (SUPPORT vs CONTRADICT, and "
        "3-way including NEI).",
        "tab:oracle",
    )


def latency_table(m: dict) -> str:
    """Per-stage single-claim latency and model sizes."""
    lat = m.get("latency", {})
    devices = list(lat)
    stages = ("retrieval", "rerank", "rationale", "verification", "aggregation", "total")
    rows = [
        [s]
        + [
            f"{lat[d]['stages_ms'][s]['mean']:.1f} ({lat[d]['stages_ms'][s]['p95']:.1f})"
            for d in devices
        ]
        for s in stages
    ]
    comps = lat[devices[0]]["components"] if devices else {}
    rows.append(["MIDRULE"])
    for stage, info in comps.items():
        params = f"{info['parameters'] / 1e6:.1f}M" if info["parameters"] else "--"
        rows.append(
            [f"{stage}: {tex(info['backend'].split('/')[-1])}", f"{params}, {info['size_mb']} MB"]
            + [""] * (len(devices) - 1)
        )
    n = lat[devices[0]]["n_claims"] if devices else 0
    return _table(
        "l" + "r" * max(len(devices), 1),
        ["Stage"] + [f"{d.upper()} ms" for d in devices],
        rows,
        f"Single-claim latency of the advanced system (mean, p95 in parentheses; {n} test claims "
        "after 3 warm-up claims) and model sizes (parameters, fp32 weights).",
        "tab:latency",
    )


def error_tables(e: dict) -> tuple[str, str, str]:
    """Error categories, tag associations and qualitative examples."""
    cat_rows = [
        [
            tex(display_name(c)),
            str(v["count"]),
            f"{100 * v['share']:.1f}\\%",
            tex(v["description"]),
        ]
        for c, v in e["categories"].items()
    ]
    cat_rows.append(
        [
            "\\textbf{total}",
            f"\\textbf{{{e['n_errors']}}}",
            "100\\%",
            f"{e['n_claims_with_error']} claims involved",
        ]
    )
    categories = _table(
        "lrrp{6.2cm}",
        ["Category", "n", "Share", "Definition (first failing stage)"],
        cat_rows,
        f"Error taxonomy of the advanced system on test (unit: claim--abstract pair, "
        f"{e['verified_docs_per_claim']} abstract(s) verified per claim).",
        "tab:errors",
        star=True,
    )
    tag_rows = []
    for tag, v in e["tag_association_gold_pairs"].items():
        tag_rows.append(
            [
                tex(display_name(tag)),
                str(v["n_pairs"]),
                f"{100 * v['miss_rate_with']:.1f}",
                f"{100 * v['miss_rate_without']:.1f}",
                f"{v['odds_ratio']:.2f}",
                fmt_p(v["p_value"]),
            ]
        )
    tags = _table(
        "lrrrrr",
        ["Phenomenon", "Gold pairs", "Miss \\% with", "Miss \\% without", "OR", "$p$"],
        tag_rows,
        "Association between claim/evidence phenomena and missed gold pairs on test "
        "(two-sided Fisher exact test; uncorrected $p$-values).",
        "tab:tags",
    )
    ex_rows = []
    for cat in CATEGORIES:  # pipeline order, one example per category
        for item in e["examples"].get(cat, [])[:1]:
            evidence = item["gold_text"] or item["selected_text"]
            evidence = clip_words(evidence, 160)
            ex_rows.append(
                [
                    tex(display_name(cat)),
                    tex(item["claim"]),
                    f"{_SHORT_LABEL[item['gold_label']]} / {_SHORT_LABEL[item['pred_label']]}",
                    tex(evidence),
                ]
            )
    examples = _table(
        "".join(
            f">{{\\raggedright\\arraybackslash}}p{{{w}}}"
            for w in ("1.7cm", "4.8cm", "1.4cm", "6.4cm")
        ),
        [
            "Category",
            "Claim",
            "Gold / pred",
            "Evidence (gold rationale, or selected sentences for false positives)",
        ],
        ex_rows,
        "Representative errors, one per category (n.v.: abstract not verified).",
        "tab:examples",
        size="\\scriptsize\\hyphenpenalty=10000\\exhyphenpenalty=10000",  # no split words
        star=True,
    )
    return categories, tags, examples


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Render report tables and figures")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--out", type=Path, default=Path("report"))
    parser.add_argument(
        "--readme",
        type=Path,
        default=Path("README.md"),
        help="README whose marked result blocks are regenerated",
    )
    args = parser.parse_args(argv)
    art = load_config(args.config).paths.artifacts_dir
    metrics = json.loads((art / "metrics.json").read_text(encoding="utf-8"))
    errors = json.loads((art / "error_analysis.json").read_text(encoding="utf-8"))
    tables_dir = args.out / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    cats, tags, examples = error_tables(errors)
    tables = {
        "data": data_table(metrics),
        "main": main_table(metrics),
        "ablation": ablation_table(metrics),
        "significance": significance_table(metrics),
        "retrieval": retrieval_table(metrics),
        "tuning": tuning_table(metrics),
        "sweep": sweep_table(metrics),
        "oracle": oracle_seed_table(metrics),
        "latency": latency_table(metrics),
        "errors": cats,
        "error_tags": tags,
        "error_examples": examples,
    }
    for name, body in tables.items():
        (tables_dir / f"{name}.tex").write_text(body, encoding="utf-8")
    figures = render_all(metrics, errors, args.out / "figures")
    if args.readme.exists():
        update_readme(args.readme, render_sections(metrics, errors))
    print(f"wrote {len(tables)} tables and {len(figures)} figures; updated {args.readme}")


if __name__ == "__main__":
    main()

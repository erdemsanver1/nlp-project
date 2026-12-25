"""Report figures rendered from ``artifacts/metrics.json`` and ``artifacts/error_analysis.json``.

Colours are the first slots of a colour-vision-deficiency validated categorical
palette, always assigned in the same order; every multi-series chart has a
legend, and no chart uses a second y-axis.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.error_analysis import display_name  # noqa: E402

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQUENTIAL = "Blues"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def retrieval_recall(metrics: dict, out: Path) -> None:
    """Recall@k on test for BM25, dense, hybrid and hybrid + reranking."""
    systems = metrics["systems"]
    series = [
        ("BM25", systems["ablation_bm25_only"]["retrieval_first_stage"]),
        ("Dense (BGE-small)", systems["ablation_dense_only"]["retrieval_first_stage"]),
        ("Hybrid", systems["advanced"]["retrieval_first_stage"]),
        ("Hybrid + rerank", systems["advanced"]["retrieval_final"]),
    ]
    ks = [1, 3, 5, 10, 20]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for color, (name, m) in zip(SERIES, series, strict=True):
        values = [m[f"recall@{k}"] for k in ks]
        ax.plot(ks, values, marker="o", color=color, label=name)
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("k (abstracts)")
    ax.set_ylabel("Recall@k (test)")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(out)
    plt.close(fig)


def tuning_curves(metrics: dict, out: Path) -> None:
    """Validation curves: fusion weight (left) and verdict threshold per depth (right)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.4))
    rows = [r for r in metrics["tuning"]["hybrid"]["grid"] if r["fusion"] == "linear"]
    alphas = [r["alpha"] for r in rows]
    left.plot(alphas, [r["ndcg@10"] for r in rows], marker="o", color=SERIES[0])
    best = metrics["tuning"]["hybrid"]["best"]
    left.annotate(
        f"selected: {best['fusion']}"
        + (f", alpha={best['alpha']}" if best["fusion"] == "linear" else ""),
        xy=(0.02, 0.95),
        xycoords="axes fraction",
        va="top",
        color=MUTED,
    )
    left.set_xlabel("alpha (weight of dense score)")
    left.set_ylabel("nDCG@10 (val)")
    left.set_title("Hybrid fusion weight")
    grid = metrics["systems"]["advanced"]["decision_grid"]["depth_grid"]
    for color, k in zip(SERIES, sorted({r["docs_per_claim"] for r in grid}), strict=False):
        pts = sorted(
            (r["doc_threshold"], r["abstract_label_f1"]) for r in grid if r["docs_per_claim"] == k
        )
        right.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            marker="o",
            color=color,
            label=f"{k} abstract(s)",
        )
    right.set_xlabel("verdict threshold")
    right.set_ylabel("abstract label-only F1 (val)")
    right.set_title("Verified abstracts per claim")
    right.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def error_categories(errors: dict, out: Path) -> None:
    """Horizontal bars of the error categories (single series, sorted)."""
    cats = sorted(
        ((c, v["count"]) for c, v in errors["categories"].items() if v["count"]), key=lambda x: x[1]
    )
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    bars = ax.barh(
        [display_name(c) for c, _ in cats], [n for _, n in cats], color=SERIES[0], height=0.6
    )
    for bar, (_, n) in zip(bars, cats, strict=True):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            str(n),
            va="center",
            color=TEXT,
        )
    ax.set_xlabel(f"errors (n = {errors['n_errors']} claim-abstract pairs)")
    ax.grid(axis="y", visible=False)
    fig.savefig(out)
    plt.close(fig)


def confusion(metrics: dict, out: Path) -> None:
    """Claim-level confusion matrix of the advanced system on test."""
    matrix = np.array(metrics["systems"]["advanced"]["confusion_matrix"])
    labels = ["SUPPORT", "CONTRADICT", "NEI"]
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    ax.imshow(matrix, cmap=SEQUENTIAL)
    for i in range(3):
        for j in range(3):
            color = "white" if matrix[i, j] > matrix.max() / 2 else TEXT
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)
    ax.set_xticks(range(3), labels, rotation=20)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.grid(False)
    fig.savefig(out)
    plt.close(fig)


def training_curves(metrics: dict, out: Path) -> None:
    """Validation macro-F1 per epoch of every verifier sweep run."""
    runs = metrics["training"]["verifier_sweep"]["runs"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for color, run in zip(SERIES, runs, strict=False):
        name = run["init"].split("-")[-1]
        epochs = [h["epoch"] for h in run["history"]]
        ax.plot(
            epochs,
            [h["macro_f1"] for h in run["history"]],
            marker="o",
            color=color,
            label=f"{name}, lr={run['learning_rate']:g}",
        )
    ax.set_xticks(sorted({h["epoch"] for r in runs for h in r["history"]}))
    ax.set_xlabel("epoch")
    ax.set_ylabel("macro-F1 (val pairs)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(out)
    plt.close(fig)


def render_all(metrics: dict, errors: dict, out_dir: Path) -> list[Path]:
    """Render every figure into ``out_dir``; returns the written paths."""
    _style()
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = {
        "retrieval_recall.pdf": lambda p: retrieval_recall(metrics, p),
        "tuning_curves.pdf": lambda p: tuning_curves(metrics, p),
        "error_categories.pdf": lambda p: error_categories(errors, p),
        "confusion.pdf": lambda p: confusion(metrics, p),
        "training_curves.pdf": lambda p: training_curves(metrics, p),
    }
    written = []
    for name, job in jobs.items():
        job(out_dir / name)
        written.append(out_dir / name)
    return written

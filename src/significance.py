"""Statistical significance: paired bootstrap, bootstrap confidence intervals, McNemar, Holm.

The paired bootstrap resamples *claims* with replacement (the same resampled
claims for both systems), recomputes each metric from the per-claim count
table, and reports the 95% percentile interval of the difference together with
a two-sided p-value ``2 * min(P(d* <= 0), P(d* >= 0))``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest

from src.evaluation import HEADLINE, metrics_from_table


def _resample(n: int, n_resamples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))


def bootstrap_ci(
    table: dict[str, np.ndarray],
    metrics: Sequence[str] = HEADLINE,
    n_resamples: int = 5000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap confidence interval for each metric of one system."""
    samples = metrics_from_table(table, _resample(len(table["claim_gold"]), n_resamples, seed))
    alpha = (1 - level) / 2
    return {
        m: (
            round(float(np.quantile(samples[m], alpha)), 4),
            round(float(np.quantile(samples[m], 1 - alpha)), 4),
        )
        for m in metrics
    }


def paired_bootstrap(
    table_a: dict[str, np.ndarray],
    table_b: dict[str, np.ndarray],
    metrics: Sequence[str] = HEADLINE,
    n_resamples: int = 5000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Compare system A against system B on the same claims (difference = A - B).

    Raises:
        ValueError: if the two tables do not cover the same claims in the same order.
    """
    if not np.array_equal(table_a["claim_gold"], table_b["claim_gold"]):
        raise ValueError("paired bootstrap requires predictions on the same claims")
    idx = _resample(len(table_a["claim_gold"]), n_resamples, seed)
    point_a, point_b = metrics_from_table(table_a), metrics_from_table(table_b)
    boot_a, boot_b = metrics_from_table(table_a, idx), metrics_from_table(table_b, idx)
    out = {}
    for m in metrics:
        diffs = boot_a[m] - boot_b[m]
        p_value = min(1.0, 2 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean())))
        out[m] = {
            "a": round(float(point_a[m]), 4),
            "b": round(float(point_b[m]), 4),
            "diff": round(float(point_a[m] - point_b[m]), 4),
            "ci_low": round(float(np.quantile(diffs, 0.025)), 4),
            "ci_high": round(float(np.quantile(diffs, 0.975)), 4),
            "p_value": round(p_value, 4),
        }
    return out


def paired_bootstrap_mean(
    a: np.ndarray, b: np.ndarray, n_resamples: int = 5000, seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap for a per-claim score whose aggregate is the mean (e.g. recall@k)."""
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same shape")
    idx = _resample(len(a), n_resamples, seed)
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return {
        "a": round(float(a.mean()), 4),
        "b": round(float(b.mean()), 4),
        "diff": round(float(a.mean() - b.mean()), 4),
        "ci_low": round(float(np.quantile(diffs, 0.025)), 4),
        "ci_high": round(float(np.quantile(diffs, 0.975)), 4),
        "p_value": round(
            min(1.0, 2 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))), 4
        ),
    }


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact (binomial) McNemar test on paired per-claim correctness.

    Returns the discordant counts ``a_only`` (A right, B wrong) and ``b_only``
    and the two-sided p-value.
    """
    a, b = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same shape")
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    p_value = 1.0 if a_only + b_only == 0 else float(binomtest(a_only, a_only + b_only, 0.5).pvalue)
    return {"a_only": a_only, "b_only": b_only, "p_value": round(p_value, 6)}


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return [round(float(x), 6) for x in adjusted]

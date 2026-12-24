"""Run every experiment and write ``artifacts/metrics.json``.

1. Tune retrieval, reranking, rationale thresholds and decision rules on ``val``.
2. Evaluate two baselines, the advanced system and its ablations once on ``test``.
3. Paired bootstrap + McNemar tests (advanced vs every other system, Holm-adjusted).
4. Oracle-abstract and oracle-rationale analyses, verifier seed variance, latency.

Usage::

    python -m src.experiments --config configs/config.yaml [--skip-latency]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from models.utils import get_logger, resolve_device, set_seed
from src.benchmark import benchmark_latency, environment, model_inventory
from src.components import ComponentFactory, factory_from_config
from src.config import AggregationConfig, ExperimentConfig, load_config
from src.evaluation import (
    HEADLINE,
    confusion_matrix,
    per_claim_table,
    retrieval_metrics,
    retrieval_table,
    summarize,
)
from src.inference import ClaimPrediction, FactVerificationPipeline, build_pipeline, relabel
from src.preprocessing import Claim, SciFactData, load_processed
from src.significance import (
    bootstrap_ci,
    holm,
    mcnemar_exact,
    paired_bootstrap,
    paired_bootstrap_mean,
)
from src.tuning import (
    evaluate_predictions,
    oracle_rationale_accuracy,
    tune_bm25,
    tune_decision,
    tune_hybrid,
    tune_rationale_threshold,
    tune_reranker,
)

LOGGER = get_logger(__name__)
MAX_DOCS = 5
MAIN_SYSTEMS = ("lexical_baseline", "zeroshot_nli_baseline", "advanced")
ABLATIONS: dict[str, dict[str, object]] = {
    "ablation_bm25_only": {"retrieval.method": "bm25"},
    "ablation_dense_only": {"retrieval.method": "dense"},
    "ablation_no_reranker": {"reranker.enabled": False},
    "ablation_zero_shot_rationale": {"rationale.method": "zero_shot"},
    "ablation_no_rationale_selection": {"rationale.method": "all"},
    "ablation_zero_shot_verifier": {"verifier.finetuned_dir": None},
}


def _clean(value: object) -> object:
    """Replace NaN/inf (not valid JSON) with None, recursively."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def save_predictions(path: Path, preds: Sequence[ClaimPrediction], claims: Sequence[Claim]) -> None:
    """Write predictions as JSON lines, one claim per line, with the gold label."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for pred, claim in zip(preds, claims, strict=True):
            record = {"id": claim.id, "gold_label": claim.label, **pred.to_dict()}
            handle.write(json.dumps(_clean(record)) + "\n")


class OracleRetriever:
    """Returns exactly the given abstracts for each claim (all others are excluded)."""

    def __init__(self, oracle: dict[str, list[int]], n_docs: int) -> None:
        self.oracle, self.n_docs = oracle, n_docs

    def score_batch(self, queries: Sequence[str]) -> dict[str, np.ndarray]:
        """Score 1 - 0.01 * position for oracle abstracts, -inf elsewhere."""
        scores = np.full((len(queries), self.n_docs), -np.inf)
        for q, query in enumerate(queries):
            for pos, idx in enumerate(self.oracle.get(query, [])):
                scores[q, idx] = 1.0 - 0.01 * pos
        return {"first_stage": scores}


class ExperimentRunner:
    """Holds shared data and models; evaluates one configured system at a time."""

    def __init__(
        self, cfg: ExperimentConfig, data: SciFactData, factory: ComponentFactory, out_dir: Path
    ) -> None:
        self.cfg, self.data, self.factory, self.out_dir = cfg, data, factory, out_dir
        self.tables: dict[str, dict[str, np.ndarray]] = {}
        self.rankings: dict[str, dict[str, list[list[int]]]] = {}

    def evaluate(
        self,
        name: str,
        cfg: ExperimentConfig,
        pipeline: FactVerificationPipeline | None = None,
        save: bool = False,
    ) -> dict:
        """Tune the decision rule on val, then evaluate once on test."""
        start = time.perf_counter()
        pipeline = pipeline or build_pipeline(
            cfg.with_overrides({"aggregation.docs_per_claim": MAX_DOCS}),
            self.data.documents,
            self.factory,
        )
        val_raw = pipeline.predict_many([c.claim for c in self.data.val])
        decision = tune_decision(val_raw, self.data.val, cfg.aggregation)
        agg = AggregationConfig(**decision["best"])
        test_raw = pipeline.predict_many([c.claim for c in self.data.test])
        test = [relabel(p, agg) for p in test_raw]
        table = per_claim_table(
            [p.label for p in test], [p.scifact_output() for p in test], self.data.test
        )
        self.tables[name] = table
        self.rankings[name] = {
            "first_stage": [p.first_stage_ranking for p in test_raw],
            "final": [p.ranking for p in test_raw],
        }
        if save:
            save_predictions(self.out_dir / "predictions" / f"{name}.jsonl", test, self.data.test)
        LOGGER.info("%s: test %s", name, {k: summarize(table)[k] for k in HEADLINE})
        return {
            "components": pipeline.describe(),
            "decision": decision["best"],
            "decision_grid": {k: v for k, v in decision.items() if k != "best"},
            "val": evaluate_predictions([relabel(p, agg) for p in val_raw], self.data.val),
            "test": summarize(table),
            "test_ci95": bootstrap_ci(table),
            "confusion_matrix": confusion_matrix(table),
            "retrieval_first_stage": retrieval_metrics(
                self.rankings[name]["first_stage"], self.data.test
            ),
            "retrieval_final": retrieval_metrics(self.rankings[name]["final"], self.data.test),
            "batched_latency_ms_per_claim": test_raw[0].latency_ms if test_raw else {},
            "runtime_seconds": round(time.perf_counter() - start, 1),
        }

    def significance(self, reference: str = "advanced") -> dict:
        """Advanced vs every other system: paired bootstrap, McNemar and Holm-adjusted p-values."""
        ref = self.tables[reference]
        others = [n for n in self.tables if n != reference and not n.startswith("seed")]
        out = {}
        for name in others:
            correct_ref = ref["claim_gold"] == ref["claim_pred"]
            correct_other = self.tables[name]["claim_gold"] == self.tables[name]["claim_pred"]
            out[name] = {
                "bootstrap": paired_bootstrap(ref, self.tables[name], seed=self.cfg.seed),
                "mcnemar_claim_label": mcnemar_exact(correct_ref, correct_other),
                "mcnemar_fever": mcnemar_exact(ref["fever"] > 0, self.tables[name]["fever"] > 0),
            }
        for metric in HEADLINE:
            adjusted = holm([out[n]["bootstrap"][metric]["p_value"] for n in others])
            for name, p in zip(others, adjusted, strict=True):
                out[name]["bootstrap"][metric]["p_holm"] = p
        return out

    def retrieval_significance(self) -> dict:
        """Hybrid vs BM25/dense first stage and reranked vs first stage (per-claim scores)."""

        def per_claim(name: str, stage: str) -> dict[str, np.ndarray]:
            return retrieval_table(self.rankings[name][stage], self.data.test)

        pairs = {
            "hybrid_vs_bm25_first_stage": (
                ("advanced", "first_stage"),
                ("ablation_bm25_only", "first_stage"),
            ),
            "hybrid_vs_dense_first_stage": (
                ("advanced", "first_stage"),
                ("ablation_dense_only", "first_stage"),
            ),
            "reranked_vs_first_stage": (("advanced", "final"), ("advanced", "first_stage")),
        }
        out = {}
        for label, (a, b) in pairs.items():
            ta, tb = per_claim(*a), per_claim(*b)
            out[label] = {
                m: paired_bootstrap_mean(ta[m], tb[m], seed=self.cfg.seed)
                for m in ("hit@3", "recall@3", "recall@10", "ndcg@10", "mrr")
            }
        return out

    def oracle_abstracts(self, cfg: ExperimentConfig, agg: AggregationConfig) -> dict:
        """Verification-only score when retrieval returns the cited/gold abstracts."""
        index = {d.doc_id: i for i, d in enumerate(self.data.documents)}
        oracle = {
            c.claim: [index[d] for d in dict.fromkeys([*c.cited_doc_ids, *sorted(c.gold_doc_ids)])]
            for c in self.data.test
        }
        pipeline = FactVerificationPipeline(
            self.data.documents,
            OracleRetriever(oracle, len(index)),
            None,
            self.factory.selector(cfg.rationale),
            self.factory.verifier(cfg.verifier),
            agg.model_copy(update={"docs_per_claim": MAX_DOCS}),
            cfg.retrieval.candidates,
        )
        preds = pipeline.predict_many([c.claim for c in self.data.test])
        return evaluate_predictions(preds, self.data.test)


def tune_shared(runner: ExperimentRunner) -> tuple[ExperimentConfig, dict]:
    """Retrieval, reranking and rationale tuning on val; returns the tuned advanced config."""
    cfg, f, val, corpus = runner.cfg, runner.factory, runner.data.val, runner.data.corpus
    bm25 = tune_bm25(f, val, cfg.retrieval)
    cfg = cfg.with_overrides(
        {"retrieval.bm25.k1": bm25["best"]["k1"], "retrieval.bm25.b": bm25["best"]["b"]}
    )
    hybrid = tune_hybrid(f, val, cfg.retrieval)
    cfg = cfg.with_overrides(
        {f"retrieval.hybrid.{k}": hybrid["best"][k] for k in ("fusion", "alpha", "rrf_k")}
    )
    rerank = tune_reranker(f, val, cfg.retrieval, cfg.reranker)
    cfg = cfg.with_overrides(
        {"reranker.depth": rerank["best"]["depth"], "reranker.weight": rerank["best"]["weight"]}
    )
    rationale = {
        m: tune_rationale_threshold(
            f.selector(cfg.rationale.model_copy(update={"method": m})), val, corpus
        )
        for m in ("trained", "zero_shot", "tfidf")
    }
    cfg = cfg.with_overrides(
        {"rationale.threshold": rationale[cfg.rationale.method]["best"]["threshold"]}
    )
    return cfg, {"bm25": bm25, "hybrid": hybrid, "reranker": rerank, "rationale": rationale}


def system_configs(
    cfg: ExperimentConfig, baseline: ExperimentConfig, tuning: dict
) -> dict[str, ExperimentConfig]:
    """All evaluated systems; each differs from the advanced config only where stated."""
    threshold = {m: r["best"]["threshold"] for m, r in tuning["rationale"].items()}
    shared_bm25 = {
        "retrieval.bm25.k1": cfg.retrieval.bm25.k1,
        "retrieval.bm25.b": cfg.retrieval.bm25.b,
        "rationale.threshold": threshold["tfidf"],
    }
    lexical = baseline.with_overrides(shared_bm25)
    systems = {
        "lexical_baseline": lexical,
        "zeroshot_nli_baseline": lexical.with_overrides(
            {
                "verifier.method": "nli",
                "verifier.finetuned_dir": None,
                "verifier.model_name": cfg.verifier.model_name,
                "verifier.max_length": cfg.verifier.max_length,
            }
        ),
        "advanced": cfg,
    }
    for name, overrides in ABLATIONS.items():
        extra = {}
        if overrides.get("rationale.method") in threshold:
            extra["rationale.threshold"] = threshold[overrides["rationale.method"]]
        systems[name] = cfg.with_overrides(overrides | extra)
    return systems


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--baseline-config", default="configs/baseline.yaml")
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--latency-devices", nargs="+", default=["cpu", "auto"])
    args = parser.parse_args(argv)
    cfg, baseline = load_config(args.config), load_config(args.baseline_config)
    set_seed(cfg.seed)
    data = load_processed(cfg.paths.processed_dir)
    device = resolve_device(cfg.device)
    runner = ExperimentRunner(
        cfg, data, factory_from_config(cfg, data.documents, device), cfg.paths.artifacts_dir
    )

    tuned, tuning = tune_shared(runner)
    results: dict[str, object] = {
        "protocol": {
            "tuning_split": "val (20% of official train, grouped by cited abstract)",
            "test_split": "official SciFact dev (official test labels are hidden)",
            "n_val_claims": len(data.val),
            "n_test_claims": len(data.test),
            "seed": cfg.seed,
            "device": device,
            "bootstrap_resamples": 5000,
        },
        "data": json.loads((cfg.paths.processed_dir / "stats.json").read_text(encoding="utf-8")),
        "environment": environment(),
        "tuning": tuning,
        "tuned_config": tuned.model_dump(mode="json"),
        "systems": {},
    }
    for name, sys_cfg in system_configs(tuned, baseline, tuning).items():
        results["systems"][name] = runner.evaluate(name, sys_cfg, save=name in MAIN_SYSTEMS)
    results["significance"] = runner.significance()
    results["retrieval_significance"] = runner.retrieval_significance()

    adv_agg = AggregationConfig(**results["systems"]["advanced"]["decision"])
    results["oracle"] = {
        "abstracts_advanced": runner.oracle_abstracts(tuned, adv_agg),
        "rationale": {
            name: oracle_rationale_accuracy(runner.factory.verifier(vcfg), data.test, data.corpus)
            for name, vcfg in (
                ("fine_tuned_nli", tuned.verifier),
                ("zero_shot_nli", tuned.verifier.model_copy(update={"finetuned_dir": None})),
                ("tfidf_logreg", tuned.verifier.model_copy(update={"method": "tfidf"})),
            )
        },
    }
    seeds = {}
    for seed in tuned.training.verifier.seeds[1:]:
        folder = f"{tuned.verifier.finetuned_dir}_seed{seed}"
        if (tuned.paths.models_dir / folder).exists():
            seeds[f"seed{seed}"] = runner.evaluate(
                f"seed{seed}", tuned.with_overrides({"verifier.finetuned_dir": folder})
            )["test"]
    seeds[f"seed{tuned.training.verifier.seeds[0]}"] = results["systems"]["advanced"]["test"]
    results["seed_variance"] = {
        "per_seed": seeds,
        "mean": {m: round(float(np.mean([s[m] for s in seeds.values()])), 4) for m in HEADLINE},
        "std": {m: round(float(np.std([s[m] for s in seeds.values()])), 4) for m in HEADLINE},
    }
    training_dir = cfg.paths.artifacts_dir / "training"
    results["training"] = {
        p.stem: json.loads(p.read_text()) for p in sorted(training_dir.glob("*.json"))
    }
    results["models_on_disk_mb"] = model_inventory(cfg)
    if not args.skip_latency:
        claims = [c.claim for c in data.test[:33]]
        devices = dict.fromkeys(resolve_device(d) for d in args.latency_devices)
        results["latency"] = {
            d: benchmark_latency(tuned, data.documents, claims, d) for d in devices
        }
    out = cfg.paths.artifacts_dir / "metrics.json"
    out.write_text(json.dumps(_clean(results), indent=2), encoding="utf-8")
    LOGGER.info("wrote %s", out)


if __name__ == "__main__":
    main()

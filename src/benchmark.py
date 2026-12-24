"""Single-claim latency benchmark and model-size inventory of a pipeline configuration.

Usage::

    python -m src.benchmark --config configs/config.yaml --devices cpu mps --n 30
"""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Sequence

import numpy as np
import torch

from models.utils import directory_size_mb, resolve_device, set_seed
from src.components import factory_from_config
from src.config import ExperimentConfig, load_config
from src.inference import STAGES, build_pipeline
from src.preprocessing import Document, load_processed


def benchmark_latency(
    cfg: ExperimentConfig,
    documents: Sequence[Document],
    claims: Sequence[str],
    device: str,
    warmup: int = 3,
) -> dict:
    """Per-stage latency (ms) of one-claim-at-a-time inference on ``device``.

    A fresh factory is used so that no pair-score cache from earlier runs is hit.
    """
    pipeline = build_pipeline(cfg, documents, factory_from_config(cfg, documents, device))
    for claim in claims[:warmup]:
        pipeline.predict(claim)
    runs = [pipeline.predict(c).latency_ms for c in claims[warmup:]]
    stats = {}
    for stage in (*STAGES, "total"):
        values = np.array([r[stage] for r in runs])
        stats[stage] = {
            "mean": round(float(values.mean()), 2),
            "p50": round(float(np.median(values)), 2),
            "p95": round(float(np.quantile(values, 0.95)), 2),
        }
    return {
        "device": device,
        "n_claims": len(runs),
        "torch_threads": torch.get_num_threads(),
        "stages_ms": stats,
        "components": pipeline.describe(),
    }


def model_inventory(cfg: ExperimentConfig) -> dict:
    """On-disk size (MiB) of every trained artifact under ``artifacts/models``."""
    models_dir = cfg.paths.models_dir
    if not models_dir.exists():
        return {}
    return {p.name: round(directory_size_mb(p), 1) for p in sorted(models_dir.iterdir())}


def environment() -> dict[str, str]:
    """Software and hardware context of a measurement."""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point: print the benchmark as JSON."""
    parser = argparse.ArgumentParser(description="Latency benchmark")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--devices", nargs="+", default=["cpu"])
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    data = load_processed(cfg.paths.processed_dir)
    claims = [c.claim for c in data.test[: args.n + 3]]
    out = {
        d: benchmark_latency(cfg, data.documents, claims, resolve_device(d)) for d in args.devices
    }
    print(
        json.dumps(
            {"latency": out, "models": model_inventory(cfg), "environment": environment()}, indent=2
        )
    )


if __name__ == "__main__":
    main()

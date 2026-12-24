"""Pre-download the pretrained Hugging Face models named in a config (used by the Dockerfile).

Models whose fine-tuned replacement already exists under ``artifacts/models`` are
skipped, because the pipeline only falls back to them when the fine-tuned
weights are missing.

Usage::

    python data/scripts/download_models.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def required_models(config_path: Path) -> tuple[str | None, list[str]]:
    """Return (bi-encoder name, cross-encoder names) that inference may need."""
    cfg = load_config(config_path)
    models_dir = ROOT / cfg.paths.models_dir
    cross: list[str] = []
    if cfg.reranker.enabled:
        cross.append(cfg.reranker.model_name)
    trained_selector = (models_dir / cfg.rationale.finetuned_dir).exists()
    if cfg.rationale.method == "zero_shot" or (
        cfg.rationale.method == "trained" and not trained_selector
    ):
        cross.append(cfg.rationale.model_name)
    finetuned = cfg.verifier.finetuned_dir and (models_dir / cfg.verifier.finetuned_dir).exists()
    if cfg.verifier.method == "nli" and not finetuned:
        cross.append(cfg.verifier.model_name)
    dense = cfg.retrieval.dense.model_name if cfg.retrieval.method != "bm25" else None
    return dense, list(dict.fromkeys(cross))


def main(argv: list[str] | None = None) -> None:
    """Download every required model into the Hugging Face cache."""
    parser = argparse.ArgumentParser(description="Pre-download pretrained models")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    args = parser.parse_args(argv)
    dense, cross = required_models(args.config)
    if dense:
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(dense, device="cpu")
        print(f"cached bi-encoder {dense}")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    for name in cross:
        AutoTokenizer.from_pretrained(name)
        AutoModelForSequenceClassification.from_pretrained(name)
        print(f"cached cross-encoder {name}")


if __name__ == "__main__":
    main()

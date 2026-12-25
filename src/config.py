"""Typed experiment configuration loaded from YAML.

Every tunable value of the pipeline lives in a YAML file under ``configs/`` and
is validated here, so that a typo in a key or an out-of-range value fails
loudly at start-up instead of silently changing an experiment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Section(BaseModel):
    """Base class: unknown keys are rejected and sections are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Section):
    """Filesystem locations (relative to the repository root)."""

    raw_dir: Path = Path("data/raw/scifact")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")

    @property
    def models_dir(self) -> Path:
        """Directory holding trained model weights."""
        return self.artifacts_dir / "models"

    @property
    def index_dir(self) -> Path:
        """Directory holding cached dense document embeddings."""
        return self.artifacts_dir / "index"


class DataConfig(_Section):
    """Train/validation split of the official SciFact training claims."""

    val_fraction: float = Field(0.2, gt=0.0, lt=1.0)


class BM25Config(_Section):
    """Okapi BM25 parameters."""

    k1: float = Field(1.2, gt=0.0)
    b: float = Field(0.75, ge=0.0, le=1.0)


class DenseConfig(_Section):
    """Bi-encoder used for dense retrieval."""

    model_name: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    batch_size: int = Field(64, gt=0)
    fallback_dim: int = Field(256, gt=0)


class HybridConfig(_Section):
    """Score fusion between the sparse and dense retrievers."""

    fusion: Literal["linear", "rrf"] = "linear"
    alpha: float = Field(0.5, ge=0.0, le=1.0)
    rrf_k: int = Field(60, gt=0)


class RetrievalConfig(_Section):
    """First-stage abstract retrieval."""

    method: Literal["bm25", "dense", "hybrid"] = "hybrid"
    candidates: int = Field(50, gt=0)
    bm25: BM25Config = BM25Config()
    dense: DenseConfig = DenseConfig()
    hybrid: HybridConfig = HybridConfig()


class RerankerConfig(_Section):
    """Cross-encoder reranking of first-stage candidates."""

    enabled: bool = True
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    depth: int = Field(20, gt=0)
    weight: float = Field(1.0, ge=0.0, le=1.0)
    batch_size: int = Field(64, gt=0)
    max_length: int = Field(512, gt=0)


class RationaleConfig(_Section):
    """Sentence-level rationale (evidence) selection inside an abstract."""

    method: Literal["trained", "zero_shot", "tfidf", "all"] = "trained"
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    finetuned_dir: str = "rationale_selector"
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    # Threshold of each fallback selector, used when it replaces the configured method.
    fallback_thresholds: dict[Literal["zero_shot", "tfidf"], float] = Field(default_factory=dict)
    max_sentences: int = Field(3, gt=0)
    batch_size: int = Field(128, gt=0)
    max_length: int = Field(256, gt=0)


class VerifierConfig(_Section):
    """Claim/evidence label prediction."""

    method: Literal["nli", "tfidf"] = "nli"
    model_name: str = "cross-encoder/nli-deberta-v3-small"
    finetuned_dir: str | None = "verifier"
    max_length: int = Field(384, gt=0)
    batch_size: int = Field(32, gt=0)


class AggregationConfig(_Section):
    """Turning per-abstract verdicts into abstract- and claim-level labels."""

    docs_per_claim: int = Field(3, gt=0)
    doc_threshold: float = Field(0.5, ge=0.0, le=1.0)
    method: Literal["weighted", "max", "top1"] = "weighted"
    temperature: float = Field(1.0, gt=0.0)


class FineTuneConfig(_Section):
    """Hyper-parameters for fine-tuning a transformer pair classifier."""

    learning_rate: float = Field(2e-5, gt=0.0)
    epochs: int = Field(3, gt=0)
    batch_size: int = Field(16, gt=0)
    warmup_ratio: float = Field(0.1, ge=0.0, lt=1.0)
    weight_decay: float = Field(0.01, ge=0.0)
    max_length: int = Field(384, gt=0)
    grad_clip: float = Field(1.0, gt=0.0)
    freeze_embeddings: bool = False
    checkpoint_above_tokens: int | None = Field(None, gt=0)
    lr_grid: tuple[float, ...] = ()
    model_grid: tuple[str, ...] = ()
    seeds: tuple[int, ...] = (42,)


class TfidfConfig(_Section):
    """TF-IDF + logistic regression baseline verifier."""

    C: float = Field(1.0, gt=0.0)
    C_grid: tuple[float, ...] = (0.1, 1.0, 10.0)
    max_features: int = Field(50_000, gt=0)


class TrainingConfig(_Section):
    """Training settings for every learned component."""

    nei_negatives_per_claim: int = Field(2, ge=0)
    verifier: FineTuneConfig = FineTuneConfig()
    rationale: FineTuneConfig = FineTuneConfig(epochs=2, batch_size=32, max_length=256)
    tfidf: TfidfConfig = TfidfConfig()


class ExperimentConfig(_Section):
    """Root configuration object."""

    name: str = "advanced"
    seed: int = 42
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    paths: PathsConfig = PathsConfig()
    data: DataConfig = DataConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    reranker: RerankerConfig = RerankerConfig()
    rationale: RationaleConfig = RationaleConfig()
    verifier: VerifierConfig = VerifierConfig()
    aggregation: AggregationConfig = AggregationConfig()
    training: TrainingConfig = TrainingConfig()

    @model_validator(mode="after")
    def _check_depths(self) -> ExperimentConfig:
        """Every abstract passed to the verifier must have been scored by each earlier stage."""
        depth = self.reranker.depth if self.reranker.enabled else self.retrieval.candidates
        if self.reranker.enabled and depth > self.retrieval.candidates:
            raise ValueError("reranker.depth must not exceed retrieval.candidates")
        if self.aggregation.docs_per_claim > depth:
            raise ValueError("aggregation.docs_per_claim must not exceed the reranking depth")
        return self

    def with_overrides(self, overrides: dict[str, Any]) -> ExperimentConfig:
        """Return a copy with dotted-path overrides applied, e.g. ``{"reranker.enabled": False}``.

        Raises:
            KeyError: if a dotted path does not name an existing field.
        """
        data = self.model_dump()
        for dotted, value in overrides.items():
            node = data
            *parents, leaf = dotted.split(".")
            for key in parents:
                if not isinstance(node.get(key), dict):
                    raise KeyError(f"Unknown config section in override: {dotted!r}")
                node = node[key]
            if leaf not in node:
                raise KeyError(f"Unknown config key in override: {dotted!r}")
            node[leaf] = value
        return ExperimentConfig.model_validate(data)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a YAML configuration file.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        pydantic.ValidationError: if the file contains unknown keys or invalid values.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return ExperimentConfig.model_validate(raw)

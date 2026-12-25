"""Build pipeline components from configuration, with explicit offline fallbacks.

Fallback chain (each step is logged and reported in :attr:`ComponentFactory.info`):

* dense retrieval: pretrained bi-encoder -> LSA encoder fitted on the corpus
* reranker:        pretrained cross-encoder -> disabled
* rationale:       fine-tuned selector -> zero-shot cross-encoder -> TF-IDF cosine
* verifier:        fine-tuned NLI -> zero-shot NLI -> TF-IDF + logistic regression
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from models.advanced import (
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    NLIVerifier,
    PairScorer,
    RationaleSelector,
    SparseRetriever,
)
from models.baseline import BM25Retriever, LsaEncoder, TfidfSentenceScorer, TfidfVerifier
from models.utils import LOAD_ERRORS, directory_size_mb, get_logger, load_with_fallback, sigmoid
from src.config import (
    BM25Config,
    DenseConfig,
    ExperimentConfig,
    RationaleConfig,
    RerankerConfig,
    RetrievalConfig,
    VerifierConfig,
)
from src.preprocessing import Document

LOGGER = get_logger(__name__)
TFIDF_VERIFIER_FILE = "tfidf_verifier.joblib"


def _selector_threshold(cfg: RationaleConfig, kind: str) -> float:
    """Threshold for selector ``kind``: its own tuned value when it is a fallback."""
    if kind != cfg.method:
        return cfg.fallback_thresholds.get(kind, cfg.threshold)
    return cfg.threshold


def fp32_size_mb(parameters: int) -> float:
    """Memory footprint of ``parameters`` float32 weights in MiB."""
    return round(parameters * 4 / 2**20, 1)


class Retriever(Protocol):
    """First-stage retriever returning named score matrices (``first_stage`` is mandatory)."""

    def score_batch(self, queries: Sequence[str]) -> dict[str, np.ndarray]: ...


class Verifier(Protocol):
    """Maps (claim, evidence) pairs to probabilities over (SUPPORT, CONTRADICT, NEI)."""

    def predict_proba(self, claims: Sequence[str], evidences: Sequence[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class ComponentInfo:
    """What was actually loaded for one pipeline stage (shown in the demo and README)."""

    stage: str
    backend: str
    fallback: bool
    parameters: int | None = None
    size_mb: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Plain-dict view for JSON serialisation."""
        return asdict(self)


class ComponentFactory:
    """Builds and memoises components so that experiments share models and score caches."""

    def __init__(
        self,
        documents: Sequence[Document],
        device: str,
        models_dir: Path,
        index_dir: Path,
        seed: int = 42,
    ) -> None:
        self.documents = list(documents)
        self.doc_texts = [d.text for d in self.documents]
        self.device, self.models_dir, self.index_dir, self.seed = (
            device,
            models_dir,
            index_dir,
            seed,
        )
        self.info: dict[str, ComponentInfo] = {}
        self._memo: dict[tuple, object] = {}

    def _cached(self, key: tuple, build: Callable[[], object]) -> object:
        if key not in self._memo:
            self._memo[key] = build()
        return self._memo[key]

    # ------------------------------------------------------------ retrieval
    def bm25(self, cfg: BM25Config) -> SparseRetriever:
        """BM25 retriever; the tokenised index is built once and shared across parameters."""
        base = self._cached(("bm25-index",), lambda: BM25Retriever().fit(self.doc_texts))
        return self._cached(
            ("bm25", cfg.k1, cfg.b), lambda: SparseRetriever(base.with_params(cfg.k1, cfg.b))
        )

    def dense(self, cfg: DenseConfig) -> DenseRetriever:
        """Dense retriever with the pretrained bi-encoder, or LSA when it cannot be loaded."""
        return self._cached(("dense", cfg.model_name), lambda: self._build_dense(cfg))

    def _build_dense(self, cfg: DenseConfig) -> DenseRetriever:
        def primary() -> tuple[object, str]:
            from sentence_transformers import SentenceTransformer

            return SentenceTransformer(cfg.model_name, device=self.device), cfg.model_name

        def fallback() -> tuple[object, str]:
            return LsaEncoder(cfg.fallback_dim, self.seed).fit(
                self.doc_texts
            ), f"lsa-{cfg.fallback_dim}"

        (encoder, name), used_fallback = load_with_fallback(primary, fallback, "dense encoder")
        prefix = "" if used_fallback else cfg.query_prefix
        retriever = DenseRetriever(encoder, prefix, cfg.batch_size, name=name)
        cache = self.index_dir / f"{name.replace('/', '__')}.npz"
        retriever.index(self.doc_texts, cache_path=cache)
        params = None if used_fallback else sum(p.numel() for p in encoder.parameters())
        size = None if params is None else fp32_size_mb(params)
        self.info["dense"] = ComponentInfo("dense", name, used_fallback, params, size)
        return retriever

    def retriever(self, cfg: RetrievalConfig) -> Retriever:
        """First-stage retriever selected by ``cfg.method``."""
        if cfg.method == "bm25":
            return self.bm25(cfg.bm25)
        if cfg.method == "dense":
            return self.dense(cfg.dense)
        h = cfg.hybrid
        return HybridRetriever(
            self.bm25(cfg.bm25), self.dense(cfg.dense), h.fusion, h.alpha, h.rrf_k
        )

    # ------------------------------------------------------------ cross-encoders
    def scorer(self, name_or_path: str | Path, max_length: int, batch_size: int) -> PairScorer:
        """Memoised :class:`PairScorer`; raises the loader's error if unavailable."""
        key = ("scorer", str(name_or_path), max_length)
        return self._cached(
            key,
            lambda: PairScorer.from_pretrained(name_or_path, self.device, max_length, batch_size),
        )

    def _record(self, stage: str, backend: str, fallback: bool, scorer: PairScorer) -> None:
        params = scorer.num_parameters
        self.info[stage] = ComponentInfo(stage, backend, fallback, params, fp32_size_mb(params))

    def reranker(self, cfg: RerankerConfig) -> CrossEncoderReranker | None:
        """Cross-encoder reranker, or ``None`` when disabled or unavailable."""
        if not cfg.enabled:
            self.info.pop("reranker", None)
            return None
        try:
            scorer = self.scorer(cfg.model_name, cfg.max_length, cfg.batch_size)
        except LOAD_ERRORS as exc:
            LOGGER.warning("reranker unavailable (%s); continuing without reranking", exc)
            self.info["reranker"] = ComponentInfo("reranker", "disabled", True)
            return None
        self._record("reranker", cfg.model_name, False, scorer)
        return CrossEncoderReranker(scorer, cfg.depth, cfg.weight)

    def sentence_scorer(self) -> TfidfSentenceScorer:
        """TF-IDF sentence scorer fitted on every corpus sentence."""
        return self._cached(
            ("tfidf-sentences",),
            lambda: TfidfSentenceScorer().fit([s for d in self.documents for s in d.sentences]),
        )

    def selector(self, cfg: RationaleConfig) -> RationaleSelector:
        """Rationale selector for ``cfg.method`` with the documented fallbacks."""
        if cfg.method == "all":
            self.info["rationale"] = ComponentInfo("rationale", "all-sentences", False)
            return RationaleSelector(lambda pairs: np.ones(len(pairs)), 0.0, 10_000, "all")
        if cfg.method in {"trained", "zero_shot"}:
            local = self.models_dir / cfg.finetuned_dir
            candidates = [(local, "trained")] if cfg.method == "trained" else []
            candidates.append((cfg.model_name, "zero_shot"))
            for source, kind in candidates:
                try:
                    scorer = self.scorer(source, cfg.max_length, cfg.batch_size)
                except LOAD_ERRORS as exc:
                    LOGGER.warning("rationale selector %s unavailable (%s)", source, exc)
                    continue
                self._record("rationale", str(source), kind != cfg.method, scorer)
                return RationaleSelector(
                    lambda pairs, s=scorer: sigmoid(s.logits(pairs)[:, 0]),
                    _selector_threshold(cfg, kind),
                    cfg.max_sentences,
                    kind,
                )
        tfidf = self.sentence_scorer()
        self.info["rationale"] = ComponentInfo("rationale", "tfidf-cosine", cfg.method != "tfidf")
        return RationaleSelector(
            tfidf.score_pairs, _selector_threshold(cfg, "tfidf"), cfg.max_sentences, "tfidf"
        )

    def verifier(self, cfg: VerifierConfig) -> Verifier:
        """Verifier for ``cfg.method`` with the documented fallbacks.

        Raises:
            FileNotFoundError: if every option, including the TF-IDF model, is missing.
        """
        if cfg.method == "nli":
            sources = []
            if cfg.finetuned_dir:
                sources.append((self.models_dir / cfg.finetuned_dir, True))
            sources.append((cfg.model_name, False))
            for source, local in sources:
                try:
                    scorer = self.scorer(source, cfg.max_length, cfg.batch_size)
                    verifier = NLIVerifier(scorer)
                except LOAD_ERRORS as exc:
                    LOGGER.warning("NLI verifier %s unavailable (%s)", source, exc)
                    continue
                fallback = bool(cfg.finetuned_dir) and not local
                self._record("verifier", str(source), fallback, scorer)
                return verifier
        path = self.models_dir / TFIDF_VERIFIER_FILE
        if not path.exists():
            raise FileNotFoundError(
                f"No verifier available: {path} is missing. Run `python train.py --config "
                "configs/baseline.yaml` to train the TF-IDF verifier."
            )
        model = TfidfVerifier.load(path)
        self.info["verifier"] = ComponentInfo(
            "verifier",
            "tfidf-logreg",
            cfg.method != "tfidf",
            None,
            round(directory_size_mb(path), 1),
        )
        return model


def factory_from_config(
    cfg: ExperimentConfig, documents: Sequence[Document], device: str
) -> ComponentFactory:
    """Factory rooted at the artifact directories named in ``cfg``."""
    return ComponentFactory(documents, device, cfg.paths.models_dir, cfg.paths.index_dir, cfg.seed)

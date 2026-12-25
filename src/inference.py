"""End-to-end fact verification: retrieve -> rerank -> select rationales -> verify -> aggregate.

Usage::

    python -m src.inference --config configs/config.yaml --claim "Aspirin reduces heart attacks."
    python -m src.inference --config configs/config.yaml --build-index   # warm caches only
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from models.advanced import (
    CrossEncoderReranker,
    EvidenceAggregator,
    RationaleSelector,
    decide_label,
)
from models.utils import resolve_device, set_seed, timed, top_k_indices
from src.components import ComponentFactory, ComponentInfo, Retriever, Verifier, factory_from_config
from src.config import AggregationConfig, ExperimentConfig, load_config
from src.preprocessing import LABELS, Document, Label, load_processed, normalize_text

MIN_CLAIM_CHARS, MAX_CLAIM_CHARS, MIN_CLAIM_WORDS, MAX_BATCH_CLAIMS = 10, 1000, 3, 50
STAGES = ("retrieval", "rerank", "rationale", "verification", "aggregation")


class InvalidClaimError(ValueError):
    """Raised for user input that cannot be verified (empty, too short, not text...)."""


@dataclass(frozen=True)
class DocumentPrediction:
    """Verdict for one retrieved abstract."""

    doc_id: int
    title: str
    rank: int
    label: Label
    probs: dict[str, float]
    rationale: list[int]
    sentence_scores: list[float]
    scores: dict[str, float]


@dataclass(frozen=True)
class ClaimPrediction:
    """Full pipeline output for one claim, including traces used by evaluation and the demo."""

    claim: str
    label: Label
    confidence: float
    probs: dict[str, float]
    documents: list[DocumentPrediction]
    ranking: list[int]
    first_stage_ranking: list[int]
    latency_ms: dict[str, float] = field(default_factory=dict)

    @property
    def evidence_selected(self) -> bool:
        """Whether any verified abstract had a rationale sentence, i.e. the verifier ran.

        Without one the verdict is NEI by construction, so its confidence is not a model score.
        """
        return any(d.rationale for d in self.documents)

    def scifact_output(self) -> dict[int, dict[str, object]]:
        """Abstract-level predictions in the official SciFact format (NEI abstracts omitted)."""
        return {
            d.doc_id: {"label": d.label, "sentences": d.rationale}
            for d in self.documents
            if d.label != "NEI" and d.rationale
        }

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable view."""
        return asdict(self)

    @staticmethod
    def from_dict(raw: dict) -> ClaimPrediction:
        """Inverse of :meth:`to_dict`."""
        docs = [DocumentPrediction(**d) for d in raw["documents"]]
        return ClaimPrediction(**{**raw, "documents": docs})


def _probs_dict(probs: np.ndarray) -> dict[str, float]:
    return {label: round(float(p), 6) for label, p in zip(LABELS, probs, strict=True)}


def relabel(pred: ClaimPrediction, agg: AggregationConfig) -> ClaimPrediction:
    """Re-derive abstract and claim labels from stored probabilities (no model calls).

    Used to tune ``docs_per_claim``, thresholds and aggregation on validation
    predictions computed once with the largest ``docs_per_claim``.
    """
    docs = [
        replace(d, label=decide_label(np.array([d.probs[k] for k in LABELS]), agg.doc_threshold))
        for d in pred.documents[: agg.docs_per_claim]
    ]
    probs = np.array([[d.probs[k] for k in LABELS] for d in docs]).reshape(-1, 3)
    ranks = np.array([d.scores["final"] for d in docs])
    label, claim_probs = EvidenceAggregator(
        agg.method, agg.doc_threshold, agg.temperature
    ).aggregate(probs, ranks)
    confidence = (
        float(1.0 - max(claim_probs[:2]))
        if label == "NEI"
        else float(claim_probs[LABELS.index(label)])
    )
    return replace(
        pred,
        label=label,
        confidence=round(confidence, 6),
        probs=_probs_dict(claim_probs),
        documents=docs,
    )


class FactVerificationPipeline:
    """Two-stage evidence retrieval and claim verification over a fixed abstract corpus."""

    def __init__(
        self,
        documents: Sequence[Document],
        retriever: Retriever,
        reranker: CrossEncoderReranker | None,
        selector: RationaleSelector,
        verifier: Verifier,
        aggregation: AggregationConfig,
        candidates: int,
        info: dict[str, ComponentInfo] | None = None,
    ) -> None:
        self.documents = list(documents)
        self.doc_texts = [d.text for d in self.documents]
        self.retriever, self.reranker, self.selector, self.verifier = (
            retriever,
            reranker,
            selector,
            verifier,
        )
        self.aggregation, self.candidates = aggregation, candidates
        self.info = dict(info or {})

    def predict(self, claim: str) -> ClaimPrediction:
        """Verify a single claim (latencies are for this claim alone)."""
        return self.predict_many([claim])[0]

    def predict_many(self, claims: Sequence[str], batch_size: int = 64) -> list[ClaimPrediction]:
        """Verify many claims; each stage is batched across claims for throughput."""
        out: list[ClaimPrediction] = []
        for start in range(0, len(claims), batch_size):
            out.extend(self._predict_batch(list(claims[start : start + batch_size])))
        return out

    def _predict_batch(self, claims: list[str]) -> list[ClaimPrediction]:
        lat: dict[str, float] = {}
        with timed(lat, "retrieval"):
            comps = self.retriever.score_batch(claims)
            first = comps["first_stage"]
            # A retriever may exclude abstracts by giving them a non-finite score.
            cands = [
                [
                    (int(i), float(row[i]))
                    for i in top_k_indices(row, self.candidates)
                    if np.isfinite(row[i])
                ]
                for row in first
            ]
        with timed(lat, "rerank"):
            if self.reranker is not None:
                ranked = self.reranker.rerank_many(claims, cands, self.doc_texts)
            else:
                ranked = [[(i, s, float("nan")) for i, s in c] for c in cands]
        top = [r[: self.aggregation.docs_per_claim] for r in ranked]
        items = [
            (c, self.documents[i].sentences)
            for c, r in zip(claims, top, strict=True)
            for i, _, _ in r
        ]
        with timed(lat, "rationale"):
            sentence_scores = self.selector.score_many(items)
            selections = [self.selector.select(s) for s in sentence_scores]
        with timed(lat, "verification"):
            todo = [k for k, sel in enumerate(selections) if sel]
            evidences = [" ".join(items[k][1][j] for j in selections[k]) for k in todo]
            verified = self.verifier.predict_proba([items[k][0] for k in todo], evidences)
            doc_probs = np.tile([0.0, 0.0, 1.0], (len(items), 1))
            if todo:
                doc_probs[todo] = verified
        results, flat = [], 0
        with timed(lat, "aggregation"):
            for q, (claim, ranking) in enumerate(zip(claims, ranked, strict=True)):
                docs = []
                for rank, (idx, final, ce) in enumerate(ranking[: self.aggregation.docs_per_claim]):
                    doc = self.documents[idx]
                    scores = {name: float(m[q, idx]) for name, m in comps.items()}
                    scores.update(final=final, cross_encoder=ce)
                    docs.append(
                        DocumentPrediction(
                            doc.doc_id,
                            doc.title,
                            rank + 1,
                            "NEI",
                            _probs_dict(doc_probs[flat]),
                            selections[flat],
                            [round(float(s), 6) for s in sentence_scores[flat]],
                            scores,
                        )
                    )
                    flat += 1
                pred = ClaimPrediction(
                    claim,
                    "NEI",
                    0.0,
                    {},
                    docs,
                    ranking=[self.documents[i].doc_id for i, _, _ in ranking],
                    first_stage_ranking=[self.documents[i].doc_id for i, _ in cands[q]],
                )
                results.append(relabel(pred, self.aggregation))
        per_claim = {stage: round(lat.get(stage, 0.0) / len(claims), 3) for stage in STAGES}
        per_claim["total"] = round(sum(per_claim.values()), 3)
        return [replace(r, latency_ms=per_claim) for r in results]

    def describe(self) -> dict[str, dict[str, object]]:
        """Loaded backend, fallback flag, parameter count and size of each stage."""
        return {stage: info.to_dict() for stage, info in self.info.items()}


def build_pipeline(
    cfg: ExperimentConfig, documents: Sequence[Document], factory: ComponentFactory | None = None
) -> FactVerificationPipeline:
    """Assemble a pipeline from ``cfg``; pass a shared ``factory`` to reuse loaded models."""
    factory = factory or factory_from_config(cfg, documents, resolve_device(cfg.device))
    pipeline = FactVerificationPipeline(
        factory.documents,
        factory.retriever(cfg.retrieval),
        factory.reranker(cfg.reranker),
        factory.selector(cfg.rationale),
        factory.verifier(cfg.verifier),
        cfg.aggregation,
        cfg.retrieval.candidates,
        info=factory.info,
    )
    stages = {"rationale", "verifier"} | ({"reranker"} if cfg.reranker.enabled else set())
    stages |= {"dense"} if cfg.retrieval.method != "bm25" else set()
    pipeline.info = {k: v for k, v in factory.info.items() if k in stages}
    return pipeline


def validate_claim(text: object) -> str:
    """Normalise user input and reject what the system cannot meaningfully verify.

    Raises:
        InvalidClaimError: with a user-facing message.
    """
    if not isinstance(text, str):
        raise InvalidClaimError("The claim must be text.")
    claim = normalize_text(text)
    if not claim:
        raise InvalidClaimError("Please enter a claim to verify.")
    if len(claim) > MAX_CLAIM_CHARS:
        raise InvalidClaimError(
            f"The claim is too long ({len(claim)} > {MAX_CLAIM_CHARS} characters)."
        )
    if not re.search(r"[A-Za-z]", claim):
        raise InvalidClaimError("The claim must contain words, not only numbers or symbols.")
    if len(claim) < MIN_CLAIM_CHARS or len(claim.split()) < MIN_CLAIM_WORDS:
        raise InvalidClaimError(
            f"Please write a full statement (at least {MIN_CLAIM_WORDS} words)."
        )
    return claim


def parse_claims_file(
    filename: str, content: bytes, max_claims: int = MAX_BATCH_CLAIMS
) -> list[str]:
    """Read claims from an uploaded ``.txt`` (one per line), ``.csv`` or ``.jsonl`` file.

    CSV files need a ``claim`` column; JSONL lines need a ``claim`` field.

    Raises:
        InvalidClaimError: for undecodable, malformed, empty or oversized files.
    """
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidClaimError("The file is not valid UTF-8 text.") from exc
    suffix = filename.lower().rsplit(".", 1)[-1]
    if suffix == "csv":
        try:
            reader = csv.DictReader(io.StringIO(text))
            if not reader.fieldnames or "claim" not in reader.fieldnames:
                raise InvalidClaimError("The CSV file needs a 'claim' column.")
            claims = [row["claim"] or "" for row in reader]
        except csv.Error as exc:  # e.g. a field longer than the csv module's limit
            raise InvalidClaimError(f"The CSV file could not be parsed ({exc}).") from exc
    elif suffix == "jsonl":
        try:
            claims = [json.loads(line)["claim"] for line in text.splitlines() if line.strip()]
        except RecursionError as exc:
            raise InvalidClaimError("A JSONL line is nested too deeply to parse.") from exc
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise InvalidClaimError(
                "Each JSONL line must be an object with a 'claim' field."
            ) from exc
    elif suffix == "txt":
        claims = text.splitlines()
    else:
        raise InvalidClaimError("Unsupported file type; upload .txt, .csv or .jsonl.")
    claims = [c for c in claims if isinstance(c, str) and c.strip()]
    if not claims:
        raise InvalidClaimError("The file does not contain any claims.")
    if len(claims) > max_claims:
        raise InvalidClaimError(f"Too many claims ({len(claims)}); the limit is {max_claims}.")
    return claims


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Verify a scientific claim against SciFact abstracts"
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--claim", help="claim to verify")
    parser.add_argument(
        "--build-index", action="store_true", help="only load models and build caches"
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    data = load_processed(cfg.paths.processed_dir)
    pipeline = build_pipeline(cfg, data.documents)
    if args.build_index or not args.claim:
        print(json.dumps(pipeline.describe(), indent=2))
        return
    print(json.dumps(pipeline.predict(validate_claim(args.claim)).to_dict(), indent=2))


if __name__ == "__main__":
    main()

"""Neural components: dense and hybrid retrieval, cross-encoders, rationales, NLI, aggregation."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from models.baseline import BM25Retriever
from models.utils import count_parameters, minmax, softmax, top_k_indices
from src.preprocessing import LABELS, Label

Pair = tuple[str, str]
PairScoreFn = Callable[[Sequence[Pair]], np.ndarray]


class Encoder(Protocol):
    """Anything with a SentenceTransformer-compatible ``encode`` method."""

    def encode(self, texts: Sequence[str], **kwargs: object) -> np.ndarray: ...


class PairScorer:
    """Batched transformer cross-encoder returning logits for text pairs.

    Results are memoised per pair, so ablations that re-score the same
    (claim, passage) pairs with the same model cost nothing extra.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: object,
        device: str = "cpu",
        max_length: int = 512,
        batch_size: int = 32,
        cache: bool = True,
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer, self.device = tokenizer, device
        self.max_length, self.batch_size = max_length, batch_size
        self._cache: dict[Pair, np.ndarray] | None = {} if cache else None

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str | Path,
        device: str = "cpu",
        max_length: int = 512,
        batch_size: int = 32,
    ) -> PairScorer:
        """Load a sequence-classification checkpoint from the Hub or a local directory."""
        tokenizer = AutoTokenizer.from_pretrained(str(name_or_path))
        model = AutoModelForSequenceClassification.from_pretrained(str(name_or_path))
        return cls(model, tokenizer, device, max_length, batch_size)

    @property
    def id2label(self) -> dict[int, str]:
        """Output index to label name, as stored in the model config."""
        return {int(k): v for k, v in self.model.config.id2label.items()}

    @property
    def num_parameters(self) -> int:
        """Number of model parameters."""
        return count_parameters(self.model)

    def clear_cache(self) -> None:
        """Forget memoised logits (required after the model weights change)."""
        if self._cache is not None:
            self._cache.clear()

    @torch.inference_mode()
    def _forward(self, pairs: Sequence[Pair]) -> np.ndarray:
        enc = self.tokenizer(
            [a for a, _ in pairs],
            [b for _, b in pairs],
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        return self.model(**enc).logits.float().cpu().numpy()

    def logits(self, pairs: Sequence[Pair]) -> np.ndarray:
        """Logits with shape ``(len(pairs), num_labels)``."""
        n_out = self.model.config.num_labels
        if not pairs:
            return np.zeros((0, n_out), dtype=np.float32)
        cache = self._cache if self._cache is not None else {}
        todo = sorted({p for p in pairs if p not in cache}, key=lambda p: len(p[0]) + len(p[1]))
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start : start + self.batch_size]
            for pair, row in zip(batch, self._forward(batch), strict=True):
                cache[pair] = row
        out = np.stack([cache[p] for p in pairs])
        if self._cache is None:
            cache.clear()
        return out


class DenseRetriever:
    """Bi-encoder retrieval: cosine similarity between normalised claim and abstract embeddings."""

    def __init__(
        self, encoder: Encoder, query_prefix: str = "", batch_size: int = 64, name: str = ""
    ) -> None:
        self.encoder, self.query_prefix, self.batch_size, self.name = (
            encoder,
            query_prefix,
            batch_size,
            name,
        )
        self.doc_embeddings: np.ndarray | None = None
        self._query_cache: dict[str, np.ndarray] = {}

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        emb = self.encoder.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)

    def index(self, texts: Sequence[str], cache_path: Path | None = None) -> DenseRetriever:
        """Embed the collection, re-using ``cache_path`` if it matches model and texts."""
        fingerprint = hashlib.sha1("\x1f".join([self.name, *texts]).encode()).hexdigest()
        if cache_path is not None and cache_path.exists():
            with np.load(cache_path) as cached:
                if str(cached["fingerprint"]) == fingerprint:
                    self.doc_embeddings = cached["embeddings"]
                    return self
        self.doc_embeddings = self._encode(texts)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, embeddings=self.doc_embeddings, fingerprint=np.array(fingerprint))
        return self

    def score_batch(self, queries: Sequence[str]) -> dict[str, np.ndarray]:
        """Cosine similarity of each query to every abstract, shape ``(n_queries, n_docs)``."""
        if self.doc_embeddings is None:
            raise RuntimeError("DenseRetriever.index must be called before scoring")
        missing = [q for q in dict.fromkeys(queries) if q not in self._query_cache]
        if missing:
            for query, emb in zip(
                missing, self._encode([self.query_prefix + q for q in missing]), strict=True
            ):
                self._query_cache[query] = emb
        # One matrix-vector product per query keeps scores bit-identical between
        # single and batched calls (a matrix-matrix product rounds differently).
        sims = np.stack([self.doc_embeddings @ self._query_cache[q] for q in queries])
        return {"dense": sims, "first_stage": sims}


def fuse_scores(
    sparse: np.ndarray,
    dense: np.ndarray,
    fusion: str = "linear",
    alpha: float = 0.5,
    rrf_k: int = 60,
) -> np.ndarray:
    """Fuse sparse and dense score vectors over the same documents.

    ``linear``: ``alpha * minmax(dense) + (1 - alpha) * minmax(sparse)``.
    ``rrf``: reciprocal rank fusion ``sum 1 / (rrf_k + rank)`` with 1-based ranks.
    """
    if fusion == "linear":
        return alpha * minmax(dense) + (1.0 - alpha) * minmax(sparse)
    if fusion == "rrf":
        fused = np.zeros_like(np.asarray(sparse, dtype=np.float64))
        for scores in (sparse, dense):
            ranks = np.empty(len(scores), dtype=np.float64)
            ranks[np.argsort(-np.asarray(scores), kind="stable")] = np.arange(1, len(scores) + 1)
            fused += 1.0 / (rrf_k + ranks)
        return fused
    raise ValueError(f"Unknown fusion method: {fusion!r}")


class SparseRetriever:
    """Adapter giving :class:`BM25Retriever` the batch interface of the other retrievers."""

    def __init__(self, bm25: BM25Retriever) -> None:
        self.bm25 = bm25

    def score_batch(self, queries: Sequence[str]) -> dict[str, np.ndarray]:
        """BM25 scores, shape ``(n_queries, n_docs)``."""
        scores = np.vstack([self.bm25.score(q) for q in queries]) if queries else np.zeros((0, 0))
        return {"bm25": scores, "first_stage": scores}


class HybridRetriever:
    """Sparse + dense retrieval with linear or reciprocal-rank fusion."""

    def __init__(
        self,
        sparse: SparseRetriever,
        dense: DenseRetriever,
        fusion: str = "linear",
        alpha: float = 0.5,
        rrf_k: int = 60,
    ) -> None:
        self.sparse, self.dense = sparse, dense
        self.fusion, self.alpha, self.rrf_k = fusion, alpha, rrf_k

    def score_batch(self, queries: Sequence[str]) -> dict[str, np.ndarray]:
        """Component and fused scores, each of shape ``(n_queries, n_docs)``."""
        bm25 = self.sparse.score_batch(queries)["bm25"]
        dense = self.dense.score_batch(queries)["dense"]
        fused = np.vstack(
            [
                fuse_scores(s, d, self.fusion, self.alpha, self.rrf_k)
                for s, d in zip(bm25, dense, strict=True)
            ]
        )
        return {"bm25": bm25, "dense": dense, "first_stage": fused}


class CrossEncoderReranker:
    """Rescores the top ``depth`` first-stage candidates with a cross-encoder.

    The final score interpolates min-max normalised cross-encoder and
    first-stage scores with ``weight`` (1.0 = cross-encoder only).
    """

    def __init__(self, scorer: PairScorer, depth: int = 20, weight: float = 1.0) -> None:
        self.scorer, self.depth, self.weight = scorer, depth, weight

    def rerank_many(
        self,
        queries: Sequence[str],
        candidates: Sequence[Sequence[tuple[int, float]]],
        doc_texts: Sequence[str],
    ) -> list[list[tuple[int, float, float]]]:
        """Return, per query, ``(doc_index, final_score, cross_encoder_logit)`` best first.

        Candidates beyond ``depth`` keep their first-stage order after the reranked
        head, with a NaN cross-encoder score.
        """
        heads = [list(c[: self.depth]) for c in candidates]
        pairs = [(q, doc_texts[i]) for q, head in zip(queries, heads, strict=True) for i, _ in head]
        logits = self.scorer.logits(pairs)[:, 0] if pairs else np.zeros(0)
        results, offset = [], 0
        for head, cands in zip(heads, candidates, strict=True):
            ce = logits[offset : offset + len(head)]
            offset += len(head)
            first = np.array([s for _, s in head])
            final = self.weight * minmax(ce) + (1.0 - self.weight) * minmax(first)
            order = np.lexsort((np.arange(len(head)), -final))
            ranked = [(head[i][0], float(final[i]), float(ce[i])) for i in order]
            ranked += [(idx, float("-inf"), float("nan")) for idx, _ in cands[self.depth :]]
            results.append(ranked)
        return results


class RationaleSelector:
    """Selects evidence sentences whose relevance probability passes a threshold."""

    def __init__(
        self,
        score_pairs: PairScoreFn,
        threshold: float = 0.5,
        max_sentences: int = 3,
        name: str = "",
    ) -> None:
        self.score_pairs, self.threshold, self.max_sentences, self.name = (
            score_pairs,
            threshold,
            max_sentences,
            name,
        )

    def score_many(self, items: Sequence[tuple[str, Sequence[str]]]) -> list[np.ndarray]:
        """Relevance probabilities for every sentence of every (claim, sentences) item."""
        pairs = [(claim, s) for claim, sentences in items for s in sentences]
        flat = self.score_pairs(pairs) if pairs else np.zeros(0)
        out, offset = [], 0
        for _, sentences in items:
            out.append(np.asarray(flat[offset : offset + len(sentences)], dtype=np.float64))
            offset += len(sentences)
        return out

    def select(self, scores: np.ndarray) -> list[int]:
        """Indices (in document order) of the top ``max_sentences`` sentences above threshold."""
        best = [
            int(i) for i in top_k_indices(scores, self.max_sentences) if scores[i] >= self.threshold
        ]
        return sorted(best)


def label_order(id2label: dict[int, str]) -> list[int]:
    """Model output indices for (SUPPORT, CONTRADICT, NEI) from NLI label names.

    Raises:
        ValueError: if the model's labels cannot be mapped to the three classes.
    """
    keys = {
        "SUPPORT": ("entail", "support"),
        "CONTRADICT": ("contradict",),
        "NEI": ("neutral", "nei", "not_enough"),
    }
    order = []
    for label in LABELS:
        match = [i for i, name in id2label.items() if name.lower().startswith(keys[label])]
        if len(match) != 1:
            raise ValueError(f"Cannot map model labels {id2label} to {label}")
        order.append(match[0])
    return order


class NLIVerifier:
    """Three-way verifier: P(SUPPORT, CONTRADICT, NEI) for (claim, evidence) pairs.

    Follows the NLI convention premise = evidence, hypothesis = claim.
    """

    labels: tuple[str, ...] = LABELS

    def __init__(self, scorer: PairScorer) -> None:
        self.scorer = scorer
        self.order = label_order(scorer.id2label)

    def predict_proba(self, claims: Sequence[str], evidences: Sequence[str]) -> np.ndarray:
        """Class probabilities with shape ``(n, 3)`` in ``LABELS`` order."""
        if not claims:
            return np.zeros((0, len(LABELS)))
        return softmax(self.scorer.logits(list(zip(evidences, claims, strict=True)))[:, self.order])


def decide_label(probs: np.ndarray, threshold: float) -> Label:
    """SUPPORT/CONTRADICT when the stronger of the two reaches ``threshold``, otherwise NEI."""
    support, contradict = float(probs[0]), float(probs[1])
    if max(support, contradict) < threshold:
        return "NEI"
    return "SUPPORT" if support >= contradict else "CONTRADICT"


class EvidenceAggregator:
    """Combines abstract-level verdicts into one claim-level label.

    * ``top1``: verdict of the highest-ranked abstract.
    * ``max``: the single most confident SUPPORT/CONTRADICT verdict.
    * ``weighted``: rank-weighted vote (softmax of rank scores / temperature)
      among abstracts whose verdict passes the threshold, so contradictory
      evidence is resolved by relevance and confidence together.
    """

    def __init__(
        self, method: str = "weighted", threshold: float = 0.5, temperature: float = 1.0
    ) -> None:
        if method not in {"top1", "max", "weighted"}:
            raise ValueError(f"Unknown aggregation method: {method!r}")
        self.method, self.threshold, self.temperature = method, threshold, temperature

    def aggregate(self, doc_probs: np.ndarray, rank_scores: np.ndarray) -> tuple[Label, np.ndarray]:
        """Return the claim label and a probability vector in ``LABELS`` order."""
        if len(doc_probs) == 0:
            return "NEI", np.array([0.0, 0.0, 1.0])
        strength = doc_probs[:, :2].max(axis=1)
        if self.method == "top1":
            probs = doc_probs[0]
            return decide_label(probs, self.threshold), probs
        if self.method == "max" or not (strength >= self.threshold).any():
            probs = doc_probs[int(np.argmax(strength))]
            return decide_label(probs, self.threshold), probs
        keep = strength >= self.threshold
        weights = softmax(minmax(rank_scores)[keep] / self.temperature)
        probs = weights @ doc_probs[keep]
        return ("SUPPORT" if probs[0] >= probs[1] else "CONTRADICT"), probs

"""Tests for retrieval, cross-encoder forward passes, rationale selection, NLI and aggregation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from models.advanced import (
    CrossEncoderReranker,
    DenseRetriever,
    EvidenceAggregator,
    HybridRetriever,
    NLIVerifier,
    PairScorer,
    RationaleSelector,
    SparseRetriever,
    decide_label,
    fuse_scores,
    label_order,
)
from models.baseline import BM25Retriever, LsaEncoder, TfidfSentenceScorer, TfidfVerifier
from models.utils import minmax, sigmoid, softmax, top_k_indices
from src.preprocessing import Document

QUERY = "aspirin myocardial infarction risk"


def _texts(docs: list[Document]) -> list[str]:
    return [d.text for d in docs]


# ---------------------------------------------------------------- utilities
def test_score_utilities() -> None:
    assert np.allclose(minmax(np.array([2.0, 4.0, 6.0])), [0.0, 0.5, 1.0])
    assert np.allclose(minmax(np.array([3.0, 3.0])), [0.0, 0.0])
    assert np.allclose(softmax(np.array([[0.0, 0.0]])), [[0.5, 0.5]])
    assert np.allclose(sigmoid(np.array([-1000.0, 0.0, 1000.0])), [0.0, 0.5, 1.0])
    assert top_k_indices(np.array([0.1, 0.9, 0.5, 0.9]), 3).tolist() == [1, 3, 2]


# ---------------------------------------------------------------- BM25
def test_bm25_ranks_relevant_document_first(toy_docs: list[Document]) -> None:
    bm25 = BM25Retriever().fit(_texts(toy_docs))
    scores = bm25.score(QUERY)
    assert scores.shape == (4,) and int(np.argmax(scores)) == 0
    assert np.all(scores >= 0)


def test_bm25_unknown_query_and_param_update(toy_docs: list[Document]) -> None:
    bm25 = BM25Retriever().fit(_texts(toy_docs))
    assert np.all(bm25.score("zzz qqq") == 0)
    before = bm25.score(QUERY)
    after = bm25.set_params(k1=2.0, b=0.0).score(QUERY)
    assert not np.allclose(before, after) and int(np.argmax(after)) == 0


def test_bm25_requires_fit() -> None:
    with pytest.raises(RuntimeError):
        BM25Retriever().score("x")


# ---------------------------------------------------------------- dense / hybrid
def test_dense_retriever_with_lsa_fallback_and_cache(
    toy_docs: list[Document], tmp_path: Path
) -> None:
    texts = _texts(toy_docs)
    encoder = LsaEncoder(dim=3).fit(texts)
    cache = tmp_path / "emb.npz"
    dense = DenseRetriever(encoder, name="lsa").index(texts, cache_path=cache)
    sims = dense.score_batch([QUERY])["dense"]
    assert sims.shape == (1, 4) and int(np.argmax(sims[0])) == 0
    reloaded = DenseRetriever(encoder, name="lsa").index(texts, cache_path=cache)
    assert np.allclose(reloaded.doc_embeddings, dense.doc_embeddings)


def test_fusion_extremes_and_rrf() -> None:
    sparse, dense = np.array([3.0, 1.0, 0.0]), np.array([0.1, 0.2, 0.9])
    assert np.allclose(fuse_scores(sparse, dense, alpha=0.0), minmax(sparse))
    assert np.allclose(fuse_scores(sparse, dense, alpha=1.0), minmax(dense))
    rrf = fuse_scores(sparse, dense, fusion="rrf", rrf_k=60)
    assert np.isclose(rrf[0], 1 / 61 + 1 / 63)
    with pytest.raises(ValueError):
        fuse_scores(sparse, dense, fusion="bogus")


def test_hybrid_returns_components(toy_docs: list[Document]) -> None:
    texts = _texts(toy_docs)
    sparse = SparseRetriever(BM25Retriever().fit(texts))
    dense = DenseRetriever(LsaEncoder(dim=3).fit(texts)).index(texts)
    out = HybridRetriever(sparse, dense, alpha=0.5).score_batch([QUERY, "gut microbiota obesity"])
    assert set(out) == {"bm25", "dense", "first_stage"}
    assert out["first_stage"].shape == (2, 4)
    assert int(np.argmax(out["first_stage"][1])) == 2


# ---------------------------------------------------------------- forward pass
def test_pair_scorer_forward_pass_shapes_and_cache(tiny_nli_scorer: PairScorer) -> None:
    pairs = [("aspirin risk", "daily aspirin reduced the risk"), ("vitamin", "fractures")]
    logits = tiny_nli_scorer.logits(pairs)
    assert logits.shape == (2, 3) and np.isfinite(logits).all()
    assert np.allclose(tiny_nli_scorer.logits(pairs[::-1]), logits[::-1])  # cache, order-safe
    assert tiny_nli_scorer.logits([]).shape == (0, 3)
    assert tiny_nli_scorer.num_parameters > 0


def test_pair_scorer_roundtrip_from_local_directory(
    tiny_nli_scorer: PairScorer, tmp_path: Path
) -> None:
    tiny_nli_scorer.model.save_pretrained(tmp_path)
    tiny_nli_scorer.tokenizer.save_pretrained(tmp_path)
    loaded = PairScorer.from_pretrained(tmp_path, max_length=48)
    pair = [("aspirin", "risk of myocardial infarction")]
    assert np.allclose(loaded.logits(pair), tiny_nli_scorer.logits(pair), atol=1e-5)


def test_nli_verifier_maps_labels_and_returns_distributions(tiny_nli_scorer: PairScorer) -> None:
    assert label_order({0: "contradiction", 1: "entailment", 2: "neutral"}) == [1, 0, 2]
    with pytest.raises(ValueError):
        label_order({0: "positive", 1: "negative"})
    probs = NLIVerifier(tiny_nli_scorer).predict_proba(
        ["aspirin lowers risk"], ["aspirin reduced risk"]
    )
    assert probs.shape == (1, 3) and np.isclose(probs.sum(), 1.0)


def test_reranker_orders_by_cross_encoder(
    tiny_binary_scorer: PairScorer, toy_docs: list[Document]
) -> None:
    texts = _texts(toy_docs)
    candidates = [[(0, 0.9), (1, 0.5), (2, 0.4), (3, 0.1)]]
    out = CrossEncoderReranker(tiny_binary_scorer, depth=3, weight=1.0).rerank_many(
        [QUERY], candidates, texts
    )[0]
    head_ce = [ce for _, _, ce in out[:3]]
    assert head_ce == sorted(head_ce, reverse=True)
    assert out[3][0] == 3 and np.isnan(out[3][2])  # beyond depth keeps first-stage order
    keep = CrossEncoderReranker(tiny_binary_scorer, depth=3, weight=0.0).rerank_many(
        [QUERY], candidates, texts
    )[0]
    assert [i for i, _, _ in keep] == [0, 1, 2, 3]


# ---------------------------------------------------------------- rationale selection
def test_rationale_selector_threshold_topk_and_document_order() -> None:
    selector = RationaleSelector(lambda pairs: np.zeros(len(pairs)), threshold=0.5, max_sentences=2)
    assert selector.select(np.array([0.9, 0.1, 0.6, 0.8])) == [0, 3]
    assert selector.select(np.array([0.2, 0.4])) == []
    scored = selector.score_many([("c", ["a", "b"]), ("d", ["e"])])
    assert [s.shape for s in scored] == [(2,), (1,)]


def test_tfidf_sentence_scorer_prefers_overlapping_sentence(toy_docs: list[Document]) -> None:
    sentences = [s for d in toy_docs for s in d.sentences]
    scores = (
        TfidfSentenceScorer()
        .fit(sentences)
        .score("aspirin myocardial infarction", toy_docs[0].sentences)
    )
    assert int(np.argmax(scores)) == 1


# ---------------------------------------------------------------- verifiers and aggregation
def test_tfidf_verifier_fit_predict_and_save(tmp_path: Path) -> None:
    claims = ["drug x improves memory", "drug y improves memory", "cats like milk"] * 4
    evidence = ["drug x improved memory", "drug y did not improve memory", "the sky is blue"] * 4
    labels = ["SUPPORT", "CONTRADICT", "NEI"] * 4
    model = TfidfVerifier(C=10.0, max_features=1000).fit(claims, evidence, labels)
    probs = model.predict_proba(claims[:3], evidence[:3])
    assert probs.shape == (3, 3) and np.allclose(probs.sum(axis=1), 1.0)
    assert probs.argmax(axis=1).tolist() == [0, 1, 2]
    model.save(tmp_path / "tfidf.joblib")
    assert np.allclose(
        TfidfVerifier.load(tmp_path / "tfidf.joblib").predict_proba(claims[:3], evidence[:3]), probs
    )


def test_decide_label_threshold() -> None:
    assert decide_label(np.array([0.7, 0.2, 0.1]), 0.5) == "SUPPORT"
    assert decide_label(np.array([0.2, 0.7, 0.1]), 0.5) == "CONTRADICT"
    assert decide_label(np.array([0.4, 0.3, 0.3]), 0.5) == "NEI"


def test_aggregator_methods() -> None:
    probs = np.array([[0.1, 0.1, 0.8], [0.9, 0.05, 0.05], [0.1, 0.6, 0.3]])
    ranks = np.array([1.0, 0.8, 0.2])
    assert EvidenceAggregator("top1", 0.5).aggregate(probs, ranks)[0] == "NEI"
    assert EvidenceAggregator("max", 0.5).aggregate(probs, ranks)[0] == "SUPPORT"
    label, p = EvidenceAggregator("weighted", 0.5).aggregate(probs, ranks)
    assert label == "SUPPORT" and np.isclose(p.sum(), 1.0)
    assert EvidenceAggregator("weighted", 0.95).aggregate(probs, ranks)[0] == "NEI"
    assert EvidenceAggregator().aggregate(np.zeros((0, 3)), np.zeros(0))[0] == "NEI"
    with pytest.raises(ValueError):
        EvidenceAggregator("vote")

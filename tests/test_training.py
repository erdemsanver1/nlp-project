"""Tests for training-example construction and the fine-tuning loop (offline, tiny model)."""

from __future__ import annotations

import numpy as np

from models.advanced import PairScorer
from models.baseline import TfidfSentenceScorer
from src.config import FineTuneConfig
from src.preprocessing import LABELS, Claim, Document
from src.training import evaluate_examples, fine_tune
from src.training_data import PairExample, rationale_examples, verifier_examples


def test_rationale_examples_label_gold_sentences(
    toy_claims: list[Claim], toy_corpus: dict[int, Document]
) -> None:
    examples = rationale_examples(toy_claims, toy_corpus)
    positives = [e for e in examples if e.label == 1]
    assert {e.text_b for e in positives} == {toy_corpus[1].sentences[1], toy_corpus[2].sentences[1]}
    assert len(examples) == 3 + 2 + 1  # every sentence of each cited abstract


def test_verifier_examples_cover_all_labels_and_are_deterministic(
    toy_claims: list[Claim], toy_corpus: dict[int, Document]
) -> None:
    scorer = TfidfSentenceScorer().fit([s for d in toy_corpus.values() for s in d.sentences])
    retrieved = {10: [1, 3, 2], 11: [2, 4], 12: [4, 3]}
    first = verifier_examples(
        toy_claims, toy_corpus, scorer, retrieved, negatives_per_claim=2, seed=0
    )
    again = verifier_examples(
        toy_claims, toy_corpus, scorer, retrieved, negatives_per_claim=2, seed=0
    )
    assert first == again
    labels = {LABELS[e.label] for e in first}
    assert labels == set(LABELS)
    support = [e for e in first if LABELS[e.label] == "SUPPORT"]
    assert all(toy_corpus[1].sentences[1] in e.text_a for e in support)
    assert all(
        e.text_b == toy_claims[0].claim for e in support
    )  # premise = evidence, hypothesis = claim


def test_fine_tune_binary_and_nli_on_tiny_model(
    tiny_binary_scorer: PairScorer, tiny_nli_scorer: PairScorer
) -> None:
    hp = FineTuneConfig(epochs=2, batch_size=4, learning_rate=5e-3, max_length=48)
    binary = [
        PairExample("aspirin risk", "aspirin reduced risk", 1),
        PairExample("aspirin risk", "mice fat", 0),
    ] * 4
    log = fine_tune(tiny_binary_scorer, binary, binary, hp, "binary", seed=0)
    assert len(log["history"]) == 2 and all(np.isfinite(h["train_loss"]) for h in log["history"])
    assert log["val_score"] == max(h["score"] for h in log["history"])

    nli = [PairExample("aspirin reduced risk", "aspirin lowers risk", i % 3) for i in range(9)]
    log = fine_tune(tiny_nli_scorer, nli, nli, hp, "nli", seed=0)
    assert 1 <= log["best_epoch"] <= 2
    metrics = evaluate_examples(tiny_nli_scorer, nli, "nli")
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_length_grouped_batches_cover_all_indices_with_similar_lengths() -> None:
    from src.training import length_grouped_batches

    lengths = list(range(100))
    batches = length_grouped_batches(
        lengths, batch_size=10, rng=np.random.default_rng(0), chunk_batches=10
    )
    assert sorted(i for b in batches for i in b) == lengths
    assert all(max(b) - min(b) == 9 for b in batches)  # one chunk -> contiguous length ranges


def test_fine_tune_can_freeze_embeddings(tiny_nli_scorer: PairScorer) -> None:
    hp = FineTuneConfig(
        epochs=1, batch_size=4, learning_rate=5e-3, max_length=48, freeze_embeddings=True
    )
    before = tiny_nli_scorer.model.get_input_embeddings().weight.detach().clone()
    nli = [PairExample("aspirin reduced risk", "aspirin lowers risk", i % 3) for i in range(6)]
    log = fine_tune(tiny_nli_scorer, nli, nli, hp, "nli", seed=0)
    assert np.allclose(
        before.numpy(), tiny_nli_scorer.model.get_input_embeddings().weight.detach().numpy()
    )
    assert 0 < log["trainable_parameters"] < tiny_nli_scorer.num_parameters

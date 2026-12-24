"""Shared offline fixtures: a toy corpus and claims in the SciFact schema."""

from __future__ import annotations

import pytest

from src.preprocessing import Claim, Document, parse_claim

TOY_DOCS = [
    Document(
        doc_id=1,
        title="Aspirin and cardiovascular events",
        sentences=(
            "We studied 2000 adults over five years.",
            "Daily aspirin reduced the risk of myocardial infarction by 30%.",
            "Bleeding events were slightly more frequent.",
        ),
    ),
    Document(
        doc_id=2,
        title="Vitamin D supplementation trial",
        sentences=(
            "Vitamin D was given to elderly patients.",
            "Supplementation did not reduce the incidence of fractures.",
        ),
    ),
    Document(
        doc_id=3,
        title="Gut microbiota and obesity",
        sentences=(
            "Obese mice harbour a distinct gut microbiota.",
            "Transfer of microbiota increased fat mass in germ-free mice.",
        ),
    ),
    Document(
        doc_id=4,
        title="Exercise and sleep quality",
        sentences=("Regular exercise improved sleep quality in older adults.",),
    ),
]


@pytest.fixture()
def toy_docs() -> list[Document]:
    """Four short abstracts with distinct topics."""
    return list(TOY_DOCS)


@pytest.fixture()
def toy_corpus(toy_docs: list[Document]) -> dict[int, Document]:
    """Toy corpus keyed by doc_id."""
    return {d.doc_id: d for d in toy_docs}


@pytest.fixture()
def toy_claims() -> list[Claim]:
    """One SUPPORT, one CONTRADICT and one NEI claim against the toy corpus."""
    raw = [
        {
            "id": 10,
            "claim": "Aspirin lowers the risk of heart attack.",
            "evidence": {"1": [{"sentences": [1], "label": "SUPPORT"}]},
            "cited_doc_ids": [1],
        },
        {
            "id": 11,
            "claim": "Vitamin D supplementation prevents fractures in the elderly.",
            "evidence": {"2": [{"sentences": [1], "label": "CONTRADICT"}]},
            "cited_doc_ids": [2],
        },
        {"id": 12, "claim": "Exercise causes insomnia.", "evidence": {}, "cited_doc_ids": [4]},
    ]
    return [parse_claim(r) for r in raw]


def make_tiny_scorer(num_labels: int, id2label: dict[int, str] | None = None, max_length: int = 48):
    """Build a randomly initialised 1-layer BERT pair classifier with a local tokenizer.

    Lets forward-pass and pipeline tests run without downloading any weights.
    """
    import torch
    from tokenizers import Tokenizer, pre_tokenizers
    from tokenizers.models import WordLevel
    from tokenizers.processors import TemplateProcessing
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    from models.advanced import PairScorer
    from src.preprocessing import tokenize

    words = sorted(
        {t for d in TOY_DOCS for s in (d.title, *d.sentences) for t in tokenize(s, False)}
    )
    vocab = {tok: i for i, tok in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *words])}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    id2label = id2label or {i: f"LABEL_{i}" for i in range(num_labels)}
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=max_length,
        num_labels=num_labels,
        id2label=id2label,
        label2id={v: k for k, v in id2label.items()},
    )
    torch.manual_seed(0)
    return PairScorer(
        BertForSequenceClassification(config), tokenizer, "cpu", max_length, batch_size=2
    )


NLI_LABELS = {0: "contradiction", 1: "entailment", 2: "neutral"}


@pytest.fixture()
def tiny_nli_scorer():
    """Tiny 3-way scorer with NLI-style label names."""
    return make_tiny_scorer(3, NLI_LABELS)


@pytest.fixture()
def tiny_binary_scorer():
    """Tiny single-logit scorer (reranker / rationale selector shape)."""
    return make_tiny_scorer(1)

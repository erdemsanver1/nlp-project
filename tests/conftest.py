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

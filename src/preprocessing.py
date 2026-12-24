"""SciFact loading, schema validation, text normalisation and leak-free splitting.

The official SciFact *test* labels are hidden, so the official *dev* split is
used as our held-out test set. The official *train* split is divided into a
``fit`` part (used to train models) and a ``val`` part (used for every
hyper-parameter and threshold decision). Claims that share a cited abstract
are kept on the same side of that split so validation scores are not inflated
by abstracts memorised during training.

Usage::

    python -m src.preprocessing --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

LABELS: tuple[str, str, str] = ("SUPPORT", "CONTRADICT", "NEI")
Label = Literal["SUPPORT", "CONTRADICT", "NEI"]

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


class Document(BaseModel):
    """A corpus abstract split into sentences."""

    model_config = ConfigDict(frozen=True)

    doc_id: int
    title: str
    sentences: tuple[str, ...] = Field(min_length=1)

    @property
    def text(self) -> str:
        """Title followed by the full abstract, used for document retrieval."""
        return f"{self.title} {' '.join(self.sentences)}"


class Rationale(BaseModel):
    """One gold evidence set: sentence indices that jointly justify a label."""

    model_config = ConfigDict(frozen=True)

    sentences: tuple[int, ...] = Field(min_length=1)
    label: Literal["SUPPORT", "CONTRADICT"]


class Claim(BaseModel):
    """A claim with its gold evidence (empty evidence means NOT ENOUGH INFO)."""

    model_config = ConfigDict(frozen=True)

    id: int
    claim: str = Field(min_length=1)
    evidence: dict[int, tuple[Rationale, ...]] = Field(default_factory=dict)
    cited_doc_ids: tuple[int, ...] = ()

    @property
    def label(self) -> Label:
        """Claim-level label; SciFact claims never mix SUPPORT and CONTRADICT."""
        if not self.evidence:
            return "NEI"
        first = next(iter(self.evidence.values()))
        return first[0].label

    @property
    def gold_doc_ids(self) -> set[int]:
        """Abstracts that contain evidence for the claim."""
        return set(self.evidence)

    def doc_label(self, doc_id: int) -> Label:
        """Gold label of the (claim, abstract) pair."""
        rationales = self.evidence.get(doc_id)
        return rationales[0].label if rationales else "NEI"

    def rationale_sets(self, doc_id: int) -> list[frozenset[int]]:
        """Gold rationale sentence sets for one abstract (empty if not evidence)."""
        return [frozenset(r.sentences) for r in self.evidence.get(doc_id, ())]

    def rationale_sentences(self, doc_id: int) -> set[int]:
        """Union of all gold rationale sentence indices for one abstract."""
        return set().union(*self.rationale_sets(doc_id)) if doc_id in self.evidence else set()


@dataclass(frozen=True)
class SciFactData:
    """Processed dataset: corpus plus the three claim splits."""

    corpus: dict[int, Document]
    fit: list[Claim]
    val: list[Claim]
    test: list[Claim]

    @property
    def documents(self) -> list[Document]:
        """Corpus documents in a stable (doc_id) order used by all retrievers."""
        return [self.corpus[k] for k in sorted(self.corpus)]


def normalize_text(text: str) -> str:
    """Unicode-normalise (NFKC) and collapse whitespace."""
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", text)).strip()


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lower-case word tokenisation for lexical models (keeps numbers and hyphenated terms)."""
    tokens = _TOKEN_RE.findall(normalize_text(text).lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    return tokens


def _read_jsonl(path: Path) -> Iterable[dict]:
    """Yield JSON objects from a JSON-lines file, reporting the line on parse errors."""
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc


def parse_document(raw: dict) -> Document:
    """Convert a raw SciFact corpus record into a normalised :class:`Document`.

    Sentences are never dropped (even if empty after normalisation) because gold
    rationales refer to sentences by position.
    """
    sentences = tuple(normalize_text(x) for x in raw["abstract"])
    return Document(doc_id=raw["doc_id"], title=normalize_text(raw["title"]), sentences=sentences)


def parse_claim(raw: dict) -> Claim:
    """Convert a raw SciFact claim record into a normalised :class:`Claim`."""
    return Claim.model_validate(
        {**raw, "claim": normalize_text(raw["claim"]), "evidence": raw.get("evidence") or {}}
    )


def load_corpus(path: Path) -> dict[int, Document]:
    """Load ``corpus.jsonl`` keyed by ``doc_id``."""
    return {doc.doc_id: doc for doc in map(parse_document, _read_jsonl(path))}


def load_claims(path: Path) -> list[Claim]:
    """Load a claims JSON-lines file."""
    return [parse_claim(raw) for raw in _read_jsonl(path)]


def validate_against_corpus(claims: Sequence[Claim], corpus: dict[int, Document]) -> None:
    """Check that every evidence document and sentence index exists in the corpus.

    Raises:
        ValueError: listing the first offending claims.
    """
    problems: list[str] = []
    for claim in claims:
        for doc_id in claim.cited_doc_ids:
            if doc_id not in corpus:
                problems.append(f"claim {claim.id}: cited doc {doc_id} missing from corpus")
        for doc_id, rationales in claim.evidence.items():
            if doc_id not in corpus:
                problems.append(f"claim {claim.id}: evidence doc {doc_id} missing from corpus")
                continue
            n_sent = len(corpus[doc_id].sentences)
            for rationale in rationales:
                bad = [i for i in rationale.sentences if not 0 <= i < n_sent]
                if bad:
                    problems.append(
                        f"claim {claim.id}: doc {doc_id} sentence ids {bad} out of range"
                    )
    if problems:
        raise ValueError(f"{len(problems)} schema problems, e.g.: " + "; ".join(problems[:5]))


def grouped_split(
    claims: Sequence[Claim], val_fraction: float, seed: int
) -> tuple[list[Claim], list[Claim]]:
    """Split claims into (fit, val) so that claims sharing any cited abstract stay together.

    Connected components of the claim/abstract graph are shuffled with ``seed``
    and assigned to the validation side, label stratum by label stratum, until
    each label reaches its share. The result is deterministic for a given seed.
    """
    parent = list(range(len(claims)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[int, int] = {}
    for idx, claim in enumerate(claims):
        for doc_id in set(claim.cited_doc_ids) | claim.gold_doc_ids:
            if doc_id in owner:
                parent[find(idx)] = find(owner[doc_id])
            else:
                owner[doc_id] = idx
    groups: dict[int, list[int]] = {}
    for idx in range(len(claims)):
        groups.setdefault(find(idx), []).append(idx)

    ordered = sorted(groups.values(), key=lambda members: min(claims[m].id for m in members))
    random.Random(seed).shuffle(ordered)
    target = {lab: round(n * val_fraction) for lab, n in Counter(c.label for c in claims).items()}
    taken: Counter[str] = Counter()
    val_idx: set[int] = set()
    for members in ordered:
        counts = Counter(claims[m].label for m in members)
        if all(taken[lab] + n <= target[lab] for lab, n in counts.items()):
            val_idx.update(members)
            taken.update(counts)
    fit = [c for i, c in enumerate(claims) if i not in val_idx]
    val = [c for i, c in enumerate(claims) if i in val_idx]
    return fit, val


def dataset_stats(claims: Sequence[Claim], corpus: dict[int, Document]) -> dict[str, object]:
    """Descriptive statistics of a claim split (label mix, evidence and rationale sizes)."""
    pair_labels: Counter[str] = Counter()
    rationale_sizes: Counter[int] = Counter()
    for claim in claims:
        for doc_id, rationales in claim.evidence.items():
            pair_labels[claim.doc_label(doc_id)] += 1
            rationale_sizes.update(len(r.sentences) for r in rationales)
    return {
        "n_claims": len(claims),
        "claim_labels": dict(Counter(c.label for c in claims)),
        "evidence_pairs": dict(pair_labels),
        "rationale_size": {str(k): v for k, v in sorted(rationale_sizes.items())},
        "mean_claim_tokens": round(
            sum(len(c.claim.split()) for c in claims) / max(len(claims), 1), 2
        ),
        "multi_doc_claims": sum(len(c.evidence) > 1 for c in claims),
    }


def _write_jsonl(path: Path, records: Iterable[BaseModel]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")


def build_processed(raw_dir: Path, out_dir: Path, val_fraction: float, seed: int) -> dict:
    """Validate the raw release and write normalised corpus and split files to ``out_dir``."""
    corpus = load_corpus(raw_dir / "corpus.jsonl")
    train = load_claims(raw_dir / "claims_train.jsonl")
    test = load_claims(raw_dir / "claims_dev.jsonl")
    validate_against_corpus(train + test, corpus)
    fit, val = grouped_split(train, val_fraction, seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "corpus.jsonl", (corpus[k] for k in sorted(corpus)))
    for name, split in (("fit", fit), ("val", val), ("test", test)):
        _write_jsonl(out_dir / f"claims_{name}.jsonl", split)
    stats = {
        "source": str(raw_dir),
        "subset_fallback": (raw_dir / "SUBSET_FALLBACK").exists(),
        "seed": seed,
        "n_documents": len(corpus),
        "mean_sentences_per_doc": round(
            sum(len(d.sentences) for d in corpus.values()) / len(corpus), 2
        ),
        "splits": {
            n: dataset_stats(s, corpus) for n, s in (("fit", fit), ("val", val), ("test", test))
        },
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def load_processed(processed_dir: Path) -> SciFactData:
    """Load the processed corpus and splits written by :func:`build_processed`.

    Raises:
        FileNotFoundError: if preprocessing has not been run yet.
    """
    corpus_path = processed_dir / "corpus.jsonl"
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"{corpus_path} not found. Run `make data` (download + preprocessing) first."
        )
    corpus = {}
    for raw in _read_jsonl(corpus_path):
        doc = Document.model_validate(raw)
        corpus[doc.doc_id] = doc
    splits = {
        name: [
            Claim.model_validate(raw) for raw in _read_jsonl(processed_dir / f"claims_{name}.jsonl")
        ]
        for name in ("fit", "val", "test")
    }
    return SciFactData(corpus=corpus, **splits)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point: build ``data/processed`` from ``data/raw``."""
    from src.config import load_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    stats = build_processed(
        cfg.paths.raw_dir, cfg.paths.processed_dir, cfg.data.val_fraction, cfg.seed
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

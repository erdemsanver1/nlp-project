"""Create the deterministic SciFact subset committed under ``data/sample``.

The subset is only used when the full release cannot be downloaded (see
``download_scifact.py``). It keeps a label-stratified sample of claims, every
abstract those claims cite, and a fixed number of random distractor abstracts.

Usage::

    python data/scripts/make_sample.py --raw data/raw/scifact --out data/sample
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _label(claim: dict) -> str:
    evidence = claim.get("evidence") or {}
    return next(iter(evidence.values()))[0]["label"] if evidence else "NEI"


def stratified_sample(claims: list[dict], per_label: int, rng: random.Random) -> list[dict]:
    """Pick ``per_label`` claims of each label, returned in original id order."""
    chosen: list[dict] = []
    for label in ("SUPPORT", "CONTRADICT", "NEI"):
        pool = [c for c in claims if _label(c) == label]
        chosen.extend(rng.sample(pool, min(per_label, len(pool))))
    return sorted(chosen, key=lambda c: c["id"])


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Build the deterministic SciFact subset")
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/scifact")
    parser.add_argument("--out", type=Path, default=ROOT / "data/sample")
    parser.add_argument("--train-per-label", type=int, default=30)
    parser.add_argument("--dev-per-label", type=int, default=15)
    parser.add_argument("--distractors", type=int, default=300)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    train = stratified_sample(_read(args.raw / "claims_train.jsonl"), args.train_per_label, rng)
    dev = stratified_sample(_read(args.raw / "claims_dev.jsonl"), args.dev_per_label, rng)
    corpus = _read(args.raw / "corpus.jsonl")
    needed = {
        int(d) for c in train + dev for d in list(c.get("evidence") or {}) + c["cited_doc_ids"]
    }
    others = sorted(d["doc_id"] for d in corpus if d["doc_id"] not in needed)
    needed.update(rng.sample(others, args.distractors))

    args.out.mkdir(parents=True, exist_ok=True)
    _write(args.out / "corpus.jsonl", [d for d in corpus if d["doc_id"] in needed])
    _write(args.out / "claims_train.jsonl", train)
    _write(args.out / "claims_dev.jsonl", dev)
    _write(args.out / "claims_test.jsonl", [])
    print(f"subset: {len(train)} train, {len(dev)} dev claims, {len(needed)} abstracts")


if __name__ == "__main__":
    main()

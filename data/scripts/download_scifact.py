"""Download the official SciFact release into ``data/raw/scifact``.

The archive is verified against a pinned SHA-256 checksum and only the four
expected JSON-lines files are extracted (no arbitrary paths from the archive
are written). If the download fails, for example on a machine without network
access, the deterministic subset committed under ``data/sample`` is copied
instead and the raw directory is marked with a ``SUBSET_FALLBACK`` file so that
every downstream statistic records that it was computed on the subset.

Usage::

    python data/scripts/download_scifact.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
FILES = ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl", "claims_test.jsonl")
ROOT = Path(__file__).resolve().parents[2]


def sha256sum(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, timeout: float = 60.0) -> None:
    """Stream ``url`` to ``dest``."""
    with urllib.request.urlopen(url, timeout=timeout) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out)


def extract_expected(archive: Path, out_dir: Path) -> None:
    """Extract only the expected SciFact files (flattened) from ``archive``.

    Raises:
        FileNotFoundError: if one of the expected files is missing from the archive.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
        for name in FILES:
            if name not in members:
                raise FileNotFoundError(f"{name} missing from {archive}")
            source = tar.extractfile(members[name])
            assert source is not None  # regular files always have a payload
            with source, (out_dir / name).open("wb") as target:
                shutil.copyfileobj(source, target)


def copy_sample(sample_dir: Path, out_dir: Path) -> None:
    """Copy the committed deterministic subset and mark the directory as a fallback."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copyfile(sample_dir / name, out_dir / name)
    (out_dir / "SUBSET_FALLBACK").write_text(
        "Full SciFact download failed; this directory holds the data/sample subset.\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(description="Download SciFact")
    parser.add_argument("--out", type=Path, default=ROOT / "data/raw/scifact")
    parser.add_argument("--sample", type=Path, default=ROOT / "data/sample")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args(argv)

    if not args.force and all((args.out / f).exists() for f in FILES):
        print(f"SciFact already present in {args.out}")
        return 0
    marker = args.out / "SUBSET_FALLBACK"
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "data.tar.gz"
        try:
            download(URL, archive)
            actual = sha256sum(archive)
            if actual != SHA256:
                raise ValueError(f"checksum mismatch: expected {SHA256}, got {actual}")
            extract_expected(archive, args.out)
            marker.unlink(missing_ok=True)
            print(f"Downloaded and verified SciFact into {args.out}")
            return 0
        except (urllib.error.URLError, OSError, ValueError, tarfile.TarError) as exc:
            print(f"WARNING: SciFact download failed ({exc}).", file=sys.stderr)
    if not all((args.sample / f).exists() for f in FILES):
        print(f"ERROR: no fallback subset found in {args.sample}", file=sys.stderr)
        return 1
    copy_sample(args.sample, args.out)
    print(f"WARNING: using the deterministic subset from {args.sample}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

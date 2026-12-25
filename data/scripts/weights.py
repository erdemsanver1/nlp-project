"""Package or download the fine-tuned weights published as a GitHub Release asset.

The archive holds ``verifier/``, ``rationale_selector/`` and
``tfidf_verifier.joblib`` from ``artifacts/models``. ``package`` builds it
byte-for-byte reproducibly and pins its SHA-256 and file list in
``weights_release.json``; ``download`` fetches it, refuses it unless the
checksum matches the pinned value (the joblib file is a pickle, so integrity
matters), and extracts only the listed files.

If the download fails for any reason the models directory is left untouched
and the script exits 0, so the pipeline falls back to the pretrained zero-shot
models (pass ``--strict`` to fail instead).

Usage::

    python data/scripts/weights.py package            # maintainer, after `make train`
    python data/scripts/weights.py download [--url URL] [--force] [--strict]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_scifact import download, sha256sum  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).resolve().with_name("weights_release.json")
CONTENTS = ("verifier", "rationale_selector", "tfidf_verifier.joblib")
EXCLUDED = {"training_log.json"}  # training metadata is tracked under artifacts/training
URL_ENV = "FV_WEIGHTS_URL"


def release_files(models_dir: Path) -> list[str]:
    """Sorted archive member names (POSIX, relative to ``models_dir``).

    Raises:
        FileNotFoundError: if one of the packaged components is missing.
    """
    names = []
    for item in CONTENTS:
        path = models_dir / item
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `make train` first")
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        names += [p.relative_to(models_dir).as_posix() for p in files if p.name not in EXCLUDED]
    return sorted(names)


def build_archive(models_dir: Path, archive: Path) -> list[str]:
    """Write a reproducible tar.gz of the release files; returns the member names."""
    names = release_files(models_dir)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for name in names:
                info = tar.gettarinfo(str(models_dir / name), arcname=name)
                info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
                info.mode = 0o644
                with (models_dir / name).open("rb") as handle:
                    tar.addfile(info, handle)
    return names


def safe_members(tar: tarfile.TarFile, expected: set[str]) -> list[tarfile.TarInfo]:
    """The archive's members, provided they are exactly the expected regular files.

    Raises:
        ValueError: on an unexpected, unsafe or missing member.
    """
    members = tar.getmembers()
    for m in members:
        path = PurePosixPath(m.name)
        if not m.isfile() or path.is_absolute() or ".." in path.parts or m.name not in expected:
            raise ValueError(f"unexpected archive member: {m.name!r}")
    missing = expected - {m.name for m in members}
    if missing:
        raise ValueError(f"archive is missing {sorted(missing)}")
    return members


def install(archive: Path, models_dir: Path, expected: set[str]) -> None:
    """Extract ``archive`` into a staging directory, then move each component into place."""
    models_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models_dir) as staging:
        with tarfile.open(archive, "r:gz") as tar:
            for member in safe_members(tar, expected):
                target = Path(staging, *PurePosixPath(member.name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                assert source is not None  # regular files always have a payload
                with source, target.open("wb") as out:
                    shutil.copyfileobj(source, out)
        for item in CONTENTS:
            final = models_dir / item
            if final.is_dir():
                shutil.rmtree(final)
            elif final.exists():
                final.unlink()
            os.replace(Path(staging) / item, final)


def fetch(url: str | None, manifest: dict, models_dir: Path, force: bool = False) -> str:
    """Download, verify and install the release; returns a status message.

    Raises:
        ValueError: if no URL is configured or the checksum does not match.
        urllib.error.URLError, OSError, tarfile.TarError: on download or archive errors.
    """
    expected = set(manifest["files"])
    if not force and all((models_dir / name).exists() for name in expected):
        return f"fine-tuned weights already present in {models_dir}"
    if not url:
        raise ValueError(f"no release URL configured (set {URL_ENV} or 'url' in {MANIFEST.name})")
    models_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models_dir) as tmp:
        archive = Path(tmp) / manifest["asset"]
        download(url, archive, timeout=120.0)
        actual = sha256sum(archive)
        if actual != manifest["sha256"]:
            raise ValueError(f"checksum mismatch: expected {manifest['sha256']}, got {actual}")
        install(archive, models_dir, expected)
    return f"downloaded and verified fine-tuned weights into {models_dir}"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(description="Package or download the fine-tuned weights")
    parser.add_argument("action", choices=("package", "download"))
    parser.add_argument("--models", type=Path, default=ROOT / "artifacts/models")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, default=ROOT / "dist", help="package output directory")
    parser.add_argument("--url", help=f"release asset URL (default: ${URL_ENV}, then manifest)")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--strict", action="store_true", help="exit 1 if the download fails")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    if args.action == "package":
        archive = args.out / manifest["asset"]
        manifest["files"] = build_archive(args.models, archive)
        manifest["sha256"] = sha256sum(archive)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        size_mb = archive.stat().st_size / 2**20
        print(f"wrote {archive} ({size_mb:.1f} MiB, sha256 {manifest['sha256']})")
        return 0

    url = args.url or os.environ.get(URL_ENV) or manifest.get("url")
    try:
        print(fetch(url, manifest, args.models, args.force))
        return 0
    except (urllib.error.URLError, OSError, ValueError, tarfile.TarError) as exc:
        print(f"WARNING: fine-tuned weights not installed ({exc}).", file=sys.stderr)
        print("WARNING: the pipeline will use the pretrained zero-shot fallbacks.", file=sys.stderr)
        return 1 if args.strict else 0


if __name__ == "__main__":
    sys.exit(main())

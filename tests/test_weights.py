"""Packaging and checksum-verified installation of the release weights (offline, toy files)."""

from __future__ import annotations

import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("weights", ROOT / "data/scripts/weights.py")
weights = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(weights)


@pytest.fixture()
def models(tmp_path: Path) -> Path:
    """A models directory with fake versions of every packaged component."""
    root = tmp_path / "models"
    for sub in ("verifier", "rationale_selector"):
        (root / sub).mkdir(parents=True)
        (root / sub / "model.safetensors").write_bytes(sub.encode() * 100)
        (root / sub / "training_log.json").write_text('{"path": "/Users/someone"}')
    (root / "tfidf_verifier.joblib").write_bytes(b"pickle")
    return root


def _package(models: Path, tmp_path: Path) -> tuple[Path, dict]:
    manifest_path = tmp_path / "weights_release.json"
    manifest_path.write_text(json.dumps({"asset": "w.tar.gz", "url": None, "files": []}))
    out = tmp_path / "dist"
    assert weights.main(["package", "--models", str(models), "--out", str(out),
                         "--manifest", str(manifest_path)]) == 0  # fmt: skip
    return out / "w.tar.gz", json.loads(manifest_path.read_text())


def test_package_is_reproducible_and_installs_verified(models: Path, tmp_path: Path) -> None:
    archive, manifest = _package(models, tmp_path)
    first = archive.read_bytes()
    assert _package(models, tmp_path)[0].read_bytes() == first  # byte-for-byte reproducible
    assert "verifier/training_log.json" not in manifest["files"]  # no local paths shipped
    target = tmp_path / "installed"
    message = weights.fetch(archive.as_uri(), manifest, target)
    assert message.startswith("downloaded and verified")
    assert (target / "verifier/model.safetensors").read_bytes() == b"verifier" * 100
    assert weights.fetch(archive.as_uri(), manifest, target).endswith(str(target))  # present


def test_checksum_mismatch_leaves_models_untouched(models: Path, tmp_path: Path) -> None:
    archive, manifest = _package(models, tmp_path)
    manifest["sha256"] = "0" * 64
    target = tmp_path / "installed"
    with pytest.raises(ValueError, match="checksum mismatch"):
        weights.fetch(archive.as_uri(), manifest, target)
    assert list(target.iterdir()) == []  # temporary download removed, nothing installed


def test_cli_falls_back_cleanly_without_url(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"asset": "w.tar.gz", "url": None, "sha256": "x",
                                    "files": ["verifier/a"]}))  # fmt: skip
    args = ["download", "--models", str(tmp_path / "m"), "--manifest", str(manifest)]
    assert weights.main(args) == 0
    assert "zero-shot fallbacks" in capsys.readouterr().err
    assert weights.main([*args, "--strict"]) == 1


def test_unsafe_archive_members_are_rejected(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    buffer.seek(0)
    with tarfile.open(fileobj=buffer, mode="r:gz") as tar:
        with pytest.raises(ValueError, match="unexpected archive member"):
            weights.safe_members(tar, {"../escape.txt"})

"""Safety checks for the selected-directory LIGHT bundle builder."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.brain_portability import OFFLINE_GATES

builder = pytest.importorskip("build_portable_bundle")


def configure_small_source(monkeypatch, root: Path):
    (root / "state").mkdir()
    (root / "state" / "learned.json").write_text('{"kept": true}', encoding="utf-8")
    monkeypatch.setattr(builder, "ROOT", root)
    monkeypatch.setattr(builder, "COPY_DIRS", ["state"])
    monkeypatch.setattr(builder, "COPY_FILES", [])


def test_portable_manifest_matches_current_bundle_layout():
    manifest_path = builder.ROOT / "PORTABLE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    copy_roots = tuple(path.rstrip("/") for path in builder.COPY_DIRS)

    def is_bundled(path: str) -> bool:
        return path in builder.COPY_FILES or any(
            path == root or path.startswith(root + "/") for root in copy_roots
        )

    missing_directories = [
        path for path in manifest["required_directories"]
        if (
            not (builder.ROOT / path.rstrip("/")).is_dir()
            or not is_bundled(path.rstrip("/"))
        )
    ]
    required_files = [
        *manifest["entry_points"].values(),
        *manifest["critical_files"],
        *manifest["critical_modules"],
    ]
    missing_files = [
        path for path in required_files
        if not (builder.ROOT / path).is_file() or not is_bundled(path)
    ]
    missing_gates = [
        gate for gate in manifest["offline_gates"]
        if (
            not (builder.ROOT / "tools" / gate).is_file()
            or not is_bundled(f"tools/{gate}")
        )
    ]

    assert not missing_directories
    assert not missing_files
    assert not missing_gates
    assert manifest["offline_gates"] == OFFLINE_GATES
    assert "ghidra_learning" not in builder.COPY_DIRS


def test_nonempty_destination_is_not_overwritten(tmp_path):
    destination = tmp_path / "existing"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        builder.build_bundle(destination)

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_low_space_aborts_before_creating_destination(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    configure_small_source(monkeypatch, source)
    destination = tmp_path / "new-bundle"
    monkeypatch.setattr(builder.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))

    with pytest.raises(OSError, match="공간 부족"):
        builder.build_bundle(destination)

    assert not destination.exists()


def test_source_symlink_is_rejected_before_destination_creation(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    configure_small_source(monkeypatch, source)
    try:
        (source / "state" / "outside-link").symlink_to(tmp_path / "outside")
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlinks are unavailable on this host: {exc}")
    destination = tmp_path / "new-bundle"

    with pytest.raises(ValueError, match="심볼릭링크"):
        builder.build_bundle(destination)

    assert not destination.exists()

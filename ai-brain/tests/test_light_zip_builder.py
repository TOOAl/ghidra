"""Safety and content tests for the source-only LIGHT ZIP builder."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_light_zip as builder  # noqa: E402 - load the adjacent standalone builder


def configure_source(monkeypatch, root: Path) -> None:
    (root / "brain_engine").mkdir(parents=True)
    (root / "tools").mkdir()
    (root / "brain_engine" / "keyword.py").write_text("KEY = 'ok'\n", encoding="utf-8")
    (root / "tools" / "probe.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (root / "portable_launcher.py").write_text("# launcher\n", encoding="utf-8")
    (root / "state").mkdir()
    (root / "state" / "private.json").write_text('{"secret": true}', encoding="utf-8")
    (root / "vault").mkdir()
    (root / "vault" / "memory.md").write_text("private memory", encoding="utf-8")
    (root / "models").mkdir()
    (root / "models" / "weights.gguf").write_bytes(b"model")
    monkeypatch.setattr(builder, "ROOT", root)
    monkeypatch.setattr(builder, "SOURCE_DIRS", ("brain_engine", "tools"))
    monkeypatch.setattr(builder, "ROOT_FILES", ("portable_launcher.py",))
    monkeypatch.setattr(builder, "REQUIRED_FILES", frozenset())
    monkeypatch.setattr(
        builder.shutil, "disk_usage", lambda _: SimpleNamespace(free=1 << 30)
    )


def test_archive_contains_current_code_manifest_and_no_runtime_data(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    source.mkdir()
    configure_source(monkeypatch, source)
    output = tmp_path / "light.zip"

    count, _digest = builder.build_archive(output)

    assert output.is_file()
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        assert names == {
            "brain_engine/keyword.py",
            "tools/probe.sh",
            "portable_launcher.py",
            "README_PORTABLE.txt",
            "BUNDLE_MANIFEST.json",
        }
        manifest = json.loads(archive.read("BUNDLE_MANIFEST.json"))
        assert manifest["kind"] == "source-only-light"
        assert {entry["path"] for entry in manifest["files"]} == {
            "brain_engine/keyword.py",
            "tools/probe.sh",
            "portable_launcher.py",
        }
        entry = next(
            item
            for item in manifest["files"]
            if item["path"] == "brain_engine/keyword.py"
        )
        assert entry["sha256"] == hashlib.sha256(b"KEY = 'ok'\n").hexdigest()
        assert count == 3


def test_build_kit_includes_native_inputs_but_not_private_data(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    configure_source(monkeypatch, source)

    root_files = (
        "portable_launcher.py",
        "requirements-build.txt",
        "requirements-portable-inference.txt",
        "requirements-ghidra-worker.txt",
        "PORTABLE_BEGINNER_GUIDE.md",
    )
    explicit_files = (
        "config/brain_config.json",
        "evaluation/language_forge_acceptance_v2.json",
        "tests/fixtures/ghidra_smoke.elf",
    )
    monkeypatch.setattr(builder, "ROOT_FILES", root_files)
    monkeypatch.setattr(builder, "EXPLICIT_FILES", explicit_files)
    monkeypatch.setattr(
        builder, "REQUIRED_FILES", frozenset((*root_files, *explicit_files))
    )

    for name in root_files:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"build input: {name}\n", encoding="utf-8")
    for name in explicit_files:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic test asset")

    output = tmp_path / "build-kit.zip"
    builder.build_archive(output)

    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        assert set(root_files).issubset(names)
        assert set(explicit_files).issubset(names)
        assert not any(
            name.startswith(("state/", "models/", "vault/", "data/")) for name in names
        )
        assert "state/private.json" not in names
        assert "vault/memory.md" not in names
        assert "models/weights.gguf" not in names


def test_workspace_specific_portable_report_is_not_in_build_kit(tmp_path, monkeypatch):
    assert "PORTABLE.md" not in builder.ROOT_FILES
    source = tmp_path / "source"
    source.mkdir()
    configure_source(monkeypatch, source)
    (source / "PORTABLE.md").write_text(
        "workspace-specific drive and state notes", encoding="utf-8"
    )

    selected = {path.relative_to(source).as_posix() for path in builder._source_files()}

    assert "PORTABLE.md" not in selected


def test_fake_secret_scanner_examples_are_not_in_build_kit(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    configure_source(monkeypatch, source)
    tests_dir = source / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_secret_scan.py").write_text(
        'GITHUB_TOKEN = "ghp_example_only"\n', encoding="utf-8"
    )
    (tests_dir / "test_portable.py").write_text(
        "def test_safe():\n    assert True\n", encoding="utf-8"
    )
    monkeypatch.setattr(builder, "SOURCE_DIRS", ("brain_engine", "tests", "tools"))

    selected = {path.relative_to(source).as_posix() for path in builder._source_files()}

    assert "tests/test_secret_scan.py" not in selected
    assert "tests/test_portable.py" in selected


def test_existing_archive_is_never_overwritten(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    configure_source(monkeypatch, source)
    output = tmp_path / "existing.zip"
    output.write_bytes(b"keep")

    with pytest.raises(FileExistsError):
        builder.build_archive(output)

    assert output.read_bytes() == b"keep"


def test_low_space_refuses_before_creating_archive(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    configure_source(monkeypatch, source)
    output = tmp_path / "low-space.zip"
    monkeypatch.setattr(builder.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))

    with pytest.raises(OSError, match="insufficient space"):
        builder.build_archive(output)

    assert not output.exists()


def test_source_symlink_is_rejected_before_archive_creation(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    configure_source(monkeypatch, source)
    external = tmp_path / "outside.py"
    external.write_text("PRIVATE = True\n", encoding="utf-8")
    link = source / "brain_engine" / "outside.py"
    try:
        link.symlink_to(external)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlinks are unavailable on this host: {exc}")
    output = tmp_path / "symlink.zip"

    with pytest.raises(ValueError, match="symlink"):
        builder.build_archive(output)

    assert not output.exists()


def test_archive_must_be_outside_source_tree(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    configure_source(monkeypatch, source)

    with pytest.raises(ValueError, match="outside the source tree"):
        builder.build_archive(source / "nested.zip")

    assert not (source / "nested.zip").exists()

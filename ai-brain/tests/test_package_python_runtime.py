"""Relocatable CPython runtime packaging tests without executing a host Python copy."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tools import package_python_runtime as package


def _runtime_home(root: Path, *, nested: bool = False) -> Path:
    home = root / "python" if nested else root
    executable = home / "bin" / "python3"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    (home / "lib" / "python3.11").mkdir(parents=True)
    (home / "lib" / "python3.11" / "os.py").write_text(
        "# stdlib stub\n", encoding="utf-8"
    )
    return home


def _native_target(monkeypatch):
    monkeypatch.setattr(
        package,
        "_validate_target",
        lambda _tag: ("Linux", {"x86_64", "amd64"}, package.TARGETS["linux-x86_64"][2]),
    )


def test_python_runtime_package_probes_relocated_tree_and_writes_manifest(
    tmp_path, monkeypatch
):
    _native_target(monkeypatch)
    _runtime_home(tmp_path / "standalone-python", nested=True)
    output = tmp_path / "drive" / "runtime" / "python" / "linux-x86_64"
    probes: list[tuple[Path, Path]] = []

    def fake_probe(executable, python_home, target, workspace):
        assert target == "linux-x86_64"
        assert executable.is_file()
        assert (python_home / "lib" / "python3.11" / "os.py").is_file()
        workspace.mkdir(parents=True, exist_ok=True)
        probes.append((executable, python_home))
        return {
            "passed": True,
            "implementation": "CPython",
            "version": "3.11.14",
            "architecture": "x86_64",
            "relocated_runtime_probe": True,
            "host_python_and_site_paths_required": False,
            "host_path_search_required": False,
        }

    monkeypatch.setattr(package, "_probe_runtime", fake_probe)

    result = package.package_python_runtime(
        tmp_path / "standalone-python", output, "linux-x86_64"
    )

    assert result == output
    assert (result / "bin" / "python3").is_file()
    assert os.access(result / "bin" / "python3", os.X_OK)
    assert len(probes) == 2
    assert probes[0][1] != probes[1][1]
    manifest = json.loads(
        (result / "PYTHON_RUNTIME_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["target"] == "linux-x86_64"
    assert manifest["python_executable"] == "bin/python3"
    assert manifest["host_python_required_at_runtime"] is False
    assert manifest["probe"]["relocated_runtime_probe"] is True
    assert any(item["path"] == "lib/python3.11/os.py" for item in manifest["files"])


def test_python_runtime_package_refuses_escaping_symlink(tmp_path, monkeypatch):
    _native_target(monkeypatch)
    source = _runtime_home(tmp_path / "standalone-python")
    outside = tmp_path / "host-file"
    outside.write_text("host content", encoding="utf-8")
    try:
        (source / "lib" / "host-link").symlink_to(outside)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"file symlinks are unavailable: {exc}")
    output = tmp_path / "runtime"

    with pytest.raises(package.PythonRuntimePackageError, match="absolute symlink"):
        package.package_python_runtime(source, output, "linux-x86_64")

    assert not output.exists()


def test_python_runtime_package_rejects_output_inside_source(tmp_path, monkeypatch):
    _native_target(monkeypatch)
    source = _runtime_home(tmp_path / "standalone-python")
    output = source / "runtime-output"

    with pytest.raises(
        package.PythonRuntimePackageError, match="outside the supplied source"
    ):
        package.package_python_runtime(source, output, "linux-x86_64")

    assert not output.exists()


def test_python_runtime_package_refuses_existing_output(tmp_path, monkeypatch):
    _native_target(monkeypatch)
    source = _runtime_home(tmp_path / "standalone-python")
    output = tmp_path / "runtime"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("preserve", encoding="utf-8")

    with pytest.raises(FileExistsError):
        package.package_python_runtime(source, output, "linux-x86_64")

    assert marker.read_text(encoding="utf-8") == "preserve"


def test_python_runtime_target_validation_requires_native_architecture(monkeypatch):
    monkeypatch.setattr(package.platform, "system", lambda: "Windows")
    monkeypatch.setattr(package.platform, "machine", lambda: "AMD64")

    assert package._validate_target("windows-x86_64")[0] == "Windows"
    with pytest.raises(
        package.PythonRuntimePackageError, match="must package macos-arm64 natively"
    ):
        package._validate_target("macos-arm64")

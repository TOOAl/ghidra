"""Native Ghidra packaging safety and layout tests (no worker build performed)."""

from __future__ import annotations

import json
import os
import stat
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import assemble_external_drive as drive_assembly
from tools import build_ghidra_worker as worker_builder
from tools import package_ghidra_runtime as package


def _add_file(
    archive: zipfile.ZipFile, name: str, content: bytes, mode: int = 0o100644
) -> None:
    info = zipfile.ZipInfo(name)
    info.external_attr = mode << 16
    archive.writestr(info, content)


def _distribution_zip(path: Path, target: str = "linux-x86_64") -> Path:
    system, _machines, platform_dir, decompiler_name = package.TARGETS[target]
    headless_name = "analyzeHeadless.bat" if system == "Windows" else "analyzeHeadless"
    root = "ghidra_12.3_PUBLIC"
    with zipfile.ZipFile(path, "w") as archive:
        _add_file(archive, f"{root}/support/{headless_name}", b"launcher")
        _add_file(
            archive,
            f"{root}/Ghidra/Features/Decompiler/os/{platform_dir}/{decompiler_name}",
            b"native decompiler stub",
        )
        _add_file(archive, f"{root}/Ghidra/Processors/x86/data/language.sla", b"x86")
        _add_file(
            archive, f"{root}/Ghidra/Processors/AARCH64/data/language.sla", b"arm"
        )
        _add_file(
            archive, f"{root}/Ghidra/Config/application.properties", b"application"
        )
        _add_file(
            archive, f"{root}/Ghidra/Features/Base/data/typeinfo/types.xml", b"types"
        )
        _add_file(
            archive, f"{root}/Ghidra/Features/Base/data/symbols/default.xml", b"symbols"
        )
        _add_file(
            archive, f"{root}/Extensions/example/extension.properties", b"extension"
        )
        _add_file(archive, f"{root}/GPL/LICENSE.txt", b"license")
        _add_file(archive, f"{root}/docs/README.txt", b"docs")
        _add_file(archive, f"{root}/Ghidra/Dev/build.gradle", b"dev tools")
    return path


def _native_target(monkeypatch):
    monkeypatch.setattr(
        package,
        "_validate_target",
        lambda tag: (
            package.TARGETS[tag][2],
            package.TARGETS[tag][3],
            package.TARGETS[tag][0],
        ),
    )


def _fake_worker_builder(path: Path) -> Path:
    path.mkdir(parents=True)
    executable = path / package.WORKER_NAME
    executable.write_bytes(b"standalone worker stub")
    executable.chmod(executable.stat().st_mode | 0o111)
    (path / "WORKER_MANIFEST.json").write_text('{"stub":true}\n', encoding="utf-8")
    return path


def test_runtime_manifests_hash_symlink_targets_and_validate_their_sizes(tmp_path):
    root = tmp_path / "worker"
    root.mkdir()
    target = root / "libawt.real.so"
    target.write_bytes(b"bundled JRE native library")
    link = root / "libawt.so"
    link.symlink_to(target.name)

    runtime_files = package._inventory_files(root)
    worker_files = worker_builder._inventory_files(root)
    for inventory in (runtime_files, worker_files):
        entry = next(item for item in inventory if item["path"] == "libawt.so")
        assert entry["symlink_target"] == target.name
        assert entry["bytes"] == target.stat().st_size
        assert entry["sha256"] == package._sha256(target)

    drive_assembly._verify_inventory(
        root,
        runtime_files,
        manifest_name="GHIDRA_RUNTIME_MANIFEST.json",
        size_keys=("bytes",),
    )
    _digest, source_bytes = package._source_distribution_digest(root)
    assert source_bytes == target.stat().st_size


def test_runtime_manifests_accept_framework_directory_symlinks(tmp_path):
    root = tmp_path / "worker"
    framework = root / "_internal" / "Python.framework"
    resources = framework / "Resources"
    resources.mkdir(parents=True)
    (resources / "fixture.txt").write_text("framework", encoding="utf-8")
    version = framework / "Versions" / "3.11"
    version.mkdir(parents=True)
    link = version / "Resources"
    try:
        link.symlink_to("../../Resources", target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")

    runtime_files = package._inventory_files(root)
    worker_files = worker_builder._inventory_files(root)
    expected = {
        "path": "_internal/Python.framework/Versions/3.11/Resources",
        "entry_type": "directory_symlink",
        "symlink_target": "../../Resources",
    }
    for inventory in (runtime_files, worker_files):
        assert expected in inventory

    drive_assembly._verify_inventory(
        root,
        runtime_files,
        manifest_name="GHIDRA_RUNTIME_MANIFEST.json",
        size_keys=("bytes",),
    )
    _digest, source_bytes = package._source_distribution_digest(root)
    assert source_bytes == len(b"framework")


def test_safe_extract_rejects_traversal_and_windows_absolute_paths(tmp_path):
    for unsafe_name in ("../escape.txt", "C:/escape.txt", "folder\\escape.txt"):
        archive_path = tmp_path / "unsafe.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr(unsafe_name, b"untrusted")
        with pytest.raises(package.GhidraPackageError, match="unsafe path"):
            package._safe_extract(archive_path, tmp_path / "extracted")
        assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_rejects_symbolic_links(tmp_path):
    archive_path = tmp_path / "symlink.zip"
    info = zipfile.ZipInfo("ghidra_12.3_PUBLIC/link")
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(info, "../../outside")

    with pytest.raises(package.GhidraPackageError, match="special file"):
        package._safe_extract(archive_path, tmp_path / "extracted")


def test_runtime_package_keeps_all_analysis_payloads_and_writes_hash_manifest(
    tmp_path, monkeypatch
):
    _native_target(monkeypatch)
    archive_path = _distribution_zip(tmp_path / "ghidra.zip")
    monkeypatch.setattr(package, "build_worker", _fake_worker_builder)
    monkeypatch.setattr(
        package,
        "_run_runtime_smoke",
        lambda _staging, _ghidra, worker: {
            "ok": True,
            "worker_executable": worker.name,
            "functions": 2,
            "decompiled_functions": 2,
        },
    )
    output = tmp_path / "runtime" / "linux-x86_64"

    result = package.package_runtime(archive_path, output, "linux-x86_64")

    ghidra_root = result / "ghidra_dist" / "ghidra_12.3_PUBLIC"
    assert result == output
    assert (ghidra_root / "Ghidra/Processors/x86/data/language.sla").is_file()
    assert (ghidra_root / "Ghidra/Processors/AARCH64/data/language.sla").is_file()
    assert (ghidra_root / "Ghidra/Config/application.properties").is_file()
    assert (ghidra_root / "Ghidra/Features/Base/data/typeinfo/types.xml").is_file()
    assert (ghidra_root / "Ghidra/Features/Base/data/symbols/default.xml").is_file()
    assert (ghidra_root / "Extensions/example/extension.properties").is_file()
    assert (ghidra_root / "GPL/LICENSE.txt").is_file()
    assert (ghidra_root / "docs/README.txt").is_file()
    assert not (ghidra_root / "Ghidra/Dev").exists()
    assert os.access(ghidra_root / "support/analyzeHeadless", os.X_OK)
    assert os.access(
        ghidra_root / "Ghidra/Features/Decompiler/os/linux_x86_64/decompile",
        os.X_OK,
    )

    manifest = json.loads(
        (result / "GHIDRA_RUNTIME_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["target"] == "linux-x86_64"
    assert manifest["host_python_required_at_runtime"] is False
    assert manifest["host_java_required_at_runtime"] is False
    assert manifest["smoke_test"]["ok"] is True
    assert manifest["native_decompiler_sha256"]
    assert any(
        item["path"] == "worker/ghidra_facts_pyghidra" for item in manifest["files"]
    )
    assert all(
        "GHIDRA_RUNTIME_MANIFEST.json" not in item["path"] for item in manifest["files"]
    )


def test_runtime_packaging_accepts_an_extracted_distribution_directory(
    tmp_path, monkeypatch
):
    _native_target(monkeypatch)
    archive_path = _distribution_zip(tmp_path / "ghidra.zip")
    source_root = tmp_path / "ghidra_12.3_PUBLIC"
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(tmp_path / "unpacked")
    extracted_root = tmp_path / "unpacked" / source_root.name
    extracted_root.rename(source_root)
    linked_file = source_root / "Ghidra/Features/Base/data/typeinfo/types-link.xml"
    try:
        linked_file.symlink_to("types.xml")
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")

    monkeypatch.setattr(package, "build_worker", _fake_worker_builder)
    monkeypatch.setattr(
        package,
        "_run_runtime_smoke",
        lambda _staging, _ghidra, worker: {
            "ok": True,
            "worker_executable": worker.name,
            "functions": 2,
            "decompiled_functions": 2,
        },
    )
    output = tmp_path / "runtime" / "linux-x86_64"

    result = package.package_runtime(source_root, output, "linux-x86_64")

    bundled_root = result / "ghidra_dist" / source_root.name
    assert result == output
    assert (
        bundled_root / "Ghidra/Features/Base/data/typeinfo/types-link.xml"
    ).is_symlink()
    assert (
        os.readlink(bundled_root / "Ghidra/Features/Base/data/typeinfo/types-link.xml")
        == "types.xml"
    )
    manifest = json.loads(
        (result / "GHIDRA_RUNTIME_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["source_distribution_format"] == "directory"
    assert len(manifest["source_distribution_sha256"]) == 64
    assert any(item.get("symlink_target") == "types.xml" for item in manifest["files"])


def test_runtime_packaging_accepts_a_tar_distribution(tmp_path, monkeypatch):
    _native_target(monkeypatch)
    zip_path = _distribution_zip(tmp_path / "ghidra.zip")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(tmp_path / "unpacked")
    source_root = tmp_path / "unpacked" / "ghidra_12.3_PUBLIC"
    tar_path = tmp_path / "ghidra.tar.gz"
    with tarfile.open(tar_path, "w:gz") as archive:
        archive.add(source_root, arcname=source_root.name)

    monkeypatch.setattr(package, "build_worker", _fake_worker_builder)
    monkeypatch.setattr(
        package,
        "_run_runtime_smoke",
        lambda _staging, _ghidra, worker: {
            "ok": True,
            "worker_executable": worker.name,
            "functions": 2,
            "decompiled_functions": 2,
        },
    )
    output = tmp_path / "runtime" / "linux-x86_64"

    result = package.package_runtime(tar_path, output, "linux-x86_64")

    assert (
        result
        / "ghidra_dist/ghidra_12.3_PUBLIC/Ghidra/Processors/x86/data/language.sla"
    ).is_file()
    manifest = json.loads(
        (result / "GHIDRA_RUNTIME_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["source_distribution_format"] == "tar"
    assert manifest["source_distribution_sha256"] == package._sha256(tar_path)


def test_extracted_distribution_rejects_escaping_symlinks(tmp_path, monkeypatch):
    _native_target(monkeypatch)
    archive_path = _distribution_zip(tmp_path / "ghidra.zip")
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(tmp_path / "unpacked")
    source_root = tmp_path / "unpacked" / "ghidra_12.3_PUBLIC"
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    link = source_root / "Ghidra/Features/Base/data/typeinfo/outside.xml"
    try:
        link.symlink_to(outside)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")

    with pytest.raises(package.GhidraPackageError, match="missing or escaping symlink"):
        package.package_runtime(
            source_root,
            tmp_path / "runtime" / "linux-x86_64",
            "linux-x86_64",
        )


def test_runtime_packaging_failure_does_not_publish_partial_output(
    tmp_path, monkeypatch
):
    _native_target(monkeypatch)
    archive_path = _distribution_zip(tmp_path / "ghidra.zip")
    output = tmp_path / "runtime" / "linux-x86_64"

    def failed_worker_builder(_path):
        raise package.WorkerBuildError("test build failure")

    monkeypatch.setattr(package, "build_worker", failed_worker_builder)
    with pytest.raises(package.WorkerBuildError, match="test build failure"):
        package.package_runtime(archive_path, output, "linux-x86_64")

    assert not output.exists()
    assert list(output.parent.glob("ghidra-runtime-package-*")) == []


def test_smoke_failure_includes_per_function_decompiler_diagnostics(
    tmp_path, monkeypatch
):
    sample = package.ROOT / "tests" / "fixtures" / "ghidra_smoke.elf"
    worker = tmp_path / "ghidra_facts_pyghidra"
    worker.touch()
    staging = tmp_path / "staging"
    staging.mkdir()
    ghidra_root = tmp_path / "ghidra_dist" / "ghidra_12.3_PUBLIC"
    ghidra_root.mkdir(parents=True)

    def fake_run(command, **_kwargs):
        facts = {
            "backend": "analyzeHeadless",
            "binary": sample.name,
            "source_sha256": package._sha256(sample),
            "source_size": sample.stat().st_size,
            "functions": [{"name": "main", "decompile": ""}],
            "decompile_errors": [
                {"function": "main", "reason": "Java slot is null"}
            ],
        }
        Path(command[2]).write_text(json.dumps(facts), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(package.subprocess, "run", fake_run)

    with pytest.raises(
        package.GhidraPackageError,
        match=r"no decompiled C functions: main: Java slot is null",
    ):
        package._run_runtime_smoke(staging, ghidra_root, worker)


def test_smoke_environment_removes_host_python_java_and_profile_paths(
    tmp_path, monkeypatch
):
    scratch = tmp_path / "smoke"
    ghidra_root = tmp_path / "runtime" / "ghidra_dist" / "ghidra_12.3_PUBLIC"
    for key in package._HOST_RUNTIME_OVERRIDES:
        monkeypatch.setenv(key, f"/host/{key.lower()}")
    monkeypatch.setenv("PATH", "/host/java/bin:/host/python/bin")

    env = package._clean_worker_environment(scratch, ghidra_root)

    assert env["GHIDRA_INSTALL_DIR"] == str(ghidra_root)
    assert env["AI_BRAIN_GHIDRA_PROJECT_DIR"] == str(scratch / "projects")
    assert env["PATH"] == str(scratch / "empty-path")
    assert env["HOME"] == str(scratch / "home")
    assert all(key not in env for key in package._HOST_RUNTIME_OVERRIDES)


def test_package_requires_native_os_and_architecture(tmp_path, monkeypatch):
    monkeypatch.setattr(package.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(package.platform, "machine", lambda: "arm64")

    with pytest.raises(
        package.GhidraPackageError, match="must build macos-x86_64 natively"
    ):
        package._validate_target("macos-x86_64")

    assert package._validate_target("macos-arm64") == (
        "mac_arm_64",
        "decompile",
        "Darwin",
    )

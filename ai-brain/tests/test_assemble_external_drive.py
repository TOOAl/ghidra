"""Multi-OS assembly, shared-data preservation, and no-partial-publish tests."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import assemble_external_drive as assembler
from tools import build_frozen_app as builder
from tools import package_ghidra_runtime as ghidra


def _write_model(shared: Path, monkeypatch) -> tuple[Path, dict[str, str]]:
    hashes = {}
    model_root = shared / "models" / "brain_model"
    model_root.mkdir(parents=True)
    payloads = {
        "model.safetensors": b"fixture-qwen-weights",
        "config.json": b"fixture-config",
        "tokenizer.json": b"fixture-tokenizer",
        "tokenizer_config.json": b"fixture-tokenizer-config",
        "LICENSE.txt": b"Apache-2.0 fixture license",
    }
    for name, payload in payloads.items():
        (model_root / name).write_bytes(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(builder, "MODEL_FILES_SHA256", hashes)
    monkeypatch.setattr(assembler, "MODEL_FILES_SHA256", hashes)
    manifest = {
        "format": builder.MODEL_FORMAT,
        "model_id": builder.MODEL_ID,
        "model_type": builder.MODEL_TYPE,
        "model_class": builder.MODEL_CLASS,
        "source_revision": builder.MODEL_REVISION,
        "weights_file": "model.safetensors",
        "weights_sha256": hashes["model.safetensors"],
        "adapter_included": False,
        "files": hashes,
    }
    (model_root / builder.MODEL_MANIFEST_NAME).write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return model_root, hashes


def _write_app(path: Path, target: str, model_root: Path) -> Path:
    path.mkdir(parents=True)
    executable_name = assembler.APP_TARGETS[target]["executable"]
    executable = path / executable_name
    executable.write_bytes(b"native app fixture")
    if target.startswith(("macos-", "linux-")):
        executable.chmod(executable.stat().st_mode | 0o111)
    (path / "README_PORTABLE.txt").write_text("portable app", encoding="utf-8")
    (path / "start_brain.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (path / "start_brain.bat").write_text("@echo off\r\n", encoding="utf-8")
    model_summary = builder._model_package_summary(model_root)
    manifest = {
        "schema": 3,
        "package": "AI Brain Portable App",
        "package_mode": "PyInstaller onedir",
        "target": {
            "os": assembler.APP_TARGETS[target]["os"],
            "architecture": assembler.APP_TARGETS[target]["architecture"],
        },
        "smoke_test_passed": True,
        "local_cpu_inference": {
            "execution_mode": "in_process",
            "implementation_versions": dict(builder.INFERENCE_DEPENDENCIES),
            "model_id": builder.MODEL_ID,
            "source_revision": builder.MODEL_REVISION,
            "model_files": model_summary["model_files"],
            "assets_complete": True,
            "inference_verified": True,
            "separate_model_server_required": False,
            "model_subprocess_required": False,
            "network_required": False,
            "semantic_correctness_verified": False,
        },
        "files": builder._file_inventory(path),
    }
    (path / "PORTABLE_BUILD_MANIFEST.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return path


def _write_ghidra(path: Path, target: str) -> Path:
    path.mkdir(parents=True)
    ghidra_root = path / "ghidra_dist" / "ghidra_12.3_PUBLIC"
    system, _machines, platform_dir, native_name = ghidra.TARGETS[target]
    headless = "analyzeHeadless.bat" if system == "Windows" else "analyzeHeadless"
    headless_path = ghidra_root / "support" / headless
    decompiler = (
        ghidra_root
        / "Ghidra"
        / "Features"
        / "Decompiler"
        / "os"
        / platform_dir
        / native_name
    )
    worker_name = ghidra.WORKER_NAME + (".exe" if target.startswith("windows-") else "")
    worker = path / "worker" / worker_name
    for item in (headless_path, decompiler, worker):
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_bytes(b"runtime fixture")
        if not target.startswith("windows-"):
            item.chmod(item.stat().st_mode | 0o111)
    manifest = {
        "schema": 1,
        "kind": "offline-ghidra-runtime",
        "target": target,
        "native_decompiler": decompiler.relative_to(path).as_posix(),
        "headless_launcher": headless_path.relative_to(path).as_posix(),
        "worker_executable": worker.relative_to(path).as_posix(),
        "host_python_required_at_runtime": False,
        "host_java_required_at_runtime": False,
        "smoke_test": {"ok": True, "functions": 2, "decompiled_functions": 2},
        "files": ghidra._inventory_files(path),
    }
    (path / "GHIDRA_RUNTIME_MANIFEST.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return path


@pytest.fixture
def prepared_inputs(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    model_root, hashes = _write_model(shared, monkeypatch)
    (shared / "state").mkdir()
    (shared / "state" / ".soul.json").write_text('{"memory":true}', encoding="utf-8")
    (shared / "vault").mkdir()
    (shared / "data").mkdir()
    (shared / "data" / "note.md").write_text("shared memory", encoding="utf-8")
    try:
        (shared / "vault" / "latest.md").symlink_to("../data/note.md")
    except (NotImplementedError, OSError):
        pass
    (shared / "models" / ".hidden-note").write_text(
        "keep hidden data", encoding="utf-8"
    )
    failed_adapter = shared / "models" / "brain_specialist" / "qwen3-0.6b-lora-v0.1"
    failed_adapter.mkdir(parents=True)
    (failed_adapter / "adapter_model.safetensors").write_bytes(b"failed experiment")
    git = shared / ".git"
    git.mkdir()
    (git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    target = "windows-x86_64"
    app = _write_app(tmp_path / "app-build", target, model_root)
    runtime = _write_ghidra(tmp_path / "ghidra-build", target)
    return {
        "shared": shared,
        "model_root": model_root,
        "hashes": hashes,
        "app": app,
        "ghidra": runtime,
        "target": target,
        "tmp_path": tmp_path,
    }


def test_assembly_preserves_hidden_data_links_git_and_excludes_failed_lora(
    prepared_inputs, monkeypatch
):
    fixture = prepared_inputs
    monkeypatch.setattr(
        assembler.shutil, "disk_usage", lambda _path: SimpleNamespace(free=20 << 30)
    )
    output = fixture["tmp_path"] / "external" / "AI_Brain_Portable"
    output.parent.mkdir()

    result = assembler.assemble_external_drive(
        apps={fixture["target"]: fixture["app"]},
        ghidra={fixture["target"]: fixture["ghidra"]},
        shared_data=fixture["shared"],
        output=output,
        include_git=True,
        allow_partial=True,
    )

    assert result == output
    guide = output / "PORTABLE_BEGINNER_GUIDE.md"
    assert guide.is_file()
    assert guide.read_bytes() == (assembler.ROOT / guide.name).read_bytes()
    manifest_files = {
        entry["path"]: entry
        for entry in json.loads(
            (output / "EXTERNAL_DRIVE_MANIFEST.json").read_text(encoding="utf-8")
        )["files"]
    }
    assert manifest_files[guide.name]["category"] == "drive_launcher"
    assert (output / "models" / ".hidden-note").read_text(
        encoding="utf-8"
    ) == "keep hidden data"
    assert not (output / "models" / "brain_specialist").exists()
    assert (output / ".git" / "HEAD").is_file()
    if (fixture["shared"] / "vault" / "latest.md").is_symlink():
        assert (output / "vault" / "latest.md").is_symlink()
        assert os.readlink(output / "vault" / "latest.md") == "../data/note.md"
    manifest = json.loads(
        (output / "EXTERNAL_DRIVE_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["shared_data"]["hidden_entries_preserved"] is True
    assert manifest["shared_data"]["top_level_git_included"] is True
    assert "models/brain_specialist" in manifest["shared_data"]["skipped_entries"]
    assert (
        assembler.verify_external_drive(output, verify_shared_data=True)["ok"] is True
    )


def test_exfat_layout_archives_posix_symlinks_and_verifies_without_outer_links(
    prepared_inputs, monkeypatch
):
    fixture = prepared_inputs
    monkeypatch.setattr(
        assembler.shutil, "disk_usage", lambda _path: SimpleNamespace(free=20 << 30)
    )
    shared_link = fixture["shared"] / "vault" / "latest.md"
    if shared_link.is_symlink():
        shared_link.unlink()

    apps = {fixture["target"]: fixture["app"]}
    runtimes = {fixture["target"]: fixture["ghidra"]}
    for target in ("macos-x86_64", "linux-x86_64"):
        app = _write_app(
            fixture["tmp_path"] / f"app-{target}", target, fixture["model_root"]
        )
        runtime = _write_ghidra(
            fixture["tmp_path"] / f"ghidra-{target}", target
        )
        (runtime / "empty-runtime-dir").mkdir()
        try:
            (app / "README_ALIAS.txt").symlink_to("README_PORTABLE.txt")
            runtime_manifest = json.loads(
                (runtime / "GHIDRA_RUNTIME_MANIFEST.json").read_text(encoding="utf-8")
            )
            worker = runtime / runtime_manifest["worker_executable"]
            worker.with_name("worker-alias").symlink_to(worker.name)
        except (NotImplementedError, OSError) as exc:
            pytest.skip(f"native payload symlinks are unavailable: {exc}")

        app_manifest_path = app / "PORTABLE_BUILD_MANIFEST.json"
        app_manifest = json.loads(app_manifest_path.read_text(encoding="utf-8"))
        app_manifest["files"] = builder._file_inventory(app)
        app_manifest_path.write_text(json.dumps(app_manifest), encoding="utf-8")
        runtime_manifest["files"] = [
            entry
            for entry in ghidra._inventory_files(runtime)
            if entry["path"] != "GHIDRA_RUNTIME_MANIFEST.json"
        ]
        (runtime / "GHIDRA_RUNTIME_MANIFEST.json").write_text(
            json.dumps(runtime_manifest), encoding="utf-8"
        )
        apps[target] = app
        runtimes[target] = runtime

    output = fixture["tmp_path"] / "exfat-drive"
    assembler.assemble_external_drive(
        apps=apps,
        ghidra=runtimes,
        shared_data=fixture["shared"],
        output=output,
        exfat_compatible=True,
    )

    manifest = json.loads(
        (output / "EXTERNAL_DRIVE_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["storage_layout"] == assembler.EXFAT_STORAGE_LAYOUT
    assert set(manifest["native_payloads"]) == {"macos-x86_64", "linux-x86_64"}
    assert not (output / "apps" / "macos-x86_64").exists()
    assert not (output / "apps" / "linux-x86_64").exists()
    assert not any(
        path.is_symlink() for path in assembler._tree_entries(output).values()
    )
    for target in manifest["native_payloads"]:
        payload = output / manifest["native_payloads"][target]["archive"]
        with tarfile.open(payload, mode="r:gz") as archive:
            members = archive.getmembers()
            assert any(member.issym() for member in members)
            if target == "macos-x86_64":
                assert any(
                    member.isdir() and member.name.endswith("empty-runtime-dir")
                    for member in members
                )
        assert Path(str(payload) + ".sha256").is_file()
    assert (
        assembler.verify_external_drive(output, verify_shared_data=True)["ok"] is True
    )


def test_separate_pinned_model_source_replaces_local_model_without_mutating_source(
    prepared_inputs, monkeypatch
):

    fixture = prepared_inputs
    monkeypatch.setattr(
        assembler.shutil, "disk_usage", lambda _path: SimpleNamespace(free=20 << 30)
    )
    separate_model = fixture["tmp_path"] / "verified-model"
    shutil.copytree(fixture["model_root"], separate_model)
    local_marker = fixture["model_root"] / "local-only-cache-note.txt"
    local_marker.write_text("not part of the pinned model", encoding="utf-8")
    output = fixture["tmp_path"] / "drive-with-separate-model"

    assembler.assemble_external_drive(
        apps={fixture["target"]: fixture["app"]},
        ghidra={fixture["target"]: fixture["ghidra"]},
        shared_data=fixture["shared"],
        model_source=separate_model,
        output=output,
        allow_partial=True,
    )

    assert (output / "models" / "brain_model" / "model.safetensors").read_bytes() == (
        separate_model / "model.safetensors"
    ).read_bytes()
    assert not (output / "models" / "brain_model" / local_marker.name).exists()
    assert local_marker.read_text(encoding="utf-8") == "not part of the pinned model"
    assert (
        assembler.verify_external_drive(output, verify_shared_data=True)["ok"] is True
    )


def test_later_memory_changes_only_fail_full_copy_check(prepared_inputs, monkeypatch):
    fixture = prepared_inputs
    monkeypatch.setattr(
        assembler.shutil, "disk_usage", lambda _path: SimpleNamespace(free=20 << 30)
    )
    output = fixture["tmp_path"] / "drive"
    assembler.assemble_external_drive(
        apps={fixture["target"]: fixture["app"]},
        ghidra={fixture["target"]: fixture["ghidra"]},
        shared_data=fixture["shared"],
        output=output,
        allow_partial=True,
    )
    (output / "state" / ".soul.json").write_text(
        "updated by later use", encoding="utf-8"
    )

    assert assembler.verify_external_drive(output)["ok"] is True
    with pytest.raises(assembler.DriveAssemblyError, match="content changed"):
        assembler.verify_external_drive(output, verify_shared_data=True)


def test_full_release_requires_windows_macos_and_linux_targets(
    prepared_inputs, monkeypatch
):
    fixture = prepared_inputs
    monkeypatch.setattr(
        assembler.shutil, "disk_usage", lambda _path: SimpleNamespace(free=20 << 30)
    )
    with pytest.raises(assembler.DriveAssemblyError, match="at least one native macOS"):
        assembler.assemble_external_drive(
            apps={fixture["target"]: fixture["app"]},
            ghidra={fixture["target"]: fixture["ghidra"]},
            shared_data=fixture["shared"],
            output=fixture["tmp_path"] / "incomplete",
        )


def test_frozen_app_inventory_accepts_framework_directory_symlinks(tmp_path):
    app = tmp_path / "app"
    framework = app / "_internal" / "Python.framework"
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

    inventory = builder._file_inventory(app)
    link_entry = next(
        entry for entry in inventory if entry["path"].endswith("/3.11/Resources")
    )
    assert link_entry == {
        "path": "_internal/Python.framework/Versions/3.11/Resources",
        "entry_type": "directory_symlink",
        "symlink_target": "../../Resources",
    }

    assembler._verify_inventory(
        app,
        inventory,
        manifest_name="PORTABLE_BUILD_MANIFEST.json",
        size_keys=("size_bytes",),
    )


def test_drive_inventory_verifies_framework_directory_symlinks(tmp_path):
    drive = tmp_path / "drive"
    framework = (
        drive
        / "apps"
        / "macos-x86_64"
        / "AI_Brain"
        / "_internal"
        / "Python.framework"
    )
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

    inventory = assembler._drive_inventory(drive)
    link_entry = next(
        entry for entry in inventory if entry["path"].endswith("/3.11/Resources")
    )
    assert link_entry == {
        "path": (
            "apps/macos-x86_64/AI_Brain/_internal/Python.framework/"
            "Versions/3.11/Resources"
        ),
        "category": "native_app",
        "entry_type": "directory_symlink",
        "symlink_target": "../../Resources",
    }
    assembler._verify_drive_manifest(
        drive,
        {"files": inventory},
        verify_shared_data=True,
        exact_tree=True,
    )


def test_assembly_requires_the_platform_specific_app_launcher(prepared_inputs):
    fixture = prepared_inputs
    launcher = fixture["app"] / "start_brain.bat"
    launcher.unlink()

    with pytest.raises(
        assembler.DriveAssemblyError, match="platform launcher is missing"
    ):
        assembler._verify_app(fixture["app"], fixture["target"])


def test_capacity_estimate_omits_the_excluded_failed_adapter(prepared_inputs):
    models = prepared_inputs["shared"] / "models"
    adapter_payload = (
        models / "brain_specialist" / "qwen3-0.6b-lora-v0.1" / "large-adapter.bin"
    )
    with adapter_payload.open("wb") as stream:
        stream.truncate(32 << 20)

    whole_size = assembler._estimate_tree_bytes(models)
    release_size = assembler._estimate_tree_bytes(models, exclude={"brain_specialist"})

    assert whole_size >= 32 << 20
    assert release_size < 32 << 20


def test_model_hash_failure_aborts_before_creating_output(prepared_inputs, monkeypatch):
    fixture = prepared_inputs
    (fixture["model_root"] / "tokenizer.json").write_bytes(b"altered")
    output = fixture["tmp_path"] / "no-publish"
    with pytest.raises(
        assembler.DriveAssemblyError, match="shared-data source must contain"
    ):
        assembler.assemble_external_drive(
            apps={fixture["target"]: fixture["app"]},
            ghidra={fixture["target"]: fixture["ghidra"]},
            shared_data=fixture["shared"],
            output=output,
            allow_partial=True,
        )
    assert not output.exists()


def test_unsupported_symlinks_abort_instead_of_following_them(
    prepared_inputs, monkeypatch
):
    fixture = prepared_inputs
    outside = fixture["tmp_path"] / "outside.txt"
    outside.write_text("outside data", encoding="utf-8")
    link = fixture["shared"] / "vault" / "outside.md"
    try:
        link.symlink_to(outside)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")
    monkeypatch.setattr(
        assembler.shutil, "disk_usage", lambda _path: SimpleNamespace(free=20 << 30)
    )
    output = fixture["tmp_path"] / "symlink-rejected"

    with pytest.raises(assembler.DriveAssemblyError, match="symlink is not portable"):
        assembler.assemble_external_drive(
            apps={fixture["target"]: fixture["app"]},
            ghidra={fixture["target"]: fixture["ghidra"]},
            shared_data=fixture["shared"],
            output=output,
            allow_partial=True,
        )
    assert not output.exists()

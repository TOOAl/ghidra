"""Tests for safe native-app packaging and the pinned in-process model contract."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess

import pytest

from tools import build_frozen_app as builder


def test_builder_refuses_to_overwrite_existing_destination(tmp_path):
    destination = tmp_path / "portable-app"
    destination.mkdir()
    sentinel = destination / "preserve.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        builder.build_bundle(destination)

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_builder_refuses_output_inside_source_tree(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    spec = source / "AI_Brain.spec"
    spec.write_text("", encoding="utf-8")
    monkeypatch.setattr(builder, "ROOT", source)
    monkeypatch.setattr(builder, "SPEC", spec)

    with pytest.raises(builder.BundleBuildError, match="outside the AI Brain source"):
        builder.build_bundle(source / "build" / "package")


def test_app_asset_staging_omits_user_data_and_models(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "web").mkdir(parents=True)
    (source / "web" / "index.html").write_text("<html>", encoding="utf-8")
    (source / "config").mkdir()
    (source / "config" / "brain_config.json").write_text("{}", encoding="utf-8")
    (source / "state").mkdir()
    (source / "state" / "private.json").write_text("secret", encoding="utf-8")
    (source / "models").mkdir()
    (source / "models" / "weights.pt").write_bytes(b"private model")
    monkeypatch.setattr(builder, "ROOT", source)

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    builder._copy_assets(bundle)

    assert (bundle / "web" / "index.html").is_file()
    assert (bundle / "config" / "brain_config.json").is_file()
    assert not (bundle / "state").exists()
    assert not (bundle / "models").exists()


def test_pyinstaller_output_staging_preserves_framework_directory_symlinks(tmp_path):
    source = tmp_path / "dist" / "AI_Brain"
    framework = source / "_internal" / "Python.framework"
    resources = framework / "Resources"
    resources.mkdir(parents=True)
    (resources / "fixture.txt").write_text("framework resources", encoding="utf-8")
    version = framework / "Versions" / "3.11"
    version.mkdir(parents=True)
    link = version / "Resources"
    try:
        link.symlink_to("../../Resources", target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")

    destination = tmp_path / "staging" / "AI_Brain"
    destination.parent.mkdir()
    builder._stage_pyinstaller_output(source, destination)

    copied_link = (
        destination
        / "_internal"
        / "Python.framework"
        / "Versions"
        / "3.11"
        / "Resources"
    )
    assert not source.exists()
    assert copied_link.is_symlink()
    assert copied_link.readlink().as_posix() == "../../Resources"
    assert (
        (copied_link / "fixture.txt").read_text(encoding="utf-8")
        == "framework resources"
    )


def test_pyinstaller_output_staging_refuses_to_overwrite(tmp_path):
    source = tmp_path / "dist" / "AI_Brain"
    source.mkdir(parents=True)
    destination = tmp_path / "staging" / "AI_Brain"
    destination.mkdir(parents=True)
    marker = destination / "preserve.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(
        FileExistsError, match="refusing to overwrite staged app output"
    ):
        builder._stage_pyinstaller_output(source, destination)

    assert source.is_dir()
    assert marker.read_text(encoding="utf-8") == "keep"


def test_code_asset_copy_rejects_symbolic_links(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("do not follow", encoding="utf-8")
    try:
        (source / "linked.txt").symlink_to(outside)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"file symlinks are unavailable: {exc}")

    with pytest.raises(builder.BundleBuildError, match="symbolic link"):
        builder._copy_tree_without_links(source, tmp_path / "bundle")


def test_generated_launchers_call_only_the_frozen_app(tmp_path, monkeypatch):
    monkeypatch.setattr(builder.platform, "system", lambda: "Linux")
    builder._write_launchers(tmp_path)

    shell_launcher = (tmp_path / "start_brain.sh").read_text(encoding="utf-8")
    windows_launcher = (tmp_path / "start_brain.bat").read_text(encoding="utf-8")

    assert shell_launcher.startswith("#!/bin/sh\n")
    assert 'exec "$SCRIPT_DIR/AI_Brain"' in shell_launcher
    assert "@NATIVE_LIBRARY_VARIABLE@" not in shell_launcher
    assert "python3" not in shell_launcher.lower()
    assert '[ -L "$SCRIPT_DIR/runtime/tmp" ]' in shell_launcher
    assert '/bin/mkdir "$SCRIPT_DIR/runtime/tmp"' in shell_launcher
    assert '"%~dp0AI_Brain.exe"' in windows_launcher
    assert "python.exe" not in windows_launcher.lower()
    assert 'mkdir "%~dp0runtime\\tmp" >nul 2>&1' in windows_launcher
    assert 'set "TEMP=%~dp0runtime\\tmp"' in windows_launcher
    assert "PATH=%~dp0runtime;%~dp0runtime\\lib" in windows_launcher
    if os.name != "nt":
        check = subprocess.run(
            ["/bin/sh", "-n", str(tmp_path / "start_brain.sh")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, check.stderr

        app = tmp_path / "portable app"
        app.mkdir()
        builder._write_launchers(app)
        executable = app / "AI_Brain"
        executable.write_text(
            "#!/bin/sh\n"
            "printf '%s\\n' \"$TMPDIR\" \"$@\" > \"$APP_ROOT/launch.txt\"\n",
            encoding="utf-8",
        )
        executable.chmod(0o755)
        host_temp = tmp_path / "host-temp"
        host_temp.mkdir()
        env = os.environ.copy()
        env.update({"APP_ROOT": str(app), "PATH": "", "TMPDIR": str(host_temp)})
        run = subprocess.run(
            ["/bin/sh", str(app / "start_brain.sh"), "--portable-probe"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode == 0, run.stderr
        expected_temp = str(app / "runtime" / "tmp")
        assert (app / "runtime" / "tmp").is_dir()
        assert (app / "launch.txt").read_text(encoding="utf-8").splitlines() == [
            expected_temp,
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--portable-probe",
        ]
        assert list(host_temp.iterdir()) == []


def _make_model_fixture(tmp_path, monkeypatch):
    hashes = {}
    model_root = tmp_path / "models" / "brain_model"
    model_root.mkdir(parents=True)
    for name, payload in {
        "model.safetensors": b"fixture-weights",
        "config.json": b"fixture-config",
        "tokenizer.json": b"fixture-tokenizer",
        "tokenizer_config.json": b"fixture-tokenizer-config",
        "LICENSE.txt": b"Apache-2.0 fixture notice",
    }.items():
        (model_root / name).write_bytes(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(builder, "MODEL_FILES_SHA256", hashes)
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
    return model_root


def test_model_package_requires_pinned_manifest_and_file_hashes(tmp_path, monkeypatch):
    model_root = _make_model_fixture(tmp_path, monkeypatch)

    summary = builder._model_package_summary(model_root)

    assert summary["assets_complete"] is True
    assert summary["adapter_included"] is False
    assert summary["source_revision"] == builder.MODEL_REVISION
    assert "models/brain_model/model.safetensors" in summary["model_files"]

    (model_root / "tokenizer.json").write_bytes(b"altered tokenizer")
    damaged = builder._model_package_summary(model_root)
    assert damaged["assets_complete"] is False
    assert damaged["reason"] == "model_hash_mismatch:tokenizer.json"


def test_manifest_does_not_claim_model_inference_without_a_response(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "AI_Brain").write_bytes(b"frozen app placeholder")
    (bundle / "README_PORTABLE.txt").write_text("offline", encoding="utf-8")

    manifest = builder._write_manifest(bundle, smoke_test_passed=True)

    assert manifest["host_python_required_for_core_ui"] is False
    assert manifest["host_package_install_required_for_core_ui"] is False
    assert manifest["optional_external_integrations_bundled"] is False
    assert manifest["smoke_test_passed"] is True
    assert manifest["local_cpu_inference"]["execution_mode"] == "in_process"
    assert manifest["local_cpu_inference"]["separate_model_server_required"] is False
    assert manifest["local_cpu_inference"]["assets_complete"] is False
    assert manifest["local_cpu_inference"]["inference_verified"] is False
    assert "PORTABLE_BUILD_MANIFEST.json" not in {
        item["path"] for item in manifest["files"]
    }
    persisted = json.loads(
        (bundle / "PORTABLE_BUILD_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert persisted["warnings"]


def test_release_build_requires_a_verified_model_before_pyinstaller(tmp_path):
    output = tmp_path / "bundle"

    with pytest.raises(builder.BundleBuildError, match="pinned Qwen3 base model is required"):
        builder.build_bundle(output)

    assert not output.exists()


def test_ui_only_development_build_is_explicitly_opt_in(tmp_path):
    output = tmp_path / "bundle"
    with pytest.raises(builder.BundleBuildError, match="in-process inference dependencies"):
        builder.build_bundle(output, allow_memory_only=True)
    assert not output.exists()

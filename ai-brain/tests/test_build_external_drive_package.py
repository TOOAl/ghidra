"""Safety and native-target contract tests for the local drive builder."""

from __future__ import annotations

import json

import pytest

from tools import build_external_drive_package as local_builder


def test_native_target_maps_platform_aliases(monkeypatch):
    monkeypatch.setattr(local_builder.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(local_builder.platform, "machine", lambda: "aarch64")

    assert local_builder.native_target() == "macos-arm64"


def test_model_download_uses_only_fixed_public_revision_and_allowlist(
    tmp_path, monkeypatch
):
    calls = []

    def fake_run(command, *, label, cwd=local_builder.ROOT, env=None):
        calls.append((command, label, cwd, env))

    monkeypatch.setattr(local_builder, "_run", fake_run)
    python = tmp_path / "venv" / "python"
    work = tmp_path / "work"
    work.mkdir()

    snapshot = local_builder._download_model_snapshot(python, work)

    command, label, cwd, env = calls[0]
    assert snapshot == work / "model-snapshot"
    assert snapshot.is_dir()
    assert local_builder.MODEL_ID in command
    assert local_builder.MODEL_REVISION in command
    assert "token=False" in command[2]
    downloaded_names = set(json.loads(command[-1]))
    assert set(local_builder.MODEL_FILES_SHA256).issubset(downloaded_names)
    assert "LICENSE" in downloaded_names
    assert label.startswith("download pinned public model")
    assert cwd == local_builder.ROOT
    assert env is None


def test_native_target_rejects_unsupported_platform(monkeypatch):
    monkeypatch.setattr(local_builder.platform, "system", lambda: "FreeBSD")
    monkeypatch.setattr(local_builder.platform, "machine", lambda: "x86_64")

    with pytest.raises(
        local_builder.LocalPackageBuildError, match="not a supported build target"
    ):
        local_builder.native_target()


def test_target_paths_reject_duplicates_unknown_tags_and_symlinks(tmp_path):
    artifact = tmp_path / "app"
    artifact.mkdir()
    link = tmp_path / "app-link"
    try:
        link.symlink_to(artifact, target_is_directory=True)
    except (NotImplementedError, OSError):
        link = None

    with pytest.raises(local_builder.LocalPackageBuildError, match="repeats target"):
        local_builder._parse_target_paths(
            [f"linux-x86_64={artifact}", f"linux-x86_64={artifact}"], "--app"
        )
    with pytest.raises(
        local_builder.LocalPackageBuildError, match="unsupported target"
    ):
        local_builder._parse_target_paths([f"freebsd-x86_64={artifact}"], "--app")
    if link is not None:
        with pytest.raises(
            local_builder.LocalPackageBuildError, match="must not be a symlink"
        ):
            local_builder._parse_target_paths([f"linux-x86_64={link}"], "--app")


def test_full_drive_requires_windows_macos_and_linux_native_pairs():
    with pytest.raises(local_builder.LocalPackageBuildError, match="Windows x86_64"):
        local_builder._validate_target_coverage(
            {"linux-x86_64", "macos-arm64"},
            {"linux-x86_64", "macos-arm64"},
            allow_partial=False,
        )
    with pytest.raises(local_builder.LocalPackageBuildError, match="native Linux"):
        local_builder._validate_target_coverage(
            {"windows-x86_64", "macos-arm64"},
            {"windows-x86_64", "macos-arm64"},
            allow_partial=False,
        )


def test_partial_package_requires_matching_app_and_ghidra_pairs():
    with pytest.raises(
        local_builder.LocalPackageBuildError,
        match="each target needs one app and runtime",
    ):
        local_builder._validate_target_coverage(
            {"linux-x86_64"}, {"macos-arm64"}, allow_partial=True
        )
    local_builder._validate_target_coverage(
        {"linux-x86_64"}, {"linux-x86_64"}, allow_partial=True
    )


def test_output_is_new_and_outside_private_data_source(tmp_path):
    shared = tmp_path / "private-source"
    shared.mkdir()
    (shared / "state").mkdir()
    parent = tmp_path / "drive"
    parent.mkdir()

    output = local_builder._normalize_output(parent / "AI_Brain_Portable", shared)
    assert output == parent / "AI_Brain_Portable"

    with pytest.raises(
        local_builder.LocalPackageBuildError, match="must not be inside"
    ):
        local_builder._normalize_output(shared / "package", shared)
    (parent / "existing").mkdir()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        local_builder._normalize_output(parent / "existing", shared)


def test_local_build_refuses_live_private_data_before_creating_workspace(
    tmp_path, monkeypatch
):
    shared = tmp_path / "private-source"
    (shared / "state").mkdir(parents=True)
    (shared / "state" / "memory.json").write_text("{}", encoding="utf-8")
    drive = tmp_path / "drive"
    drive.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    monkeypatch.setattr(local_builder, "native_target", lambda: "linux-x86_64")

    with pytest.raises(local_builder.LocalPackageBuildError, match="Stop all AI Brain"):
        local_builder.build_external_drive_package(
            output=drive / "package",
            shared_data=shared,
            allow_partial=True,
            work_parent=scratch,
        )

    assert list(scratch.iterdir()) == []
    assert not (drive / "package").exists()


def test_full_build_rejects_missing_native_platform_artifacts_before_download(
    tmp_path, monkeypatch
):
    shared = tmp_path / "private-source"
    shared.mkdir()
    drive = tmp_path / "drive"
    drive.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    monkeypatch.setattr(local_builder, "native_target", lambda: "linux-x86_64")

    with pytest.raises(local_builder.LocalPackageBuildError, match="Windows x86_64"):
        local_builder.build_external_drive_package(
            output=drive / "package",
            shared_data=shared,
            allow_partial=False,
            confirm_data_quiesced=True,
            work_parent=scratch,
        )

    assert list(scratch.iterdir()) == []
    assert not (drive / "package").exists()

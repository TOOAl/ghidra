"""Portable root and drive-local temporary-path contracts."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

from brain_engine import portable_paths


def test_source_application_root_is_entrypoint_parent(tmp_path):
    entry = tmp_path / "run_brain.py"
    entry.write_text("", encoding="utf-8")

    assert portable_paths.application_root(entry) == tmp_path.resolve()


def test_source_application_root_handles_engine_modules(tmp_path):
    engine = tmp_path / "brain_engine"
    engine.mkdir()
    module = engine / "config_loader.py"
    module.write_text("", encoding="utf-8")

    assert portable_paths.application_root(module) == tmp_path.resolve()
    assert portable_paths.application_package_root(module) == tmp_path.resolve()


def test_frozen_nested_app_keeps_code_assets_separate_from_shared_data_root(
    tmp_path, monkeypatch
):
    drive = tmp_path / "external-drive"
    app = drive / "apps" / "macos-arm64" / "AI_Brain"
    app.mkdir(parents=True)
    executable = app / "AI_Brain"
    executable.write_text("frozen", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setenv("AI_BRAIN_DATA_ROOT", str(drive))

    assert portable_paths.application_root("/bundle/_internal/launch_brain.py") == drive.resolve()
    assert portable_paths.application_package_root("/bundle/_internal/launch_brain.py") == app.resolve()


def test_root_launchers_use_tagged_python_runtime_fallbacks():
    brain = Path(__file__).resolve().parents[1]
    unix_launcher = (brain / "start_mac_linux.sh").read_text(encoding="utf-8")
    windows_launcher = (brain / "start_windows.bat").read_text(encoding="utf-8")

    assert '"$PYTHON_RUNTIME/bin/python3"' in unix_launcher
    assert "runtime\\python\\windows-x86_64" in windows_launcher
    assert 'set "BUNDLED_PY=%PYTHON_RUNTIME%\\bin\\python.exe"' in windows_launcher
    frozen_branch = windows_launcher.split("\n:run_frozen_app\n", 1)[1].split(
        "\n:try_cpu_environment\n", 1
    )[0]
    assert 'set "PYTHONHOME="' in frozen_branch
    assert "call :start_browser_monitor" in frozen_branch
    assert 'set "JAVA_HOME="' in frozen_branch
    assert 'set "GHIDRA_INSTALL_DIR="' in frozen_branch
    assert 'set "GHIDRA_PYTHON="' in frozen_branch
    assert 'set "GHIDRA_WORKER="' in frozen_branch

    unix_frozen_branch = unix_launcher.split('if [ -x "$OFFLINE_APP" ]', 1)[1].split(
        '    if [ -d "$OFFLINE_APP_DIR" ]', 1
    )[0]
    assert "GHIDRA_INSTALL_DIR" in unix_frozen_branch
    assert "GHIDRA_PYTHON GHIDRA_WORKER" in unix_frozen_branch
    assert 'exec sh "$OFFLINE_LAUNCHER" "$@"' in unix_frozen_branch


def test_unix_frozen_launcher_preserves_explicit_shared_data_root():
    brain = Path(__file__).resolve().parents[1]
    launcher = (brain / "start_mac_linux.sh").read_text(encoding="utf-8")

    assert 'export AI_BRAIN_DATA_ROOT="$SCRIPT_DIR"' in launcher
    assert "OLLAMA_MODELS" not in launcher
    assert launcher.index("export AI_BRAIN_DATA_ROOT=") < launcher.index(
        'if [ -n "$PLATFORM_TAG" ]'
    )


def test_external_drive_app_reads_and_writes_shared_data_root(tmp_path, monkeypatch):
    drive = tmp_path / "external-drive"
    apps = drive / "apps" / "macos-arm64" / "AI_Brain"
    apps.mkdir(parents=True)
    executable = apps / "AI_Brain"
    executable.write_text("frozen", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setenv("AI_BRAIN_DATA_ROOT", str(drive))

    assert portable_paths.application_root("/bundle/launch_brain.py") == drive.resolve()


def test_invalid_external_drive_data_root_fails_closed(tmp_path, monkeypatch):
    missing = tmp_path / "not-mounted"
    monkeypatch.setenv("AI_BRAIN_DATA_ROOT", str(missing))

    with pytest.raises(portable_paths.PortablePathError, match="AI_BRAIN_DATA_ROOT"):
        portable_paths.application_root("/bundle/launch_brain.py")


def test_frozen_nested_platform_app_uses_shared_drive_root(tmp_path, monkeypatch):
    drive = tmp_path / "external-drive"
    app = drive / "apps" / "macos-arm64" / "AI_Brain"
    app.mkdir(parents=True)
    executable = app / "AI_Brain"
    executable.write_text("frozen", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.delenv("AI_BRAIN_DATA_ROOT", raising=False)

    assert portable_paths.application_root("/bundle/launch_brain.py") == drive.resolve()


def test_frozen_application_root_is_executable_parent(tmp_path, monkeypatch):
    app = tmp_path / "portable"
    app.mkdir()
    executable = app / "AI_Brain"
    executable.write_text("frozen", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))

    assert (
        portable_paths.application_root("/not/on/drive/run_brain.py") == app.resolve()
    )


def test_frozen_config_loader_reads_config_beside_executable(tmp_path, monkeypatch):
    from brain_engine.config_loader import ConfigLoader

    app = tmp_path / "portable"
    config = app / "config" / "brain_config.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"model": {"vocab_size": 17}}', encoding="utf-8")
    executable = app / "AI_Brain"
    executable.write_text("frozen", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))

    loader = ConfigLoader(auto_reload=False)

    assert loader.config_path == config
    assert loader.get_int("model", "vocab_size") == 17


def test_frozen_temp_and_native_libraries_are_drive_local(tmp_path, monkeypatch):
    app = tmp_path / "portable"
    runtime = app / "runtime"
    (runtime / "lib").mkdir(parents=True)
    (runtime / "bin").mkdir()
    (app / "_internal").mkdir()
    monkeypatch.setenv("TMPDIR", "/host/tmp")
    monkeypatch.setenv("TEMP", "/host/temp")
    monkeypatch.setenv("TMP", "/host/tmp")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/host/lib")
    # configure_portable_temp intentionally replaces PATH in frozen mode;
    # register the original value so the test does not leak its child-process
    # environment into the rest of the pytest session.
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    previous_tempdir = tempfile.tempdir
    try:
        result = portable_paths.configure_portable_temp(app, frozen=True)

        assert result == (runtime / "tmp").resolve()
        assert all(os.environ[key] == str(result) for key in ("TMPDIR", "TEMP", "TMP"))
        assert tempfile.tempdir == str(result)
        expected_library_dirs = [
            str(runtime),
            str(runtime / "lib"),
            str(runtime / "bin"),
            str(app / "_internal"),
        ]
        if os.name == "nt":
            variable = "PATH"
            system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
            if system_root:
                expected_library_dirs.append(str(Path(system_root) / "System32"))
        else:
            variable = (
                "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
            )
        assert os.environ[variable].split(os.pathsep) == expected_library_dirs
        if os.name != "nt":
            assert os.environ["PATH"].split(os.pathsep) == expected_library_dirs
        assert list(result.iterdir()) == []
    finally:
        tempfile.tempdir = previous_tempdir


def test_source_run_does_not_override_host_temp(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", "/host/tmp")
    assert portable_paths.configure_portable_temp(tmp_path, frozen=False) is None
    assert os.environ["TMPDIR"] == "/host/tmp"


def test_frozen_temp_refuses_runtime_symlink(tmp_path):
    app = tmp_path / "portable"
    app.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (app / "runtime").symlink_to(outside, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")

    with pytest.raises(portable_paths.PortablePathError, match="symlink"):
        portable_paths.configure_portable_temp(app, frozen=True)


def test_frozen_run_bridges_into_ui_in_process(monkeypatch, capsys):
    from types import ModuleType

    import run_brain

    fake_ui = ModuleType("launch_brain")
    received = []

    def fake_main(argv):
        received.append(argv)

    fake_ui.main = fake_main  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "launch_brain", fake_ui)
    monkeypatch.setattr(run_brain.sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        run_brain,
        "runtime_report",
        lambda _root: {
            "request_candidate": False,
            "cpu_start_candidate": False,
            "native_engine_started": False,
            "model_request_sent": False,
            "inference_verified": False,
            "cpu_runtime_plan": {"status": "memory_fallback"},
        },
    )

    result = run_brain.main(["--host", "127.0.0.1", "--port", "18765"])

    assert result == 0
    assert received == [["--host", "127.0.0.1", "--port", "18765"]]
    assert '"native_engine_started": false' in capsys.readouterr().out

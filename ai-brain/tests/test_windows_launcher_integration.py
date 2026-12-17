"""Native cmd.exe smoke test for Windows launcher argument/exit propagation."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.name != "nt", reason="requires native Windows cmd.exe")
def test_batch_launcher_forwards_args_model_path_and_child_exit_code(tmp_path):
    command_processor = shutil.which("cmd.exe")
    assert command_processor is not None

    fixture = tmp_path / "portable brain with spaces"
    fixture.mkdir()
    shutil.copyfile(ROOT / "start_brain.bat", fixture / "start_brain.bat")
    shutil.copyfile(ROOT / "start_windows.bat", fixture / "start_windows.bat")
    (fixture / "run_brain.py").write_text("# fixture\n", encoding="utf-8")

    arg_log = fixture / "launcher-args.txt"
    fake_python = fixture / "py.bat"
    invoker = tmp_path / "invoke.cmd"
    assert " " not in str(invoker), "cmd.exe smoke runner path must be unquoted"
    fake_python.write_text(
        "@echo off\r\n"
        'if "%~1"=="-3" if "%~2"=="-c" exit /b 0\r\n'
        '>>"%ARG_LOG%" echo ARGS=%*\r\n'
        '>>"%ARG_LOG%" echo OLLAMA_MODELS=%OLLAMA_MODELS%\r\n'
        "exit /b 23\r\n",
        encoding="ascii",
    )
    launcher = fixture / "start_brain.bat"
    invoker.write_text(
        "@echo off\r\n"
        f'call "{launcher}" --check-runtime "value with spaces"\r\n'
        "exit /b %errorlevel%\r\n",
        encoding="ascii",
    )

    def launch(model_path: str | None) -> tuple[int, list[str]]:
        arg_log.unlink(missing_ok=True)
        env = os.environ.copy()
        env["PATH"] = str(fixture) + os.pathsep + env.get("PATH", "")
        env["ARG_LOG"] = str(arg_log)
        env["AI_BRAIN_DISABLE_AUTO_BROWSER"] = "1"
        if model_path is None:
            env.pop("OLLAMA_MODELS", None)
        else:
            env["OLLAMA_MODELS"] = model_path
        result = subprocess.run(
            [command_processor, "/d", "/c", str(invoker)],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        lines = arg_log.read_text(encoding="utf-8").splitlines()
        return result.returncode, lines

    explicit_model_path = r"E:\User Models\ollama"
    code, lines = launch(explicit_model_path)
    assert code == 23
    args_line = next(line for line in lines if line.startswith("ARGS="))
    assert f'"{fixture / "run_brain.py"}"' in args_line
    assert "--host 127.0.0.1 --port 8765 --check-runtime" in args_line
    assert '"value with spaces"' in args_line
    assert f"OLLAMA_MODELS={explicit_model_path}" in lines

    code, lines = launch(None)
    assert code == 23
    default_model_path = str(fixture / "models")
    assert f"OLLAMA_MODELS={default_model_path}" in lines


@pytest.mark.skipif(os.name != "nt", reason="requires native Windows cmd.exe")
def test_external_drive_launcher_calls_frozen_app_wrapper(tmp_path):
    command_processor = shutil.which("cmd.exe")
    assert command_processor is not None

    fixture = tmp_path / "portable drive with spaces"
    app = fixture / "apps" / "windows-x86_64" / "AI_Brain"
    app.mkdir(parents=True)
    shutil.copyfile(ROOT / "start_windows.bat", fixture / "start_windows.bat")
    (app / "AI_Brain.exe").write_bytes(b"stub executable; wrapper is intercepted")
    app_launcher = app / "start_brain.bat"
    app_launcher.write_bytes(
        b"@echo off\r\n"
        b'>>"%ARG_LOG%" echo ARGS=%*\r\n'
        b'>>"%ARG_LOG%" echo DATA_ROOT=%AI_BRAIN_DATA_ROOT%\r\n'
        b'>>"%ARG_LOG%" echo JAVA_HOME=%JAVA_HOME%\r\n'
        b"exit /b 29\r\n"
    )
    shared_root = fixture / "shared data root"
    arg_log = fixture / "frozen-launcher-args.txt"
    invoker = tmp_path / "invoke_frozen.cmd"
    assert " " not in str(invoker), "cmd.exe smoke runner path must be unquoted"
    invoker.write_bytes(
        b"@echo off\r\n"
        + b'set "AI_BRAIN_DISABLE_AUTO_BROWSER=1"\r\n'
        + f'set "ARG_LOG={arg_log}"\r\n'.encode("ascii")
        + f'set "AI_BRAIN_DATA_ROOT={shared_root}"\r\n'.encode("ascii")
        + b'set "JAVA_HOME=C:\\host\\jdk"\r\n'
        + f'call "{fixture / "start_windows.bat"}" --check-runtime "value with spaces"\r\n'.encode("ascii")
        + b"exit /b %errorlevel%\r\n"
    )

    result = subprocess.run(
        [command_processor, "/d", "/c", str(invoker)],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 29, result.stderr
    lines = arg_log.read_text(encoding="utf-8").splitlines()
    args_line = next(line for line in lines if line.startswith("ARGS="))
    assert "--check-runtime" in args_line
    assert '"value with spaces"' in args_line
    assert f"DATA_ROOT={shared_root}" in lines
    assert "JAVA_HOME=" in lines

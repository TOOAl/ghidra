"""Regression checks for the legacy portable launcher shim."""

from __future__ import annotations

import subprocess
import sys
from io import BytesIO, TextIOWrapper
from pathlib import Path
from types import ModuleType

import portable_launcher
import run_brain

ROOT = Path(__file__).resolve().parents[1]


def test_portable_launcher_delegates_args_to_shared_entry(monkeypatch):
    received: list[list[str] | None] = []
    fake_entry = ModuleType("run_brain")

    def fake_main(argv: list[str] | None) -> int:
        received.append(argv)
        return 0

    fake_entry.main = fake_main  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "run_brain", fake_entry)

    argv = ["--host", "127.0.0.1", "--port", "18765"]
    result = portable_launcher.main(argv)

    assert result == 0
    assert received == [argv]


def test_portable_launcher_reports_missing_shared_entry(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "run_brain", None)

    result = portable_launcher.main(["--port", "18765"])

    stderr = capsys.readouterr().err
    assert result == 2
    assert "Cannot load the shared startup entry point" in stderr
    assert "run_brain.py" in stderr


def test_console_output_escapes_glyphs_unavailable_in_legacy_encodings(monkeypatch):
    stdout_bytes = BytesIO()
    stderr_bytes = BytesIO()
    stdout = TextIOWrapper(stdout_bytes, encoding="cp1252", errors="strict")
    stderr = TextIOWrapper(stderr_bytes, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    run_brain._configure_console_output()
    print("🧠 Portable Brain")
    print("⚠️ diagnostic", file=sys.stderr)
    stdout.flush()
    stderr.flush()

    assert (
        stdout_bytes.getvalue().decode("cp1252") == r"\U0001f9e0 Portable Brain" + "\n"
    )
    assert stderr_bytes.getvalue().decode("cp1252") == r"\u26a0\ufe0f diagnostic" + "\n"


def test_stdlib_imports_do_not_eagerly_load_torch():
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys; import brain_engine; import portable_launcher; "
            "import run_brain; import launch_brain; "
            "assert brain_engine.calibration.RuleConfidenceCalibrator; "
            "assert 'torch' not in sys.modules",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr

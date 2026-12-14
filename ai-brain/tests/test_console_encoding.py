"""Regression tests for Unicode-safe Windows CLI output."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import console_encoding  # noqa: E402


class _RecordingStream:
    def __init__(self) -> None:
        self.options = None

    def reconfigure(self, **options) -> None:
        self.options = options


class ConsoleEncodingTests(unittest.TestCase):
    def test_cp1252_console_and_child_python_are_switched_to_utf8(self):
        stdout = _RecordingStream()
        stderr = _RecordingStream()
        with (
            patch.object(console_encoding.sys, "stdout", stdout),
            patch.object(console_encoding.sys, "stderr", stderr),
            patch.object(console_encoding.os, "name", "nt"),
            patch.dict(
                os.environ,
                {"PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"},
            ),
        ):
            console_encoding.configure_console_encoding()
            self.assertEqual("1", os.environ["PYTHONUTF8"])
            self.assertEqual("utf-8", os.environ["PYTHONIOENCODING"])

        expected = {"encoding": "utf-8", "errors": "backslashreplace"}
        self.assertEqual(expected, stdout.options)
        self.assertEqual(expected, stderr.options)

    def test_streams_without_reconfigure_are_supported(self):
        with (
            patch.object(console_encoding.sys, "stdout", object()),
            patch.object(console_encoding.sys, "stderr", object()),
        ):
            console_encoding.configure_console_encoding()


if __name__ == "__main__":
    unittest.main(verbosity=2)

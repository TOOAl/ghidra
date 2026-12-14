"""Small UTF-8 console adapter for command-line tools on Windows.

Windows Python may inherit a legacy code page such as CP1252 while these tools
emit Korean diagnostics and Unicode status markers. Reconfigure only when the
stream supports it; byte-oriented pipes and custom wrappers remain untouched.
"""
from __future__ import annotations

import os
import sys
from typing import TextIO


def _set_utf8(stream: TextIO) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if not callable(reconfigure):
        return
    try:
        reconfigure(encoding="utf-8", errors="backslashreplace")
    except (OSError, ValueError):
        # Some embedded consoles expose reconfigure but do not permit changing
        # the codec. In that case, callers still fail safely at their own boundary.
        pass


def configure_console_encoding() -> None:
    """Make stdout/stderr safe for Unicode even under legacy Windows code pages."""
    if os.name == "nt":
        # Keep nested Python/PyInstaller processes from inheriting CP1252 too.
        os.environ["PYTHONUTF8"] = "1"
        os.environ["PYTHONIOENCODING"] = "utf-8"
    _set_utf8(sys.stdout)
    _set_utf8(sys.stderr)

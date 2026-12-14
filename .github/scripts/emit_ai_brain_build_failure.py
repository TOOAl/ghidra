#!/usr/bin/env python3
"""Expose a short, sanitized tail of a failed native-build log as a check annotation."""

from __future__ import annotations

import argparse
import re
import sys
from collections import deque
from pathlib import Path

_SECRET_PATTERNS = (
    re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)


def _annotation_escape(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def summarize(log_path: Path, *, line_count: int = 24) -> str:
    if log_path.is_symlink() or not log_path.is_file():
        return f"native build failed; diagnostic log was not created at {log_path.name}"
    tail: deque[str] = deque(maxlen=line_count)
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as stream:
            tail.extend(stream)
    except OSError as exc:
        return f"native build failed; diagnostic log could not be read: {exc}"
    cleaned = []
    for line in tail:
        line = line.rstrip("\r\n")
        for pattern in _SECRET_PATTERNS:
            line = pattern.sub("[REDACTED]", line)
        cleaned.append(line[:1200])
    if not any(cleaned):
        return "native build failed; diagnostic log was empty"
    return "Last native build log lines (tokens redacted):\n" + "\n".join(cleaned)


def _configure_action_output() -> None:
    """Write GitHub workflow commands as UTF-8 on legacy Windows consoles."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (OSError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _configure_action_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "log", type=Path, help="temporary log from the native build step"
    )
    args = parser.parse_args(argv)
    message = _annotation_escape(summarize(args.log))
    print(f"::error title=AI Brain native build failure::{message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

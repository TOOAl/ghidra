#!/usr/bin/env python3
"""Compatibility shim for callers that used the legacy launcher filename."""
from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Delegate to the shared startup contract without re-parsing arguments."""
    try:
        from run_brain import main as shared_main
    except ImportError as exc:
        print(
            f"[AI Brain] Cannot load the shared startup entry point: {exc}",
            file=sys.stderr,
        )
        print("[AI Brain] Check that run_brain.py is present beside this file.", file=sys.stderr)
        return 2
    return shared_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())

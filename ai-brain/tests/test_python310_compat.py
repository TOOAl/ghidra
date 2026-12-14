"""Exercise Python 3.10 fallbacks while running on a newer interpreter."""
from __future__ import annotations

import ast
import dataclasses  # Load before substituting enum to keep stdlib imports intact.
import importlib.util
import sys
from enum import Enum
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "brain_engine" / "self_learning" / "conflict_resolver.py"


def test_conflict_enums_fall_back_when_enum_strenum_is_unavailable(monkeypatch):
    assert dataclasses.dataclass is not None
    enum_without_strenum = ModuleType("enum")
    enum_without_strenum.Enum = Enum  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location("compat_conflict_resolver", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)

    monkeypatch.setitem(sys.modules, "enum", enum_without_strenum)
    monkeypatch.setitem(sys.modules, spec.name, module)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)

    strategy = module.ConflictStrategy.NEWEST_TIMESTAMP
    assert isinstance(strategy, str)
    assert strategy == "newest_timestamp"
    assert str(strategy) == "newest_timestamp"


def test_portable_python_sources_parse_with_python310_grammar():
    source_roots = (ROOT / "brain_engine", ROOT / "tools", ROOT / "tests")
    source_files = {
        path
        for root in source_roots
        for path in root.rglob("*.py")
        if path.is_file()
    }
    source_files.update(
        ROOT / name
        for name in (
            "run_brain.py",
            "portable_launcher.py",
            "launch_brain.py",
            "build_portable_bundle.py",
        )
        if (ROOT / name).is_file()
    )

    for path in sorted(source_files):
        ast.parse(
            path.read_text(encoding="utf-8"),
            filename=str(path),
            feature_version=(3, 10),
        )

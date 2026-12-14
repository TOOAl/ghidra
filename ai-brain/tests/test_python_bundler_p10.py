"""
Phase 10: Python Bundler tests.

Tests portable Python runtime detection and bundling for external hard drive
deployment.
"""

import sys
import tempfile
from pathlib import Path

from brain_engine.ghidra_learning.python_bundler import (
    BundlingResult,
    MIN_PYTHON_VERSION,
    PortablePythonBundler,
    PythonRuntimeDetector,
    PythonRuntimeInfo,
    detect_portable_python,
)


# ---------------------------------------------------------------------------
# PythonRuntimeInfo tests
# ---------------------------------------------------------------------------


def test_python_runtime_info_to_dict() -> None:
    """PythonRuntimeInfo serializes correctly."""
    info = PythonRuntimeInfo(
        executable="/usr/bin/python3",
        version=(3, 11, 2),
        is_portable=False,
        is_embedded=False,
        supports_venv=True,
        notes=["system python"],
    )
    d = info.to_dict()
    assert d["executable"] == "/usr/bin/python3"
    assert d["version"] == "3.11.2"
    assert d["is_portable"] is False
    assert d["supports_venv"] is True


# ---------------------------------------------------------------------------
# PythonRuntimeDetector tests
# ---------------------------------------------------------------------------


def test_detector_detect_system_python() -> None:
    """Detector finds the current system Python."""
    detector = PythonRuntimeDetector()
    info = detector.detect_system_python()
    assert info is not None
    assert info.executable == sys.executable  # type: ignore[name-defined]
    assert info.version[:2] >= MIN_PYTHON_VERSION


def test_detector_get_best_runtime() -> None:
    """get_best_runtime returns a usable runtime."""
    detector = PythonRuntimeDetector()
    best = detector.get_best_runtime()
    assert best is not None
    assert best.version[:2] >= MIN_PYTHON_VERSION


def test_detector_parse_version() -> None:
    """Version parsing works for various formats."""
    detector = PythonRuntimeDetector()
    assert detector._parse_version("Python 3.11.2") == (3, 11, 2)
    assert detector._parse_version("3.10.0") == (3, 10, 0)
    assert detector._parse_version("unknown") == (0, 0, 0)


# ---------------------------------------------------------------------------
# PortablePythonBundler tests
# ---------------------------------------------------------------------------


def test_bundler_create_and_bundle() -> None:
    """Bundler creates target dir and bundles (or reports system Python)."""
    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "portable_python"
        bundler = PortablePythonBundler(target)
        result = bundler.bundle()

        assert isinstance(result, BundlingResult)
        # May succeed (system Python copied) or fail gracefully
        if result.success:
            assert result.python_executable is not None
            assert result.bundle_path is not None
        else:
            assert result.error_message != ""


def test_bundler_find_bundled_python_none_when_empty() -> None:
    """_find_bundled_python returns None when target dir is empty."""
    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "portable_python"
        bundler = PortablePythonBundler(target)
        assert bundler._find_bundled_python() is None


def test_bundler_create_launcher_script() -> None:
    """create_launcher_script generates a launcher file."""
    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "portable_python"
        bundler = PortablePythonBundler(target)
        bundler.bundle()

        launcher_path = bundler.create_launcher_script(Path.cwd())
        assert launcher_path is not None
        assert Path(launcher_path).exists()


def test_detect_portable_python_returns_runtime() -> None:
    """detect_portable_python returns a usable runtime or None."""
    info = detect_portable_python()
    # On CI/test host, system Python should be available
    assert info is None or info.version[:2] >= MIN_PYTHON_VERSION

"""
Phase 14: Batch Analyzer tests.

Tests multi-file batch analysis functionality.
"""

import tempfile
from pathlib import Path

from brain_engine.ghidra_learning.batch_analyzer import (
    BatchAnalyzer,
    BatchFileResult,
    BatchJob,
    BatchStats,
    create_batch_analyzer,
)

# ---------------------------------------------------------------------------
# Data model tests
# ---------------------------------------------------------------------------


def test_batch_file_result_to_dict() -> None:
    """BatchFileResult serializes correctly."""
    r = BatchFileResult(
        file_path="/test.exe",
        file_hash="abc123",
        status="completed",
        error_message="",
        latency_ms=45.5,
    )
    d = r.to_dict()
    assert d["file_path"] == "/test.exe"
    assert d["file_hash"] == "abc123"
    assert d["status"] == "completed"
    assert d["latency_ms"] == 45.5


def test_batch_job_progress() -> None:
    """BatchJob progress_percent calculates correctly."""
    job = BatchJob(
        job_id="batch_000001",
        files=["a.exe", "b.exe", "c.exe"],
    )
    assert job.progress_percent == 0.0

    job.file_results = [
        BatchFileResult(file_path="a.exe", file_hash="h1", status="completed"),
        BatchFileResult(file_path="b.exe", file_hash="h2", status="failed"),
    ]
    assert abs(job.progress_percent - (2 / 3) * 100) < 0.01


def test_batch_job_to_dict() -> None:
    """BatchJob serializes correctly."""
    job = BatchJob(
        job_id="batch_000001",
        files=["a.exe"],
        status="running",
    )
    d = job.to_dict()
    assert d["job_id"] == "batch_000001"
    assert d["status"] == "running"


def test_batch_stats_to_dict() -> None:
    """BatchStats serializes correctly."""
    s = BatchStats(total_jobs=5, completed_jobs=3)
    d = s.to_dict()
    assert d["total_jobs"] == 5
    assert d["completed_jobs"] == 3


# ---------------------------------------------------------------------------
# BatchAnalyzer tests
# ---------------------------------------------------------------------------


def test_analyzer_creation() -> None:
    """BatchAnalyzer is created with state dir."""
    with tempfile.TemporaryDirectory() as td:
        analyzer = create_batch_analyzer(state_dir=Path(td))
        assert analyzer is not None


def test_create_job() -> None:
    """create_job returns a job_id and starts processing."""
    with tempfile.TemporaryDirectory() as td:
        analyzer = create_batch_analyzer(state_dir=Path(td))
        job_id = analyzer.create_job(["/nonexistent.exe"])
        assert job_id is not None
        assert job_id.startswith("batch_")

        job = analyzer.get_job(job_id)
        assert job is not None
        assert job.job_id == job_id


def test_get_all_jobs() -> None:
    """get_all_jobs returns list."""
    with tempfile.TemporaryDirectory() as td:
        analyzer = create_batch_analyzer(state_dir=Path(td))
        analyzer.create_job(["a.exe"])
        analyzer.create_job(["b.exe"])
        jobs = analyzer.get_all_jobs()
        assert len(jobs) == 2


def test_cancel_job() -> None:
    """cancel_job works on pending jobs."""
    with tempfile.TemporaryDirectory() as td:
        analyzer = create_batch_analyzer(state_dir=Path(td))
        job_id = analyzer.create_job(["a.exe"])
        assert analyzer.cancel_job(job_id) is True
        job = analyzer.get_job(job_id)
        assert job.status == "cancelled"


def test_cancel_completed_job_fails() -> None:
    """cancel_job returns False for already completed jobs."""
    with tempfile.TemporaryDirectory() as td:
        analyzer = create_batch_analyzer(state_dir=Path(td))
        job_id = analyzer.create_job(["a.exe"])
        # Manually mark as completed
        job = analyzer.get_job(job_id)
        job.status = "completed"
        assert analyzer.cancel_job(job_id) is False


def test_get_stats() -> None:
    """get_stats returns BatchStats."""
    with tempfile.TemporaryDirectory() as td:
        analyzer = create_batch_analyzer(state_dir=Path(td))
        stats = analyzer.get_stats()
        assert isinstance(stats, BatchStats)
        assert stats.total_jobs == 0


def test_register_job_callback() -> None:
    """Job callback registration works."""
    with tempfile.TemporaryDirectory() as td:
        analyzer = create_batch_analyzer(state_dir=Path(td))
        calls = []
        analyzer.register_job_callback(lambda j: calls.append(j))
        assert len(analyzer._job_callbacks) == 1


def test_create_batch_analyzer_factory() -> None:
    """Factory function works."""
    with tempfile.TemporaryDirectory() as td:
        a = create_batch_analyzer(state_dir=Path(td))
        assert isinstance(a, BatchAnalyzer)

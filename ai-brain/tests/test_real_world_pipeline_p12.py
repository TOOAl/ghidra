"""
Phase 12: Real World Pipeline tests.

Tests the pipeline connecting real binary analysis to evolution loop.
"""

import tempfile
from pathlib import Path
from types import SimpleNamespace

from brain_engine.ghidra_learning.real_world_pipeline import (
    AnalysisResult,
    QualityMetrics,
    RealWorldPipeline,
    create_real_world_pipeline,
)

# ---------------------------------------------------------------------------
# AnalysisResult tests
# ---------------------------------------------------------------------------


def test_analysis_result_to_dict() -> None:
    """AnalysisResult serializes correctly."""
    r = AnalysisResult(
        file_path="/test/binary.exe",
        file_hash="abc123",
        analysis_type="dataflow",
        confidence=0.8,
        completeness=0.7,
        accuracy=0.56,
        latency_ms=45.0,
    )
    d = r.to_dict()
    assert d["file_path"] == "/test/binary.exe"
    assert d["file_hash"] == "abc123"
    assert d["confidence"] == 0.8


# ---------------------------------------------------------------------------
# QualityMetrics tests
# ---------------------------------------------------------------------------


def test_quality_metrics_overall_score() -> None:
    """QualityMetrics overall_score is correct."""
    m = QualityMetrics(
        avg_confidence=0.8,
        avg_completeness=0.7,
        avg_accuracy=0.6,
        avg_latency_ms=50.0,
        total_analyses=10,
        successful_analyses=8,
        failed_analyses=2,
    )
    score = m.overall_score()
    assert 0.0 <= score <= 1.0
    # Expected: 0.8*0.4 + 0.7*0.3 + 0.6*0.3 = 0.32 + 0.21 + 0.18 = 0.71
    assert abs(score - 0.71) < 0.001


def test_quality_metrics_empty() -> None:
    """Empty QualityMetrics has zero scores."""
    m = QualityMetrics(
        avg_confidence=0.0,
        avg_completeness=0.0,
        avg_accuracy=0.0,
        avg_latency_ms=0.0,
        total_analyses=0,
        successful_analyses=0,
        failed_analyses=0,
    )
    assert m.overall_score() == 0.0


# ---------------------------------------------------------------------------
# RealWorldPipeline tests
# ---------------------------------------------------------------------------


def test_pipeline_creation() -> None:
    """RealWorldPipeline is created with state dir."""
    with tempfile.TemporaryDirectory() as td:
        pipeline = create_real_world_pipeline(state_dir=Path(td))
        assert pipeline is not None


def test_analyze_nonexistent_file() -> None:
    """Analyzing nonexistent file returns empty list."""
    with tempfile.TemporaryDirectory() as td:
        pipeline = create_real_world_pipeline(state_dir=Path(td))
        results = pipeline.analyze_binary(Path(td) / "nonexistent.exe")
        assert results == []


def test_python_fallback_is_not_reported_as_ghidra(tmp_path, monkeypatch) -> None:
    binary = tmp_path / "sample.bin"
    binary.write_bytes(b"sample")
    pipeline = RealWorldPipeline(state_dir=tmp_path / "state")
    ghidra_fallback = SimpleNamespace(
        success=True,
        ghidra_used=False,
        confidence=0.4,
        completeness=0.5,
        accuracy=0.2,
        latency_ms=8.0,
        details={"ghidra_fallback_reason": "receipt missing"},
    )
    monkeypatch.setattr(
        pipeline.ghidra_connector, "is_ghidra_available", lambda: True
    )
    monkeypatch.setattr(
        pipeline.ghidra_connector,
        "analyze_binary",
        lambda **_kwargs: ghidra_fallback,
    )
    fallback_types = []

    def run_single(_path, file_hash, analysis_type, _start_time):
        fallback_types.append(analysis_type)
        return AnalysisResult(
            file_path=str(binary),
            file_hash=file_hash,
            analysis_type=analysis_type,
            confidence=0.5,
            completeness=0.5,
            accuracy=0.25,
            latency_ms=1.0,
            details={"ghidra_used": False},
        )

    monkeypatch.setattr(pipeline, "_run_single_analysis", run_single)
    monkeypatch.setattr(pipeline, "_feed_quality_to_evolution", lambda _results: None)

    results = pipeline.analyze_binary(
        binary, analysis_types=["disassembly", "dataflow"]
    )

    assert fallback_types == ["disassembly", "dataflow"]
    assert [result.analysis_type for result in results] == fallback_types
    assert all(result.details["ghidra_used"] is False for result in results)


def test_get_quality_metrics_empty() -> None:
    """Quality metrics with no analyses returns zeros."""
    with tempfile.TemporaryDirectory() as td:
        pipeline = create_real_world_pipeline(state_dir=Path(td))
        metrics = pipeline.get_quality_metrics()
        assert metrics.total_analyses == 0
        assert metrics.overall_score() == 0.0


def test_get_recent_analyses() -> None:
    """get_recent_analyses returns list."""
    with tempfile.TemporaryDirectory() as td:
        pipeline = create_real_world_pipeline(state_dir=Path(td))
        analyses = pipeline.get_recent_analyses(count=5)
        assert isinstance(analyses, list)


def test_trigger_evolution_if_needed() -> None:
        """trigger_evolution_if_needed does not crash with no data."""
        with tempfile.TemporaryDirectory() as td:
            pipeline = create_real_world_pipeline(state_dir=Path(td))
            pipeline.trigger_evolution_if_needed()  # Should not raise


def test_get_stats() -> None:
    """get_stats returns valid dict."""
    with tempfile.TemporaryDirectory() as td:
        pipeline = create_real_world_pipeline(state_dir=Path(td))
        stats = pipeline.get_stats()
        assert "quality_metrics" in stats
        assert "overall_score" in stats
        assert "evolution" in stats

    def test_save_load_analysis_result() -> None:
        """Save and load analysis result through knowledge persistence."""
        with tempfile.TemporaryDirectory() as td:
            pipeline = create_real_world_pipeline(state_dir=Path(td))
            result = AnalysisResult(
                file_path="/test.exe",
                file_hash="hash123",
                analysis_type="dataflow",
                confidence=0.8,
                completeness=0.7,
                accuracy=0.56,
                latency_ms=45.0,
            )
            saved = pipeline.save_analysis_result(result)
            # May fail if no external drive, but should not crash
            assert isinstance(saved, bool)


def test_create_real_world_pipeline_factory() -> None:
        """Factory function works."""
        with tempfile.TemporaryDirectory() as td:
            p = create_real_world_pipeline(state_dir=Path(td))
            assert isinstance(p, RealWorldPipeline)

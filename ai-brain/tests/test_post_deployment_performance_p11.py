"""
Phase 11: Post-Deployment Performance Measurement tests.

외장 하드 배포 후 실측 성능 수집, 진화 전/후 비교, 회귀 감지 검증.

테스트 항목:
  1. PerformanceSnapshot 직렬화/역직렬화
  2. PostDeploymentPerformance: 성능 스냅샷 캡처
  3. 평균 성능 계산 (since_timestamp)
  4. Evolution baseline 설정 및 비교
  5. 진화 기록 및 버전 업데이트
  6. 회귀 감지 (confidence 하락, latency 증가, error_rate 증가)
  7. 개선 감지 (confidence 상승 등)
  8. 롤백 권고 (regression_detected)
  9. 성능 리포트 생성
  10. create_post_deployment_performance 팩토리 함수
"""

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain_engine.self_learning.post_deployment_performance import (  # noqa: E402
    PerformanceSnapshot,
    PostDeploymentPerformance,
    create_post_deployment_performance,
)

# ---------------------------------------------------------------------------
# PerformanceSnapshot tests
# ---------------------------------------------------------------------------


def test_snapshot_to_dict() -> None:
    """PerformanceSnapshot이 딕셔너리로 올바르게 직렬화된다."""
    snap = PerformanceSnapshot(
        version="1.0.0",
        timestamp=1234567890.0,
        confidence=0.85,
        latency_ms=45.0,
        error_rate=0.05,
        throughput=20.0,
        memory_usage_mb=128.0,
        analysis_count=100,
        context={"source": "test"},
    )
    d = snap.to_dict()
    assert d["version"] == "1.0.0"
    assert d["confidence"] == 0.85
    assert d["latency_ms"] == 45.0
    assert d["context"] == {"source": "test"}


def test_snapshot_from_dict() -> None:
    """딕셔너리에서 PerformanceSnapshot을 복원한다."""
    d = {
        "version": "1.1.0",
        "timestamp": 1234567891.0,
        "confidence": 0.90,
        "latency_ms": 30.0,
        "error_rate": 0.02,
        "throughput": 30.0,
        "memory_usage_mb": 110.0,
        "analysis_count": 150,
        "context": {},
    }
    snap = PerformanceSnapshot.from_dict(d)
    assert snap.version == "1.1.0"
    assert snap.confidence == 0.90
    assert snap.latency_ms == 30.0
    assert snap.error_rate == 0.02


# ---------------------------------------------------------------------------
# PostDeploymentPerformance tests
# ---------------------------------------------------------------------------


def test_capture_snapshot(tmp_path: Path) -> None:
    """성능 스냅샷이 캡처되고 저장된다."""
    perf = create_post_deployment_performance(state_dir=tmp_path)
    snap = perf.capture_snapshot(
        confidence=0.8,
        latency_ms=50.0,
        error_rate=0.1,
        throughput=15.0,
        memory_usage_mb=200.0,
        analysis_count=50,
    )
    assert snap is not None
    assert snap.confidence == 0.8
    assert snap.version == "1.0.0"

    latest = perf.get_latest_snapshot()
    assert latest is not None
    assert latest.confidence == 0.8


def test_get_recent_snapshots(tmp_path: Path) -> None:
    """최근 스냅샷들을 조회한다."""
    perf = create_post_deployment_performance(state_dir=tmp_path)
    for i in range(5):
        perf.capture_snapshot(
            confidence=0.5 + i * 0.1,
            latency_ms=50.0,
            error_rate=0.1,
            throughput=10.0,
            memory_usage_mb=100.0,
            analysis_count=10,
        )

    recent = perf.get_recent_snapshots(count=3)
    assert len(recent) == 3
    assert recent[0].confidence == 0.7  # i=2 → 0.5 + 2*0.1 = 0.7


def test_get_average_since(tmp_path: Path) -> None:
    """특정 시점 이후의 평균 성능이 계산된다."""
    perf = create_post_deployment_performance(state_dir=tmp_path)
    now = time.time()

    # 과거 스냅샷
    past = perf.capture_snapshot(
        confidence=0.5,
        latency_ms=100.0,
        error_rate=0.2,
        throughput=5.0,
        memory_usage_mb=100.0,
        analysis_count=10,
        context={"time": "past"},
    )
    past.timestamp = now - 7200  # 2시간 전

    # 최근 스냅샷
    perf.capture_snapshot(
        confidence=0.9,
        latency_ms=30.0,
        error_rate=0.05,
        throughput=25.0,
        memory_usage_mb=80.0,
        analysis_count=50,
        context={"time": "recent"},
    )

    avg = perf.get_average_since(since_timestamp=now - 3600)  # 최근 1시간
    assert avg is not None
    assert avg["confidence"] == 0.9
    assert avg["latency_ms"] == 30.0
    assert avg["count"] == 1.0


def test_record_evolution_improvement(tmp_path: Path) -> None:
    """진화 후 성능이 개선되면 improved=True, recommendation='keep'."""
    perf = create_post_deployment_performance(state_dir=tmp_path)

    # baseline 캡처
    baseline = perf.capture_snapshot(
        confidence=0.7,
        latency_ms=100.0,
        error_rate=0.15,
        throughput=10.0,
        memory_usage_mb=200.0,
        analysis_count=50,
    )
    perf.set_baseline(baseline)

    # 진화 후 성능이 개선됨
    comparison = perf.record_evolution(
        version_before="1.0.0",
        version_after="1.1.0",
        performance_after={
            "confidence": 0.85,  # 상승
            "latency_ms": 50.0,  # 하락 (좋음)
            "error_rate": 0.05,  # 하락 (좋음)
            "throughput": 20.0,  # 상승 (좋음)
            "memory_usage_mb": 150.0,
            "analysis_count": 100,
        },
    )

    assert comparison.version_before == "1.0.0"
    assert comparison.version_after == "1.1.0"
    assert comparison.confidence_delta > 0  # 개선
    assert comparison.latency_delta_ms < 0  # 개선 (latency 감소)
    assert comparison.improved is True
    assert comparison.regression_detected is False
    assert comparison.recommendation == "keep"

    # 현재 버전 업데이트 확인
    assert perf.current_version == "1.1.0"


def test_record_evolution_regression(tmp_path: Path) -> None:
    """진화 후 성능이 나빠지면 regression_detected=True, recommendation='rollback'."""
    perf = create_post_deployment_performance(state_dir=tmp_path)

    baseline = perf.capture_snapshot(
        confidence=0.85,
        latency_ms=50.0,
        error_rate=0.05,
        throughput=20.0,
        memory_usage_mb=150.0,
        analysis_count=100,
    )
    perf.set_baseline(baseline)

    # 진화 후 성능이 크게 나빠짐 (confidence 10% 이상 하락)
    comparison = perf.record_evolution(
        version_before="1.0.0",
        version_after="1.1.0",
        performance_after={
            "confidence": 0.70,  # 0.85 → 0.70 (17.6% 하락, 회귀 임계치 10% 초과)
            "latency_ms": 80.0,
            "error_rate": 0.10,
            "throughput": 15.0,
            "memory_usage_mb": 180.0,
            "analysis_count": 80,
        },
    )

    assert comparison.regression_detected is True
    assert comparison.recommendation == "rollback"
    assert comparison.confidence_delta < 0


def test_should_rollback(tmp_path: Path) -> None:
    """should_rollback이 최신 회귀 여부를 반환한다."""
    perf = create_post_deployment_performance(state_dir=tmp_path)

    # 비교 기록이 없으면 False
    assert perf.should_rollback() is False

    # 회귀가 발생한 비교 기록 추가
    baseline = perf.capture_snapshot(
        confidence=0.8,
        latency_ms=50.0,
        error_rate=0.05,
        throughput=20.0,
        memory_usage_mb=150.0,
        analysis_count=100,
    )
    perf.set_baseline(baseline)
    perf.record_evolution(
        version_before="1.0.0",
        version_after="1.1.0",
        performance_after={
            "confidence": 0.65,  # 18.75% 하락 → 회귀
            "latency_ms": 80.0,
            "error_rate": 0.10,
            "throughput": 15.0,
            "memory_usage_mb": 180.0,
            "analysis_count": 80,
        },
    )

    assert perf.should_rollback() is True


def test_get_performance_report(tmp_path: Path) -> None:
    """종합 성능 리포트가 생성된다."""
    perf = create_post_deployment_performance(state_dir=tmp_path)
    perf.capture_snapshot(
        confidence=0.8,
        latency_ms=50.0,
        error_rate=0.05,
        throughput=20.0,
        memory_usage_mb=150.0,
        analysis_count=100,
    )

    report = perf.get_performance_report()
    assert "current_version" in report
    assert "total_snapshots" in report
    assert "total_comparisons" in report
    assert report["total_snapshots"] == 1
    assert report["rollback_recommended"] is False


def test_factory_function(tmp_path: Path) -> None:
    """create_post_deployment_performance 팩토리 함수가 작동한다."""
    perf = create_post_deployment_performance(state_dir=tmp_path)
    assert isinstance(perf, PostDeploymentPerformance)


def test_no_baseline_raises_error(tmp_path: Path) -> None:
    """baseline이 없을 때 record_evolution은 ValueError를 발생시킨다."""
    perf = create_post_deployment_performance(state_dir=tmp_path)
    # 스냅샷도 없고 baseline도 없는 상태
    with pytest.raises(ValueError):
        perf.record_evolution(
            version_before="1.0.0",
            version_after="1.1.0",
            performance_after={"confidence": 0.9},
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

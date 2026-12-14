#!/usr/bin/env python3
"""
Phase 11: Post-Deployment Performance Measurement.

외장 하드에 배포된 두뇌의 실측 성능을 수집하고,
진화 전/후 성능 비교를 통해 회귀를 감지하는 파이프라인.

구성 요소:
  - PerformanceSnapshot: 시점별 성능 스냅샷 (confidence, latency, error_rate, throughput)
  - PostDeploymentPerformance: 성능 측정기 (수집, 비교, 회귀 감지, 리포트)
  - 진화 전/후 성능 비교: 새로운 진화 사이클 시작 시 baseline 캡처,
    진화 후 성능 측정 후 개선 여부 판단
  - 회귀 감지: 성능이 임계치 이하로 하락하면 자동 롤백 권고
  - 영구 저장: JSON 파일로 성능 이력 보존 (외장 하드 이식 시 함께 이동)

순수 Python 표준 라이브러리만 사용. 인터넷 연결 불필요.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_INITIAL_VERSION: str = "1.0.0"
REGRESSION_CONFIDENCE_DROP: float = 0.10  # confidence 10% 이상 하락 시 회귀
REGRESSION_LATENCY_INCREASE: float = 0.20  # latency 20% 이상 증가 시 회귀
REGRESSION_ERROR_RATE_INCREASE: float = 0.50  # error_rate 50% 이상 증가 시 회귀
MAX_PERFORMANCE_HISTORY: int = 500


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class PerformanceSnapshot:
    """한 시점의 성능 측정 결과."""

    version: str
    timestamp: float
    confidence: float
    latency_ms: float
    error_rate: float
    throughput: float  # analyses per second
    memory_usage_mb: float
    analysis_count: int
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "latency_ms": self.latency_ms,
            "error_rate": self.error_rate,
            "throughput": self.throughput,
            "memory_usage_mb": self.memory_usage_mb,
            "analysis_count": self.analysis_count,
            "context": dict(self.context),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> PerformanceSnapshot:
        return PerformanceSnapshot(
            version=d.get("version", DEFAULT_INITIAL_VERSION),
            timestamp=d.get("timestamp", time.time()),
            confidence=d.get("confidence", 0.0),
            latency_ms=d.get("latency_ms", 0.0),
            error_rate=d.get("error_rate", 0.0),
            throughput=d.get("throughput", 0.0),
            memory_usage_mb=d.get("memory_usage_mb", 0.0),
            analysis_count=d.get("analysis_count", 0),
            context=d.get("context", {}),
        )


@dataclass
class EvolutionComparison:
    """진화 전/후 성능 비교 결과."""

    version_before: str
    version_after: str
    timestamp: float
    confidence_delta: float  # after - before
    latency_delta_ms: float
    error_rate_delta: float
    throughput_delta: float
    improved: bool  # 전반적 개선 여부
    regression_detected: bool
    recommendation: str  # "keep", "rollback", "monitor"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_before": self.version_before,
            "version_after": self.version_after,
            "timestamp": self.timestamp,
            "confidence_delta": self.confidence_delta,
            "latency_delta_ms": self.latency_delta_ms,
            "error_rate_delta": self.error_rate_delta,
            "throughput_delta": self.throughput_delta,
            "improved": self.improved,
            "regression_detected": self.regression_detected,
            "recommendation": self.recommendation,
        }


# ---------------------------------------------------------------------------
# Post-Deployment Performance Measurement
# ---------------------------------------------------------------------------


class PostDeploymentPerformance:
    """
    외장 하드 배포 후 실측 성능을 수집하고 진화 효과를 검증한다.

    사용 시나리오:
      1. 두뇌가 외장 하드에 배포됨 (초기 버전 v1.0.0)
      2. 실 세계 분석이 수행되면서 성능 스냅샷 누적
      3. 외부 피드백 → 진화 트리거 → 새로운 버전(v1.1.0) 생성
      4. 진화 후 성능 측정 → v1.0.0과 비교 → 개선/회귀 판단
      5. 회귀 감지 시 롤백 권고
    """

    def __init__(
        self,
        state_dir: Path | str,
        initial_version: str = DEFAULT_INITIAL_VERSION,
        regression_confidence_drop: float = REGRESSION_CONFIDENCE_DROP,
        regression_latency_increase: float = REGRESSION_LATENCY_INCREASE,
        regression_error_rate_increase: float = REGRESSION_ERROR_RATE_INCREASE,
        max_history: int = MAX_PERFORMANCE_HISTORY,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.current_version = initial_version
        self.regression_confidence_drop = regression_confidence_drop
        self.regression_latency_increase = regression_latency_increase
        self.regression_error_rate_increase = regression_error_rate_increase
        self.max_history = max(1, max_history)

        self._lock = threading.RLock()
        self._snapshots: list[PerformanceSnapshot] = []
        self._comparisons: list[EvolutionComparison] = []
        self._baseline: PerformanceSnapshot | None = None  # 진화 전 baseline

        self._snapshots_path = self.state_dir / "performance_snapshots.json"
        self._comparisons_path = self.state_dir / "evolution_comparisons.json"
        self._current_version_path = self.state_dir / "performance_version.txt"

        self._load_state()

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------

    def _load_state(self) -> None:
        """디스크에서 성능 이력과 버전 로드."""
        try:
            if self._snapshots_path.exists():
                data = json.loads(
                    self._snapshots_path.read_text(encoding="utf-8")
                )
                self._snapshots = [
                    PerformanceSnapshot.from_dict(s)
                    for s in data.get("snapshots", [])
                ]
                # 최근 스냅샷의 버전을 현재 버전으로 사용
                if self._snapshots:
                    self.current_version = self._snapshots[-1].version
        except Exception:
            pass

        try:
            if self._comparisons_path.exists():
                data = json.loads(
                    self._comparisons_path.read_text(encoding="utf-8")
                )
                self._comparisons = [
                    EvolutionComparison(**c) for c in data.get("comparisons", [])
                ]
        except Exception:
            pass

        try:
            if self._current_version_path.exists():
                saved = self._current_version_path.read_text(
                    encoding="utf-8"
                ).strip()
                if saved:
                    self.current_version = saved
        except Exception:
            pass

    def _save_snapshots(self) -> None:
        """성능 스냅샷을 디스크에 저장."""
        data = {
            "snapshots": [s.to_dict() for s in self._snapshots],
        }
        self._atomic_write(self._snapshots_path, data)

    def _save_comparisons(self) -> None:
        """진화 비교 이력을 디스크에 저장."""
        data = {
            "comparisons": [c.to_dict() for c in self._comparisons],
        }
        self._atomic_write(self._comparisons_path, data)

    def _save_version(self) -> None:
        """현재 버전을 디스크에 저장."""
        self._atomic_write(
            self._current_version_path,
            self.current_version,
            is_text=True,
        )

    @staticmethod
    def _atomic_write(path: Path, data: Any, is_text: bool = False) -> None:
        """원자적 파일 쓰기 (임시 파일 → rename)."""
        tmp = path.with_suffix(path.suffix + ".tmp")
        if is_text:
            tmp.write_text(str(data), encoding="utf-8")
        else:
            tmp.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        tmp.replace(path)

    # ------------------------------------------------------------------
    # Performance capture
    # ------------------------------------------------------------------

    def capture_snapshot(
        self,
        confidence: float,
        latency_ms: float,
        error_rate: float,
        throughput: float,
        memory_usage_mb: float,
        analysis_count: int,
        context: dict[str, Any] | None = None,
    ) -> PerformanceSnapshot:
        """현재 성능을 스냅샷으로 기록한다."""
        snapshot = PerformanceSnapshot(
            version=self.current_version,
            timestamp=time.time(),
            confidence=confidence,
            latency_ms=latency_ms,
            error_rate=error_rate,
            throughput=throughput,
            memory_usage_mb=memory_usage_mb,
            analysis_count=analysis_count,
            context=context or {},
        )

        with self._lock:
            self._snapshots.append(snapshot)
            # 히스토리 크기 제한
            if len(self._snapshots) > self.max_history:
                self._snapshots = self._snapshots[-self.max_history :]
            self._save_snapshots()

        return snapshot

    def get_recent_snapshots(
        self, count: int = 10
    ) -> list[PerformanceSnapshot]:
        """최근 스냅샷들을 반환한다."""
        with self._lock:
            return list(self._snapshots[-count:])

    def get_latest_snapshot(self) -> PerformanceSnapshot | None:
        """최신 스냅샷을 반환한다."""
        with self._lock:
            return self._snapshots[-1] if self._snapshots else None

    def get_average_since(self, since_timestamp: float) -> dict[str, float] | None:
        """특정 시점 이후의 평균 성능을 계산한다."""
        with self._lock:
            relevant = [
                s for s in self._snapshots if s.timestamp >= since_timestamp
            ]
            if not relevant:
                return None
            n = len(relevant)
            return {
                "confidence": sum(s.confidence for s in relevant) / n,
                "latency_ms": sum(s.latency_ms for s in relevant) / n,
                "error_rate": sum(s.error_rate for s in relevant) / n,
                "throughput": sum(s.throughput for s in relevant) / n,
                "memory_usage_mb": sum(s.memory_usage_mb for s in relevant) / n,
                "count": float(n),
            }

    # ------------------------------------------------------------------
    # Evolution baseline & comparison
    # ------------------------------------------------------------------

    def set_baseline(self, snapshot: PerformanceSnapshot | None = None) -> None:
        """진화 전 성능을 baseline으로 설정한다."""
        with self._lock:
            if snapshot is not None:
                self._baseline = snapshot
            elif self._snapshots:
                self._baseline = self._snapshots[-1]

    def clear_baseline(self) -> None:
        """baseline을 해제한다."""
        with self._lock:
            self._baseline = None

    def record_evolution(
        self,
        version_before: str,
        version_after: str,
        performance_after: dict[str, float],
    ) -> EvolutionComparison:
        """
        진화 전/후 성능을 비교하고 결과를 기록한다.

        performance_after: {confidence, latency_ms, error_rate, throughput, memory_usage_mb}
        """
        with self._lock:
            baseline = self._baseline
            if baseline is None:
                # baseline이 없으면 최근 스냅샷 사용
                baseline = self.get_latest_snapshot()

            if baseline is None:
                raise ValueError(
                    "No baseline available for evolution comparison. "
                    "Capture a performance snapshot first."
                )

            confidence_delta = (
                performance_after.get("confidence", 0.0)
                - baseline.confidence
            )
            latency_delta_ms = (
                performance_after.get("latency_ms", 0.0)
                - baseline.latency_ms
            )
            error_rate_delta = (
                performance_after.get("error_rate", 0.0)
                - baseline.error_rate
            )
            throughput_delta = (
                performance_after.get("throughput", 0.0)
                - baseline.throughput
            )

            # 회귀 감지
            regression = False
            reasons: list[str] = []
            if confidence_delta <= -self.regression_confidence_drop:
                regression = True
                reasons.append(
                    f"confidence 하락 {confidence_delta:.1%}"
                )
            if latency_delta_ms >= baseline.latency_ms * self.regression_latency_increase:
                regression = True
                reasons.append(
                    f"latency 증가 {latency_delta_ms:.1f}ms"
                )
            if error_rate_delta >= self.regression_error_rate_increase:
                regression = True
                reasons.append(
                    f"error_rate 증가 {error_rate_delta:.1%}"
                )

            # 개선 판단 (confidence 상승 또는 latency 감소, error_rate 감소)
            improved = (
                confidence_delta > 0.01
                or latency_delta_ms < -5.0
                or error_rate_delta < -0.01
            )

            if regression:
                recommendation = "rollback"
            elif improved:
                recommendation = "keep"
            else:
                recommendation = "monitor"

            comparison = EvolutionComparison(
                version_before=version_before,
                version_after=version_after,
                timestamp=time.time(),
                confidence_delta=confidence_delta,
                latency_delta_ms=latency_delta_ms,
                error_rate_delta=error_rate_delta,
                throughput_delta=throughput_delta,
                improved=improved,
                regression_detected=regression,
                recommendation=recommendation,
            )

            self._comparisons.append(comparison)
            if len(self._comparisons) > self.max_history:
                self._comparisons = self._comparisons[-self.max_history :]

            self.current_version = version_after
            self._save_comparisons()
            self._save_version()

            # baseline을 최신 성능으로 갱신 (다음 진화 대비)
            self._baseline = PerformanceSnapshot(
                version=version_after,
                timestamp=time.time(),
                confidence=performance_after.get("confidence", baseline.confidence),
                latency_ms=performance_after.get(
                    "latency_ms", baseline.latency_ms
                ),
                error_rate=performance_after.get(
                    "error_rate", baseline.error_rate
                ),
                throughput=performance_after.get(
                    "throughput", baseline.throughput
                ),
                memory_usage_mb=performance_after.get(
                    "memory_usage_mb", baseline.memory_usage_mb
                ),
                analysis_count=performance_after.get(
                    "analysis_count", baseline.analysis_count
                ),
            )

            return comparison

    def get_comparison_history(self) -> list[EvolutionComparison]:
        """모든 진화 비교 이력을 반환한다."""
        with self._lock:
            return list(self._comparisons)

    def get_latest_comparison(self) -> EvolutionComparison | None:
        """최신 진화 비교 결과를 반환한다."""
        with self._lock:
            return self._comparisons[-1] if self._comparisons else None

    def should_rollback(self) -> bool:
        """최신 진화가 회귀를 감지했으면 True."""
        latest = self.get_latest_comparison()
        return latest is not None and latest.regression_detected

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    def get_performance_report(self) -> dict[str, Any]:
        """종합 성능 리포트를 반환한다."""
        with self._lock:
            latest = self.get_latest_snapshot()
            recent_avg = self.get_average_since(
                time.time() - 3600
            )  # 최근 1시간

            return {
                "current_version": self.current_version,
                "total_snapshots": len(self._snapshots),
                "total_comparisons": len(self._comparisons),
                "latest_snapshot": latest.to_dict() if latest else None,
                "recent_1h_avg": recent_avg,
                "latest_comparison": (
                    self.get_latest_comparison().to_dict()
                    if self.get_latest_comparison()
                    else None
                ),
                "rollback_recommended": self.should_rollback(),
                "regression_count": sum(
                    1 for c in self._comparisons if c.regression_detected
                ),
                "improvement_count": sum(
                    1 for c in self._comparisons if c.improved
                ),
            }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_post_deployment_performance(
    state_dir: Path | str,
    initial_version: str = DEFAULT_INITIAL_VERSION,
) -> PostDeploymentPerformance:
    """PostDeploymentPerformance 인스턴스를 생성한다."""
    return PostDeploymentPerformance(
        state_dir=state_dir,
        initial_version=initial_version,
    )

#!/usr/bin/env python3
"""
자기평가기 (Self-Evaluator)

스스로 성능을 측정하고, 성능 저하를 감지하며, 구조 개선을 제안하는 모듈이다.
온라인 학습 루프와 연동되어 두뇌가 스스로 발전할 수 있도록 한다.

주요 특징:
  - 성능 자기 측정: 추론 정확도, 신뢰도, 피드백 비율 추적
  - 성능 저하 감지: 성능이 임계치 이하로 떨어지면 경고
  - 구조 개선 제안: 메타 파라미터, 기억 용량, 신경 세포 수 조정 제안
  - 아키텍처 진화: 학습 전략 자동 개선
  - 순수 Python, CPU-only, 외부 API 불필요
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

DEFAULT_PERFORMANCE_WINDOW = 20  # 성능 추적 윈도우
DEFAULT_PERFORMANCE_THRESHOLD = 0.6  # 성능 임계값 (이하이면 저하)
DEFAULT_DEGRADATION_PATIENCE = 3  # 연속 저하 허용 횟수
DEFAULT_IMPROVEMENT_INTERVAL = 50  # 개선 제안 주기 (추론 수)


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class PerformanceSnapshot:
    """성능 스냅샷.

    Attributes:
        timestamp: 측정 시각
        inference_count: 추론 수
        avg_confidence: 평균 신뢰도
        feedback_positive_rate: 긍정 피드백 비율
        error_rate: 오류률
        latency_ms: 평균 지연 시간 (ms)
        overall_score: 종합 성능 점수 (0.0 ~ 1.0)
    """

    timestamp: float
    inference_count: int
    avg_confidence: float
    feedback_positive_rate: float
    error_rate: float
    latency_ms: float
    overall_score: float

    def to_dict(self) -> dict[str, Any]:
        """직렬화 가능한 딕셔너리로 변환한다."""
        return asdict(self)


@dataclass
class ImprovementSuggestion:
    """개선 제안.

    Attributes:
        suggestion_id: 제안 고유 ID
        category: 제안 카테고리 (memory/meta/structure/feedback)
        title: 제안 제목
        description: 제안 설명
        priority: 우선순위 (1=높음, 5=낮음)
        expected_impact: 예상 효과 (0.0 ~ 1.0)
        created_at: 생성 시각
        applied: 적용 여부
    """

    suggestion_id: str
    category: str
    title: str
    description: str
    priority: int
    expected_impact: float
    created_at: float
    applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        """직렬화 가능한 딕셔너리로 변환한다."""
        return asdict(self)


# ---------------------------------------------------------------------------
# 자기평가기
# ---------------------------------------------------------------------------


class SelfEvaluator:
    """자기평가기: 두뇌 성능을 스스로 측정하고 개선을 제안한다.

    Args:
        state_dir: 상태 파일 디렉토리
        performance_window: 성능 추적 윈도우 크기
        performance_threshold: 성능 임계값
        degradation_patience: 연속 저하 허용 횟수
    """

    def __init__(
        self,
        state_dir: Path | str,
        performance_window: int = DEFAULT_PERFORMANCE_WINDOW,
        performance_threshold: float = DEFAULT_PERFORMANCE_THRESHOLD,
        degradation_patience: int = DEFAULT_DEGRADATION_PATIENCE,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.performance_window = max(5, performance_window)
        self.performance_threshold = max(0.0, min(1.0, performance_threshold))
        self.degradation_patience = max(1, degradation_patience)
        self._lock = threading.RLock()

        # 성능 이력
        self._snapshots: list[PerformanceSnapshot] = []
        self._recent_scores: list[float] = []
        self._degradation_streak = 0

        # 추론 통계
        self._total_inferences = 0
        self._total_errors = 0
        self._total_latency_ms = 0.0
        self._total_confidence = 0.0
        self._last_snapshot_time = time.time()
        self._inferences_since_last_snapshot = 0

        # 피드백 통계
        self._total_feedback = 0
        self._positive_feedback = 0

        # 개선 제안 저장소
        self._suggestions: list[ImprovementSuggestion] = []
        self._suggestion_counter = 0
        self._last_improvement_time = time.time()
        self._improvement_interval = DEFAULT_IMPROVEMENT_INTERVAL

        # 배치 쓰기: 디스크 I/O 병목 완화
        self._dirty: bool = False
        self._flush_interval: int = 5  # 5회 연산마다 디스크 동기화
        self._ops_since_flush: int = 0

        # 지속성 경로
        self.snapshots_path = self.state_dir / "performance_snapshots.json"
        self.suggestions_path = self.state_dir / "improvement_suggestions.json"

        # 로드
        self._load_state()

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _load_state(self) -> None:
        """디스크에서 상태를 로드한다."""
        try:
            if self.snapshots_path.exists():
                raw = json.loads(self.snapshots_path.read_text(encoding="utf-8"))
                self._snapshots = [
                    PerformanceSnapshot(**it) for it in raw.get("snapshots", [])
                ]
                for s in self._snapshots:
                    self._recent_scores.append(s.overall_score)
        except Exception:
            pass

        try:
            if self.suggestions_path.exists():
                raw = json.loads(self.suggestions_path.read_text(encoding="utf-8"))
                self._suggestions = [
                    ImprovementSuggestion(**it) for it in raw.get("suggestions", [])
                ]
                self._suggestion_counter = len(self._suggestions)
        except Exception:
            pass

    def _save_state(self) -> None:
        """상태를 디스크에 저장한다."""
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            snap_data: dict[str, Any] = {
                "count": len(self._snapshots),
                "snapshots": [s.to_dict() for s in self._snapshots],
            }
            self.snapshots_path.write_text(
                json.dumps(snap_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            sug_data: dict[str, Any] = {
                "count": len(self._suggestions),
                "suggestions": [s.to_dict() for s in self._suggestions],
            }
            self.suggestions_path.write_text(
                json.dumps(sug_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: 성능 기록
    # ------------------------------------------------------------------

    def record_inference(
        self,
        confidence: float,
        latency_ms: float,
        error: bool = False,
        feedback: str | None = None,
    ) -> None:
        """추론 결과를 기록한다.

        Args:
            confidence: 추론 신뢰도 (0.0 ~ 1.0)
            latency_ms: 지연 시간 (ms)
            error: 오류 여부
            feedback: 사용자 피드백 (correct/incorrect/corrected)
        """
        with self._lock:
            self._total_inferences += 1
            self._total_latency_ms += latency_ms
            self._total_confidence += max(0.0, min(1.0, confidence))
            self._inferences_since_last_snapshot += 1

            if error:
                self._total_errors += 1

            if feedback == "correct":
                self._positive_feedback += 1
                self._total_feedback += 1
            elif feedback in ("incorrect", "corrected"):
                self._total_feedback += 1

            # 주기적으로 스냅샷 생성
            if self._inferences_since_last_snapshot >= self.performance_window:
                self._create_snapshot()
                self._inferences_since_last_snapshot = 0

    def _create_snapshot(self) -> None:
        """성능 스냅샷을 생성한다."""
        now = time.time()
        count = max(1, self._total_inferences)
        avg_conf = self._total_confidence / count
        avg_latency = self._total_latency_ms / count
        error_rate = self._total_errors / count
        pos_rate = (
            self._positive_feedback / self._total_feedback
            if self._total_feedback > 0
            else 0.0
        )

        # 종합 성능 점수: 신뢰도 * (1 - 오류률) * 긍정 피드백 비율
        overall = max(0.0, min(1.0, avg_conf * (1.0 - error_rate) * (0.5 + 0.5 * pos_rate)))

        snapshot = PerformanceSnapshot(
            timestamp=now,
            inference_count=self._total_inferences,
            avg_confidence=round(avg_conf, 4),
            feedback_positive_rate=round(pos_rate, 4),
            error_rate=round(error_rate, 4),
            latency_ms=round(avg_latency, 4),
            overall_score=round(overall, 4),
        )

        self._snapshots.append(snapshot)
        self._recent_scores.append(overall)
        if len(self._recent_scores) > self.performance_window:
            self._recent_scores = self._recent_scores[-self.performance_window :]

        # 성능 저하 감지
        if len(self._recent_scores) >= 2:
            if overall < self.performance_threshold:
                self._degradation_streak += 1
            else:
                self._degradation_streak = max(0, self._degradation_streak - 1)

        self._mark_dirty()

    # ------------------------------------------------------------------
    # 공개 API: 성능 저하 감지
    # ------------------------------------------------------------------

    def get_improvement_context(self) -> dict[str, Any]:
        """성능 개선을 위한 컨텍스트를 반환한다.

        메타학습기가 학습기 파라미터를 재적응할 때 사용한다.
        성능이 임계값 이하일 때 더 높은 우선순위의 컨텍스트를 제공한다.

        Returns:
            dict: 개선 컨텍스트 (성능 점수, 저하 여부, 제안 카테고리, 메타 파라미터 힌트)
        """
        with self._lock:
            degradation = self.detect_degradation()
            recent_avg = degradation["recent_avg"]
            threshold = self.performance_threshold

            # 성능이 낮을수록 메타 학습률을 높게 제안
            if recent_avg < threshold * 0.5:
                suggested_meta_lr = 0.3
                suggested_conf_thresh = 0.3
            elif recent_avg < threshold:
                suggested_meta_lr = 0.15
                suggested_conf_thresh = 0.4
            else:
                suggested_meta_lr = 0.1
                suggested_conf_thresh = 0.5

            return {
                "overall_score": round(recent_avg, 4),
                "degraded": degradation["degraded"],
                "degradation_streak": self._degradation_streak,
                "threshold": threshold,
                "total_inferences": self._total_inferences,
                "total_errors": self._total_errors,
                "avg_confidence": round(
                    self._total_confidence / max(1, self._total_inferences), 4
                ),
                "suggested_meta_lr": suggested_meta_lr,
                "suggested_confidence_threshold": suggested_conf_thresh,
                "suggested_adaptation_rate": round(
                    0.2 + (threshold - recent_avg) * 0.5, 2
                ),
                "unapplied_suggestions": [
                    s for s in self._suggestions if not s.applied
                ],
            }

    def detect_degradation(self) -> dict[str, Any]:
        """성능 저하를 감지한다.

        Returns:
            dict: 감지 결과 (저하 여부, 이유, 스트릭)
        """
        with self._lock:
            if not self._recent_scores:
                return {
                    "degraded": False,
                    "reason": "성능 데이터 부족",
                    "streak": 0,
                    "recent_avg": 0.0,
                }

            recent_avg = sum(self._recent_scores) / len(self._recent_scores)
            degraded = self._degradation_streak >= self.degradation_patience

            reason = "정상"
            if degraded:
                reason = f"성능 저하: 최근 평균 {recent_avg:.3f} (임계값 {self.performance_threshold})"
            elif recent_avg < self.performance_threshold:
                reason = f"주의: 성능이 임계값 근처 {recent_avg:.3f}"

            return {
                "degraded": degraded,
                "reason": reason,
                "streak": self._degradation_streak,
                "recent_avg": round(recent_avg, 4),
                "threshold": self.performance_threshold,
            }

    # ------------------------------------------------------------------
    # 공개 API: 개선 제안
    # ------------------------------------------------------------------

    def suggest_improvements(
        self,
        memory_stats: dict[str, Any] | None = None,
        meta_stats: dict[str, Any] | None = None,
        neurogenesis_stats: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """현재 상태를 바탕으로 개선 제안을 생성한다.

        Args:
            memory_stats: 기억 시스템 통계
            meta_stats: 메타학습기 통계
            neurogenesis_stats: 신경생성기 통계

        Returns:
            list[dict]: 개선 제안 목록
        """
        with self._lock:
            now = time.time()
            suggestions: list[dict[str, Any]] = []

            # 성능 저하 시 메모리/학습률 조정 제안
            degradation = self.detect_degradation()
            if degradation["degraded"]:
                self._suggestion_counter += 1
                sug = ImprovementSuggestion(
                    suggestion_id=f"sug_{self._suggestion_counter}",
                    category="learning",
                    title="학습률 조정 필요",
                    description=(
                        f"최근 성능 평균 {degradation['recent_avg']:.3f}이 "
                        f"임계값 {self.performance_threshold} 이하입니다. "
                        "메타 학습률을 높이거나 기억 용량을 늘리는 것을 고려하세요."
                    ),
                    priority=1,
                    expected_impact=0.7,
                    created_at=now,
                )
                self._suggestions.append(sug)
                suggestions.append(sug.to_dict())

            # 기억 용량 부족 제안
            if memory_stats and memory_stats.get("stm_count", 0) >= memory_stats.get(
                "stm_capacity", 100
            ) * 0.9:
                self._suggestion_counter += 1
                sug = ImprovementSuggestion(
                    suggestion_id=f"sug_{self._suggestion_counter}",
                    category="memory",
                    title="단기 기억 용량 확대",
                    description=(
                        f"단기 기억 사용률이 {memory_stats.get('stm_count', 0)}/"
                        f"{memory_stats.get('stm_capacity', 100)}에 도달했습니다. "
                        "STM 용량을 늘리거나 통합 주기를 단축하세요."
                    ),
                    priority=2,
                    expected_impact=0.5,
                    created_at=now,
                )
                self._suggestions.append(sug)
                suggestions.append(sug.to_dict())

            # 메타학습기 적응 부족 제안
            if meta_stats and meta_stats.get("total_adaptations", 0) == 0:
                self._suggestion_counter += 1
                sug = ImprovementSuggestion(
                    suggestion_id=f"sug_{self._suggestion_counter}",
                    category="meta",
                    title="메타학습 적응 활성화",
                    description=(
                        "아직 메타학습 적응이 기록되지 않았습니다. "
                        "Few-shot 적응을 더 자주 수행하도록 트리거 임계값을 낮추세요."
                    ),
                    priority=3,
                    expected_impact=0.4,
                    created_at=now,
                )
                self._suggestions.append(sug)
                suggestions.append(sug.to_dict())

            # 신경 세포 동결 부족 제안
            if neurogenesis_stats and neurogenesis_stats.get("frozen_cells", 0) == 0:
                self._suggestion_counter += 1
                sug = ImprovementSuggestion(
                    suggestion_id=f"sug_{self._suggestion_counter}",
                    category="structure",
                    title="개념 세포 동결 검토",
                    description=(
                        "동결된 개념 세포가 없습니다. 학습된 개념을 동결하여 "
                        "치명적 망각을 방지하는 것을 고려하세요."
                    ),
                    priority=3,
                    expected_impact=0.6,
                    created_at=now,
                )
                self._suggestions.append(sug)
                suggestions.append(sug.to_dict())

            if suggestions:
                self._mark_dirty()

            return suggestions

    def apply_suggestion(self, suggestion_id: str) -> bool:
        """개선 제안을 적용 처리한다.

        Args:
            suggestion_id: 제안 ID

        Returns:
            bool: 적용 성공 여부
        """
        with self._lock:
            for sug in self._suggestions:
                if sug.suggestion_id == suggestion_id and not sug.applied:
                    sug.applied = True
                    self._mark_dirty()
                    return True
            return False

    # ------------------------------------------------------------------
    # 공개 API: 통계
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """자기평가기 통계를 반환한다."""
        with self._lock:
            recent_avg = (
                sum(self._recent_scores) / len(self._recent_scores)
                if self._recent_scores
                else 0.0
            )
            degradation = self.detect_degradation()
            return {
                "total_inferences": self._total_inferences,
                "total_errors": self._total_errors,
                "total_feedback": self._total_feedback,
                "positive_feedback": self._positive_feedback,
                "avg_confidence": round(
                    self._total_confidence / max(1, self._total_inferences), 4
                ),
                "avg_latency_ms": round(
                    self._total_latency_ms / max(1, self._total_inferences), 4
                ),
                "recent_avg_score": round(recent_avg, 4),
                "degradation_streak": self._degradation_streak,
                "suggestions_total": len(self._suggestions),
                "suggestions_applied": sum(1 for s in self._suggestions if s.applied),
                "degradation": degradation,
            }

    def get_recent_snapshots(self, limit: int = 10) -> list[dict[str, Any]]:
        """최근 성능 스냅샷을 반환한다."""
        with self._lock:
            return [s.to_dict() for s in self._snapshots[-limit:]]

    def get_suggestions(self, unapplied_only: bool = False) -> list[dict[str, Any]]:
        """개선 제안 목록을 반환한다."""
        with self._lock:
            if unapplied_only:
                return [s.to_dict() for s in self._suggestions if not s.applied]
            return [s.to_dict() for s in self._suggestions]

    def _mark_dirty(self) -> None:
        """데이터 변경 표시 및 배치 임계치 도달 시 디스크 동기화."""
        self._dirty = True
        self._ops_since_flush += 1
        if self._ops_since_flush >= self._flush_interval:
            self._save_state()
            self._dirty = False
            self._ops_since_flush = 0

    def flush(self) -> None:
        """명시적으로 디스크에 현재 상태를 동기화한다."""
        with self._lock:
            if self._dirty:
                self._save_state()
                self._dirty = False
                self._ops_since_flush = 0

    def clear(self) -> None:
        """모든 평가 상태를 삭제한다."""
        with self._lock:
            self._snapshots = []
            self._recent_scores = []
            self._degradation_streak = 0
            self._total_inferences = 0
            self._total_errors = 0
            self._total_latency_ms = 0.0
            self._total_confidence = 0.0
            self._total_feedback = 0
            self._positive_feedback = 0
            self._suggestions = []
            self._suggestion_counter = 0
            self._mark_dirty()


# ---------------------------------------------------------------------------
# 편의 함수: 자기평가기 생성
# ---------------------------------------------------------------------------


def create_self_evaluator(
    state_dir: Path | str,
    performance_window: int = DEFAULT_PERFORMANCE_WINDOW,
    performance_threshold: float = DEFAULT_PERFORMANCE_THRESHOLD,
    degradation_patience: int = DEFAULT_DEGRADATION_PATIENCE,
) -> SelfEvaluator:
    """자기평가기를 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        performance_window: 성능 추적 윈도우 크기
        performance_threshold: 성능 임계값
        degradation_patience: 연속 저하 허용 횟수

    Returns:
        SelfEvaluator: 생성된 자기평가기
    """
    return SelfEvaluator(
        state_dir=state_dir,
        performance_window=performance_window,
        performance_threshold=performance_threshold,
        degradation_patience=degradation_patience,
    )

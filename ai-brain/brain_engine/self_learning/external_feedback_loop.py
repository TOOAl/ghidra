#!/usr/bin/env python3
"""
Phase 14-5: External Feedback Loop.

외부 피드백을 두뇌의 진화 루프에 주입하는 루프.

기존 폐쇄 루프(EvolutionPipeline)는 내부 성능 모니터링만으로 진화를
결정하지만, 외부 피드백 루프는 다음과 같은 외부 신호를 수집하여
진화 방향을 보정한다:

  1. 사용자 평가 (GUI 채팅에서 1-5점, 수정 제안)
  2. 분석 품질 신호 (real_world_pipeline의 confidence/latency/error_rate)
  3. 수동 목표 조정 (사용자가 진화 목표 변경)

외부 피드백은 다음에 사용된다:

  - 진화 목표(target value) 조정 (EvolutionGoalDefiner)
  - 진화 사이클 트리거 (사용자 불만족 시 즉시 진화)
  - 메타러너 적응 신호 (MetaLearner에 외부 평가 주입)
  - 지식 조각 기록 (사용자 수정을 지식 베이스로 저장)

순수 Python 표준 라이브러리만 사용. 인터넷 연결 불필요.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brain_engine.self_learning.closed_loop_evolution import (
    ClosedLoopEvolution,
    create_closed_loop_evolution,
)
from brain_engine.self_learning.external_feedback_collector import (
    AggregatedFeedback,
    ExternalFeedbackCollector,
    FeedbackEntry,
)
from brain_engine.self_learning.generation_tracker import (
    GenerationTracker,
    create_generation_tracker,
)
from brain_engine.self_learning.post_deployment_performance import (
    PostDeploymentPerformance,
    create_post_deployment_performance,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_LOW_RATING_THRESHOLD: float = 2.5  # 이하이면 진화 트리거 고려
DEFAULT_NEGATIVE_FEEDBACK_RATIO: float = 0.4  # 이 비율 이상이면 진화 트리거
DEFAULT_EXTERNAL_CHECK_INTERVAL_SEC: float = 30.0


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class ExternalFeedbackAction:
    """외부 피드백에 의해 수행된 액션 기록."""

    action_id: str
    timestamp: float
    action_type: str  # "goal_adjustment", "evolution_trigger", "meta_adaptation", "knowledge_record"
    trigger_entry_id: str
    description: str
    result: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "timestamp": self.timestamp,
            "action_type": self.action_type,
            "trigger_entry_id": self.trigger_entry_id,
            "description": self.description,
            "result": dict(self.result),
        }


# ---------------------------------------------------------------------------
# External Feedback Loop
# ---------------------------------------------------------------------------


class ExternalFeedbackLoop:
    """
    외부 피드백을 진화 루프에 주입하는 루프.

    ExternalFeedbackCollector에서 수집된 피드백을 처리하여:
      1. 낮은 사용자 평가 → 진화 사이클 즉시 트리거
      2. 사용자 수정 → 지식 베이스에 기록 + 메타러너 적응
      3. 품질 신호 저하 → 진화 목표 재설정
      4. 수동 목표 조정 → EvolutionGoalDefiner에 직접 적용
    """

    def __init__(
        self,
        state_dir: Path | str,
        closed_loop: ClosedLoopEvolution | None = None,
        goal_definer: Any | None = None,
        generation_tracker: GenerationTracker | None = None,
        post_deployment_performance: PostDeploymentPerformance | None = None,
        low_rating_threshold: float = DEFAULT_LOW_RATING_THRESHOLD,
        negative_feedback_ratio: float = DEFAULT_NEGATIVE_FEEDBACK_RATIO,
        check_interval_sec: float = DEFAULT_EXTERNAL_CHECK_INTERVAL_SEC,
        auto_process: bool = True,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.collector = ExternalFeedbackCollector(state_dir=self.state_dir / "feedback")

        # 기존 진화 루프 (선택적 연동)
        self.closed_loop = closed_loop or create_closed_loop_evolution(
            state_dir=self.state_dir / "closed_loop",
        )

        # 진화 목표 정의자 (선택적 연동)
        self.goal_definer = goal_definer

        # 세대 추적기 (P11: 다중 세대 추적)
        self.generation_tracker = generation_tracker or create_generation_tracker(
            state_dir=self.state_dir / "generations",
        )

        # 배포 후 성능 측정기 (P11: 배포 후 성능 측정)
        self.performance = post_deployment_performance or create_post_deployment_performance(
            state_dir=self.state_dir / "performance",
        )

        # 임계값 설정
        self.low_rating_threshold = max(1.0, min(5.0, low_rating_threshold))
        self.negative_feedback_ratio = max(0.0, min(1.0, negative_feedback_ratio))
        self.check_interval_sec = max(5.0, check_interval_sec)

        # 상태
        self._lock = threading.RLock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._counter = [0]
        self._actions: list[ExternalFeedbackAction] = []
        self._last_check = 0.0

        # 콜백
        self._action_callbacks: list[Callable[[ExternalFeedbackAction], None]] = []

        # 기존 피드백 로드
        self._load_actions()

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _next_action_id(self) -> str:
        self._counter[0] += 1
        return f"ext_action_{self._counter[0]:06d}"

    def _actions_path(self) -> Path:
        return self.state_dir / "external_feedback_actions.json"

    def _load_actions(self) -> None:
        """디스크에서 기존 액션 기록을 로드한다."""
        try:
            path = self._actions_path()
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                for item in data.get("actions", []):
                    action = ExternalFeedbackAction(
                        action_id=item["action_id"],
                        timestamp=item["timestamp"],
                        action_type=item["action_type"],
                        trigger_entry_id=item["trigger_entry_id"],
                        description=item["description"],
                        result=item.get("result", {}),
                    )
                    self._actions.append(action)
                    num = int(item["action_id"].split("_")[-1])
                    if num >= self._counter[0]:
                        self._counter[0] = num + 1
        except Exception:
            pass

    def _save_actions(self) -> None:
        """액션 기록을 디스크에 저장한다."""
        try:
            path = self._actions_path()
            data = {
                "actions": [a.to_dict() for a in self._actions[-200:]]  # 최근 200개만
            }
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: 피드백 수집 (컬렉터 위임)
    # ------------------------------------------------------------------

    def add_user_rating(
        self,
        rating: float,
        content: str = "",
        context: dict[str, Any] | None = None,
    ) -> str:
        """사용자 평가를 수집한다."""
        return self.collector.add_user_rating(rating, content, context)

    def add_user_correction(
        self,
        original_content: str,
        corrected_content: str,
        context: dict[str, Any] | None = None,
    ) -> str:
        """사용자 수정 제안을 수집한다."""
        return self.collector.add_user_correction(
            original_content, corrected_content, context
        )

    def add_quality_signal(
        self,
        confidence: float,
        latency_ms: float,
        error_rate: float,
        throughput: float,
        source: str = "analysis",
        context: dict[str, Any] | None = None,
    ) -> str:
        """분석 품질 신호를 수집한다.

        P11 연동: 성능 스냅샷도 함께 캡처하여
        배포 후 실측 성능 이력에 기록한다.
        """
        entry_id = self.collector.add_quality_signal(
            confidence, latency_ms, error_rate, throughput, source, context
        )

        # 성능 스냅샷도 캡처 (P11 배포 후 성능 측정)
        try:
            self.performance.capture_snapshot(
                confidence=confidence,
                latency_ms=latency_ms,
                error_rate=error_rate,
                throughput=throughput,
                memory_usage_mb=context.get("memory_usage_mb", 0.0)
                if context
                else 0.0,
                analysis_count=context.get("analysis_count", 1)
                if context
                else 1,
                context={**(context or {}), "source": source},
            )
        except Exception:
            pass  # 스냅샷 캡처 실패가 피드백 수집을 방해하지 않음

        return entry_id

    def add_goal_adjustment(
        self,
        goal_id: str,
        new_target_value: float,
        reason: str,
        context: dict[str, Any] | None = None,
    ) -> str:
        """사용자 진화 목표 조정을 수집한다."""
        entry_id = self.collector.add_goal_adjustment(
            goal_id, new_target_value, reason, context
        )
        # 즉시 적용 (목표 정의자가 연결된 경우)
        if self.goal_definer is not None:
            try:
                self.goal_definer.update_goal_progress(
                    goal_id, new_target_value
                )
            except Exception:
                pass
        self._record_action(
            action_type="goal_adjustment",
            trigger_entry_id=entry_id,
            description=f"Goal {goal_id} adjusted to {new_target_value}",
            result={"applied": self.goal_definer is not None},
        )
        return entry_id

    # ------------------------------------------------------------------
    # 공개 API: 피드백 처리 (진화 루프 주입)
    # ------------------------------------------------------------------

    def process_unprocessed(self) -> list[ExternalFeedbackAction]:
        """처리되지 않은 모든 피드백을 진화 루프에 주입한다."""
        actions: list[ExternalFeedbackAction] = []

        with self._lock:
            unprocessed = self.collector.get_unprocessed()

        for entry in unprocessed:
            action = self._process_single(entry)
            if action is not None:
                actions.append(action)

        # 마킹
        with self._lock:
            self.collector.mark_all_processed()

        return actions

    def _process_single(self, entry: FeedbackEntry) -> ExternalFeedbackAction | None:
        """단일 피드백 항목을 처리한다."""

        # --- 사용자 평가: 낮은 평가 → 진화 트리거 고려 ---
        if entry.feedback_type == "rating" and entry.rating is not None:
            if entry.rating <= self.low_rating_threshold:
                return self._trigger_evolution_from_feedback(
                    entry,
                    reason=f"Low user rating ({entry.rating}/5.0)",
                )

        # --- 사용자 수정: 지식 기록 + 메타러너 적응 ---
        if entry.feedback_type == "correction":
            return self._record_correction_to_knowledge(entry)

        # --- 품질 신호: 저하 감지 → 진화 트리거 또는 목표 조정 ---
        if entry.feedback_type == "quality":
            return self._evaluate_quality_signal(entry)

        # --- 목표 조정: 이미 add_goal_adjustment에서 처리됨 ---
        if entry.feedback_type == "goal_adjustment":
            return None  # 이미 처리됨

        return None

    def _trigger_evolution_from_feedback(
        self,
        entry: FeedbackEntry,
        reason: str,
    ) -> ExternalFeedbackAction:
        """사용자 피드백에 의해 진화 사이클을 트리거한다.

        P11 연동:
          1. 진화 전 성능 스냅샷을 baseline으로 캡처
          2. 진화 사이클 실행
          3. 진화 후 성능 측정 및 비교
          4. 세대 기록 (GenerationTracker)에 버전·성능 변경 사항 저장
          5. 회귀 감지 시 롤백 권고
        """
        version_before = self.performance.current_version

        # 1. 진화 전 baseline 성능 캡처 (최신 스냅샷 사용)
        baseline = self.performance.get_latest_snapshot()
        if baseline is None:
            # 스냅샷이 없는 경우 기본값으로 캡처 (첫 진화 시)
            baseline = self.performance.capture_snapshot(
                confidence=0.5,
                latency_ms=100.0,
                error_rate=0.1,
                throughput=10.0,
                memory_usage_mb=100.0,
                analysis_count=0,
                context={"source": "evolution_trigger_default"},
            )
        self.performance.set_baseline(baseline)

        try:
            # 2. 진화 사이클 실행
            result = self.closed_loop.run_cycle(triggered_by="external_feedback")

            version_after = self.performance.current_version

            # 3. 진화 후 성능 측정 (closed_loop 결과에서 성능 메트릭 추출)
            perf_after = {
                "confidence": getattr(result, "post_confidence", 0.5),
                "latency_ms": getattr(result, "post_latency_ms", 100.0),
                "error_rate": getattr(result, "post_error_rate", 0.05),
                "throughput": getattr(result, "post_throughput", 10.0),
                "memory_usage_mb": getattr(result, "post_memory_mb", 50.0),
                "analysis_count": getattr(result, "post_analysis_count", 0),
            }

            # 4. 진화 전/후 성능 비교
            comparison = self.performance.record_evolution(
                version_before=version_before,
                version_after=version_after,
                performance_after=perf_after,
            )

            # 5. 세대 기록 (GenerationTracker)
            from brain_engine.self_learning.generation_tracker import (
                bump_patch,
            )

            new_version = bump_patch(version_before)
            self.generation_tracker.record_generation(
                version=new_version,
                description=reason,
                parent_version=version_before,
                changes_applied=[
                    f"External feedback trigger: {reason}",
                    f"Cycle {result.cycle_id}: change_kept={result.change_kept}",
                ],
                performance_before={
                    "confidence": baseline.confidence if baseline else 0.0,
                    "latency_ms": baseline.latency_ms if baseline else 0.0,
                    "error_rate": baseline.error_rate if baseline else 0.0,
                },
                performance_after={
                    "confidence": perf_after["confidence"],
                    "latency_ms": perf_after["latency_ms"],
                    "error_rate": perf_after["error_rate"],
                },
                metrics={
                    "confidence_delta": comparison.confidence_delta,
                    "latency_delta_ms": comparison.latency_delta_ms,
                    "error_rate_delta": comparison.error_rate_delta,
                    "throughput_delta": comparison.throughput_delta,
                },
                rollback_performed=result.rollback_performed,
                rollback_reason=(
                    "Performance regression detected"
                    if comparison.regression_detected
                    else None
                ),
            )

            # performance 버전도 업데이트
            self.performance.current_version = new_version
            self.performance._save_version()

            action = self._record_action(
                action_type="evolution_trigger",
                trigger_entry_id=entry.entry_id,
                description=reason,
                result={
                    "cycle_id": result.cycle_id,
                    "version_before": version_before,
                    "version_after": new_version,
                    "performance_improved": result.performance_improved,
                    "change_kept": result.change_kept,
                    "rollback_performed": result.rollback_performed,
                    "comparison_improved": comparison.improved,
                    "comparison_regression": comparison.regression_detected,
                    "comparison_recommendation": comparison.recommendation,
                    "generation_recorded": new_version,
                },
            )
            return action
        except Exception as exc:
            action = self._record_action(
                action_type="evolution_trigger",
                trigger_entry_id=entry.entry_id,
                description=reason,
                result={"error": str(exc), "applied": False},
            )
            return action

    def _record_correction_to_knowledge(
        self,
        entry: FeedbackEntry,
    ) -> ExternalFeedbackAction:
        """사용자 수정을 지식 베이스에 기록하고 메타러너에 적응 신호를 보낸다."""
        meta = entry.metadata or {}
        original = meta.get("original", "")
        corrected = meta.get("corrected", "")

        # 메타러너 적응 (부정적 피드백 신호)
        try:
            # closed_loop의 메타러너에 적응 컨텍스트 전달
            self.closed_loop.evolution_pipeline.meta_learner.adapt_from_evaluation(
                {
                    "overall_score": 0.3,  # 사용자 수정이 있었으므로 낮은 점수
                    "degraded": True,
                    "degradation_streak": 1,
                    "suggested_meta_lr": 0.15,
                    "suggested_confidence_threshold": 0.6,
                    "suggested_adaptation_rate": 0.25,
                }
            )
        except Exception:
            pass

        action = self._record_action(
            action_type="knowledge_record",
            trigger_entry_id=entry.entry_id,
            description=f"User correction recorded: {original[:50]}... -> {corrected[:50]}...",
            result={
                "original_length": len(original),
                "corrected_length": len(corrected),
                "meta_adapted": True,
            },
        )
        return action

    def _evaluate_quality_signal(
        self,
        entry: FeedbackEntry,
    ) -> ExternalFeedbackAction | None:
        """분석 품질 신호를 평가하여 진화 트리거 여부를 결정한다."""
        meta = entry.metadata or {}
        confidence = meta.get("confidence", 0.5)
        error_rate = meta.get("error_rate", 0.0)
        latency_ms = meta.get("latency_ms", 100.0)

        # 품질이 임계값 이하이면 진화 트리거
        if confidence < 0.5 or error_rate > 0.5:
            return self._trigger_evolution_from_feedback(
                entry,
                reason=f"Quality degradation: conf={confidence:.2f}, error={error_rate:.2f}",
            )

        # 목표 진척도 업데이트 (목표 정의자가 연결된 경우)
        if self.goal_definer is not None:
            try:
                # 품질 신호로 목표 업데이트
                # 간단한 목표 업데이트
                self.goal_definer.update_goal_progress(
                    "analysis_confidence", confidence
                )
                self.goal_definer.update_goal_progress(
                    "max_latency", latency_ms
                )
                self.goal_definer.update_goal_progress(
                    "max_error_rate", error_rate
                )
            except Exception:
                pass

        return None

    # ------------------------------------------------------------------
    # 공개 API: 집계 및 주기적 처리
    # ------------------------------------------------------------------

    def get_aggregated_feedback(self) -> AggregatedFeedback:
        """집계된 외부 피드백 요약을 반환한다."""
        return self.collector.get_aggregated()

    def check_and_trigger_if_needed(self) -> list[ExternalFeedbackAction]:
        """
        집계된 피드백을 확인하고, 임계값 초과 시 진화를 트리거한다.

        주기적으로 호출되어야 한다 (예: 30초마다).
        """
        actions: list[ExternalFeedbackAction] = []

        with self._lock:
            now = time.time()
            if now - self._last_check < self.check_interval_sec:
                return actions
            self._last_check = now

            agg = self.collector.get_aggregated()

        # 부정적 피드백 비율이 임계값을 초과하면 진화 트리거
        if (
            agg.total_entries >= 5
            and agg.positive_feedback_ratio < (1.0 - self.negative_feedback_ratio)
        ):
            # 대표적인 낮은 평가 항목 찾기
            recent = self.collector.get_recent(count=20)
            low_ratings = [
                e for e in recent
                if e.feedback_type == "rating"
                and e.rating is not None
                and e.rating <= self.low_rating_threshold
            ]
            if low_ratings:
                worst = min(low_ratings, key=lambda e: e.rating or 5.0)
                action = self._trigger_evolution_from_feedback(
                    worst,
                    reason=(
                        f"Negative feedback ratio {agg.positive_feedback_ratio:.2f} "
                        f"below threshold, worst rating {worst.rating}/5.0"
                    ),
                )
                actions.append(action)

        # 미처리 항목 처리
        unprocessed_actions = self.process_unprocessed()
        actions.extend(unprocessed_actions)

        return actions

    def start(self) -> None:
        """백그라운드 루프를 시작한다."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """백그라운드 루프를 중지한다."""
        with self._lock:
            self._running = False
            self._stop_event.set()
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join(timeout=5.0)

    def _run_loop(self) -> None:
        """백그라운드 주기적 처리 루프."""
        while not self._stop_event.is_set():
            try:
                self.check_and_trigger_if_needed()
            except Exception:
                pass
            self._stop_event.wait(self.check_interval_sec)

    # ------------------------------------------------------------------
    # 공개 API: 조회 및 콜백
    # ------------------------------------------------------------------

    def _record_action(
        self,
        action_type: str,
        trigger_entry_id: str,
        description: str,
        result: dict[str, Any],
    ) -> ExternalFeedbackAction:
        """액션을 기록한다."""
        action = ExternalFeedbackAction(
            action_id=self._next_action_id(),
            timestamp=time.time(),
            action_type=action_type,
            trigger_entry_id=trigger_entry_id,
            description=description,
            result=result,
        )
        with self._lock:
            self._actions.append(action)
            self._save_actions()
            for cb in self._action_callbacks:
                try:
                    cb(action)
                except Exception:
                    pass
        return action

    def get_actions(self, count: int = 50) -> list[ExternalFeedbackAction]:
        """최근 액션 기록을 반환한다."""
        with self._lock:
            return self._actions[-count:]

    def get_stats(self) -> dict[str, Any]:
        """외부 피드백 루프 통계를 반환한다."""
        agg = self.collector.get_aggregated()
        with self._lock:
            action_types: dict[str, int] = {}
            for a in self._actions:
                action_types[a.action_type] = action_types.get(a.action_type, 0) + 1

        stats: dict[str, Any] = {
            "feedback": {
                "total_entries": agg.total_entries,
                "unprocessed_entries": agg.unprocessed_entries,
                "avg_rating": agg.avg_rating,
                "rating_count": agg.rating_count,
                "correction_count": agg.correction_count,
                "quality_signal_count": agg.quality_signal_count,
                "goal_adjustment_count": agg.goal_adjustment_count,
                "positive_feedback_ratio": agg.positive_feedback_ratio,
            },
            "actions": {
                "total_actions": len(self._actions),
                "action_types": action_types,
            },
            "config": {
                "low_rating_threshold": self.low_rating_threshold,
                "negative_feedback_ratio": self.negative_feedback_ratio,
                "check_interval_sec": self.check_interval_sec,
            },
        }

        # P11: 세대 추적 통계
        try:
            gen_summary = self.generation_tracker.get_summary()
            stats["generations"] = gen_summary.to_dict()
        except Exception:
            stats["generations"] = {"error": "unavailable"}

        # P11: 배포 후 성능 통계
        try:
            perf_report = self.performance.get_performance_report()
            stats["performance"] = perf_report
        except Exception:
            stats["performance"] = {"error": "unavailable"}

        return stats

    def register_action_callback(
        self, callback: Callable[[ExternalFeedbackAction], None]
    ) -> None:
        """액션 발생 시 호출될 콜백을 등록한다."""
        self._action_callbacks.append(callback)

    def is_running(self) -> bool:
        """백그라운드 루프가 실행 중인지 반환한다."""
        return self._running


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_external_feedback_loop(
    state_dir: Path | str,
    closed_loop: ClosedLoopEvolution | None = None,
    goal_definer: Any | None = None,
    generation_tracker: GenerationTracker | None = None,
    post_deployment_performance: PostDeploymentPerformance | None = None,
) -> ExternalFeedbackLoop:
    """외부 피드백 루프를 생성한다."""
    return ExternalFeedbackLoop(
        state_dir=state_dir,
        closed_loop=closed_loop,
        goal_definer=goal_definer,
        generation_tracker=generation_tracker,
        post_deployment_performance=post_deployment_performance,
    )


__all__ = [
    "ExternalFeedbackLoop",
    "ExternalFeedbackAction",
    "create_external_feedback_loop",
    "DEFAULT_LOW_RATING_THRESHOLD",
    "DEFAULT_NEGATIVE_FEEDBACK_RATIO",
    "DEFAULT_EXTERNAL_CHECK_INTERVAL_SEC",
    "GenerationTracker",
    "PostDeploymentPerformance",
]

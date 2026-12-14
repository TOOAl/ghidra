#!/usr/bin/env python3
"""
Phase 14-2: Workshop Integration Hub (Loose Coupling).

언어 학습 공방 어댑터와 코딩 작업실 어댑터를 두뇌 자율 진화 루프에
느슨하게 결합하는 통합 허브입니다.

설계 원칙:
  - 허브 패턴: 두 어댑터를 중앙에서 조정
  - 데이터 교환만 수행: 어댑터 간 직접 의존성 없음
  - 진화 목표 자동 업데이트: 워크숍 결과를 기반으로 목표 진행도 갱신
  - 자동 진화 트리거: 품질 저하 시 진화 사이클 트리거
  - 통합 대시보드 데이터 제공: 두 영역의 상태를 한 화면에 표시
  - 순수 Python 표준 라이브러리
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .closed_loop_evolution import (
    create_closed_loop_evolution,
)
from .coding_workshop_adapter import (
    CodeWorkshopResult,
    create_coding_workshop_adapter,
)
from .evolution_goal_definer import (
    create_evolution_goal_definer,
)
from .language_workshop_adapter import (
    LanguageLearningResult,
    create_language_workshop_adapter,
)
from .performance_feedback import create_feedback_collector

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_AUTO_TRIGGER_THRESHOLD: float = 0.6
DEFAULT_SYNC_INTERVAL_SEC: float = 30.0


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class UnifiedWorkshopMetrics:
    """통합 워크숍 메트릭 (대시보드용)."""

    language_learning_score: float  # 0.0 ~ 1.0
    code_workshop_score: float  # 0.0 ~ 1.0
    combined_score: float  # 0.0 ~ 1.0
    language_sessions: int
    code_changes: int
    brain_evolution_cycles: int
    goals_achieved: int
    total_goals: int
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "language_learning_score": round(self.language_learning_score, 4),
            "code_workshop_score": round(self.code_workshop_score, 4),
            "combined_score": round(self.combined_score, 4),
            "language_sessions": self.language_sessions,
            "code_changes": self.code_changes,
            "brain_evolution_cycles": self.brain_evolution_cycles,
            "goals_achieved": self.goals_achieved,
            "total_goals": self.total_goals,
            "timestamp": self.timestamp,
        }


@dataclass
class HubStats:
    """허브 통합 통계."""

    total_cycles_triggered: int = 0
    total_feedbacks_sent: int = 0
    total_feedbacks_received: int = 0
    last_cycle_time: float | None = None
    is_auto_trigger_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cycles_triggered": self.total_cycles_triggered,
            "total_feedbacks_sent": self.total_feedbacks_sent,
            "total_feedbacks_received": self.total_feedbacks_received,
            "last_cycle_time": self.last_cycle_time,
            "is_auto_trigger_enabled": self.is_auto_trigger_enabled,
        }


# ---------------------------------------------------------------------------
# Workshop Integration Hub
# ---------------------------------------------------------------------------


class WorkshopIntegrationHub:
    """
    워크숍 통합 허브.

    언어 학습 공방과 코딩 작업실 어댑터를 두뇌 자율 진화 루프에
    느슨하게 결합하여, 두 영역의 결과를 진화 루프에 피드백하고
    통합 대시보드 데이터를 제공합니다.
    """

    def __init__(
        self,
        state_dir: Path | str,
        project_root: Path | str | None = None,
        auto_trigger_threshold: float = DEFAULT_AUTO_TRIGGER_THRESHOLD,
        sync_interval_sec: float = DEFAULT_SYNC_INTERVAL_SEC,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.project_root = Path(project_root or Path.cwd())

        # 구성 요소 생성 (각각 독립적)
        self.language_adapter = create_language_workshop_adapter(
            state_dir=self.state_dir / "language"
        )
        self.coding_adapter = create_coding_workshop_adapter(
            state_dir=self.state_dir / "coding",
            project_root=self.project_root,
        )
        self.feedback_collector = create_feedback_collector()
        self.evolution = create_closed_loop_evolution(
            state_dir=self.state_dir / "evolution",
            project_root=self.project_root,
        )
        self.goal_definer = create_evolution_goal_definer(
            state_dir=self.state_dir / "goals"
        )

        # 어댑터를 두뇌 루프에 연결 (느슨한 결합)
        self.language_adapter.connect_to_brain(
            meta_learner=self.evolution.evolution_pipeline.meta_learner,
            feedback_collector=self.feedback_collector,
            auto_feed=False,  # 기본적으로는 수동 피드백 (안전성 우선)
        )
        self.coding_adapter.connect_to_brain(
            self_coder=self.evolution.evolution_pipeline.self_coder,
            auto_feed=False,  # 기본적으로는 수동 피드백 (안전성 우선)
        )

        # 설정
        self.auto_trigger_threshold = max(0.0, min(1.0, auto_trigger_threshold))
        self.sync_interval_sec = max(5.0, sync_interval_sec)

        # 상태
        self._lock = threading.RLock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._counter = [0]
        self._cycle_callbacks: list[Callable] = []
        self._stats = HubStats()

        self._metrics_path = self.state_dir / "unified_metrics.json"
        self._load_metrics()

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"hub_{self._counter[0]:06d}"

    def _load_metrics(self) -> None:
        """기존 메트릭을 디스크에서 로드."""
        try:
            if self._metrics_path.exists():
                import json

                data = json.loads(
                    self._metrics_path.read_text(encoding="utf-8")
                )
                self._stats = HubStats(
                    total_cycles_triggered=data.get("total_cycles_triggered", 0),
                    total_feedbacks_sent=data.get("total_feedbacks_sent", 0),
                    total_feedbacks_received=data.get(
                        "total_feedbacks_received", 0
                    ),
                    last_cycle_time=data.get("last_cycle_time"),
                    is_auto_trigger_enabled=data.get(
                        "is_auto_trigger_enabled", False
                    ),
                )
        except Exception:
            pass

    def _save_metrics(self) -> None:
        """메트릭을 디스크에 저장."""
        try:
            import json

            data = self._stats.to_dict()
            self._metrics_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public API: Record from workshops
    # ------------------------------------------------------------------

    def record_language_session(
        self,
        task_type: str,
        performance: float,
        confidence: float,
        samples_count: int,
        latency_ms: float,
        details: dict[str, Any] | None = None,
    ) -> LanguageLearningResult:
        """언어 학습 세션 기록 및 두뇌 루프 피드백."""
        result = self.language_adapter.record_session(
            task_type=task_type,
            performance=performance,
            confidence=confidence,
            samples_count=samples_count,
            latency_ms=latency_ms,
            details=details,
        )

        with self._lock:
            self._stats.total_feedbacks_sent += 1
            self._save_metrics()

        # 품질 저하 시 진화 트리거
        self._check_auto_trigger(
            confidence=confidence, error_rate=1.0 - performance
        )

        return result

    def record_code_change(
        self,
        change_type: str,
        file_path: str,
        description: str,
        old_code: str,
        new_code: str,
        performance_improvement: float,
        confidence: float,
        verification_passed: bool = False,
        details: dict[str, Any] | None = None,
    ) -> CodeWorkshopResult:
        """코드 변경 기록 및 두뇌 루프 피드백."""
        result = self.coding_adapter.record_change(
            change_type=change_type,
            file_path=file_path,
            description=description,
            old_code=old_code,
            new_code=new_code,
            performance_improvement=performance_improvement,
            confidence=confidence,
            verification_passed=verification_passed,
            details=details,
        )

        with self._lock:
            self._stats.total_feedbacks_sent += 1
            self._save_metrics()

        # 품질 저하 시 진화 트리거
        self._check_auto_trigger(
            confidence=confidence, error_rate=1.0 - confidence
        )

        return result

    # ------------------------------------------------------------------
    # Public API: Manual feedback to brain
    # ------------------------------------------------------------------

    def feed_language_to_brain(self) -> dict[str, Any] | None:
        """언어 학습 결과를 수동으로 두뇌 메타학습기에 피드백."""
        result = self.language_adapter.feed_to_meta_learner()
        if result:
            with self._lock:
                self._stats.total_feedbacks_sent += 1
                self._save_metrics()
        return result

    def feed_code_to_brain(self) -> Any | None:
        """코드 작업실 결과를 수동으로 두뇌 SelfCoder에 피드백."""
        result = self.coding_adapter.feed_to_self_coder()
        if result:
            with self._lock:
                self._stats.total_feedbacks_sent += 1
                self._save_metrics()
        return result

    def feed_all_to_brain(self) -> dict[str, Any]:
        """모든 워크숍 결과를 두뇌에 피드백."""
        lang_result = self.feed_language_to_brain()
        code_result = self.feed_code_to_brain()

        return {
            "language_feedback": lang_result is not None,
            "code_feedback": code_result is not None,
            "language_result": lang_result,
            "code_result": code_result.to_dict() if code_result else None,
        }

    # ------------------------------------------------------------------
    # Public API: Evolution cycle
    # ------------------------------------------------------------------

    def trigger_evolution(self, triggered_by: str = "manual") -> Any:
        """두뇌 진화 사이클 수동 트리거."""
        result = self.evolution.run_cycle(triggered_by=triggered_by)

        with self._lock:
            self._stats.total_cycles_triggered += 1
            self._stats.last_cycle_time = result.timestamp
            self._save_metrics()

        # 진화 목표 업데이트
        self._update_goals_from_evolution(result)

        return result

    def _check_auto_trigger(
        self, confidence: float, error_rate: float
    ) -> None:
        """품질 저하 시 자동 진화 트리거."""
        if not self._running:
            return

        if confidence < self.auto_trigger_threshold or error_rate > 0.3:
            try:
                self.trigger_evolution(triggered_by="auto_quality_degradation")
            except Exception:
                pass

    def _update_goals_from_evolution(self, evolution_result: Any) -> None:
        """진화 결과를 기반으로 진화 목표 업데이트."""
        try:
            if evolution_result and evolution_result.evaluation:
                ev = evolution_result.evaluation
                self.goal_definer.update_from_quality_metrics(
                    avg_confidence=ev.after_snapshot.confidence,
                    avg_latency_ms=ev.after_snapshot.latency_ms,
                    avg_error_rate=ev.after_snapshot.error_rate,
                    patch_success_rate=(
                        1.0 if evolution_result.change_kept else 0.0
                    ),
                )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public API: Unified dashboard data
    # ------------------------------------------------------------------

    def get_unified_metrics(self) -> UnifiedWorkshopMetrics:
        """통합 대시보드용 메트릭 조회."""
        lang_stats = self.language_adapter.get_stats()
        code_stats = self.coding_adapter.get_stats()
        evo_status = self.evolution.get_status()
        goal_summary = self.goal_definer.get_goal_set_dict()

        lang_perf = lang_stats.avg_performance
        code_perf = code_stats.avg_performance_improvement
        combined = (lang_perf + code_perf) / 2.0 if (
            lang_stats.total_sessions > 0 or code_stats.total_changes > 0
        ) else 0.0

        return UnifiedWorkshopMetrics(
            language_learning_score=lang_perf,
            code_workshop_score=code_perf,
            combined_score=combined,
            language_sessions=lang_stats.total_sessions,
            code_changes=code_stats.total_changes,
            brain_evolution_cycles=evo_status.total_cycles,
            goals_achieved=goal_summary.get("achieved_goals", 0),
            total_goals=goal_summary.get("total_goals", 0),
        )

    def get_language_recent(self, count: int = 10) -> list[LanguageLearningResult]:
        """최근 언어 학습 결과."""
        return self.language_adapter.get_recent_results(count=count)

    def get_code_recent(self, count: int = 10) -> list[CodeWorkshopResult]:
        """최근 코딩 작업실 결과."""
        return self.coding_adapter.get_recent_results(count=count)

    def get_hub_stats(self) -> HubStats:
        """허브 통계 조회."""
        with self._lock:
            return HubStats(
                total_cycles_triggered=self._stats.total_cycles_triggered,
                total_feedbacks_sent=self._stats.total_feedbacks_sent,
                total_feedbacks_received=self._stats.total_feedbacks_received,
                last_cycle_time=self._stats.last_cycle_time,
                is_auto_trigger_enabled=self._stats.is_auto_trigger_enabled,
            )

    def get_evolution_status(self) -> Any:
        """두뇌 진화 상태 조회."""
        return self.evolution.get_status()

    def get_goal_progress(self) -> dict[str, Any]:
        """진화 목표 진행도 조회."""
        return self.goal_definer.get_goal_set_dict()

    # ------------------------------------------------------------------
    # Lifecycle: Auto-trigger mode
    # ------------------------------------------------------------------

    def start_auto_trigger(self) -> None:
        """자동 진화 트리거 시작 (품질 저하 시 자동으로 진화 사이클 실행)."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._stats.is_auto_trigger_enabled = True
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
            self._save_metrics()

    def stop_auto_trigger(self) -> None:
        """자동 진화 트리거 중지."""
        with self._lock:
            self._running = False
            self._stop_event.set()
            self._stats.is_auto_trigger_enabled = False
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join(timeout=5.0)
        self._save_metrics()

    def _run_loop(self) -> None:
        """자동 트리거 메인 루프."""
        last_sync = 0.0

        while not self._stop_event.is_set():
            now = time.time()

            if now - last_sync >= self.sync_interval_sec:
                # 주기적으로 두 어댑터의 최신 결과를 확인하고
                # 품질이 임계값 이하이면 진화 트리거
                lang_recent = self.language_adapter.get_recent_results(count=1)
                code_recent = self.coding_adapter.get_recent_results(count=1)

                if lang_recent:
                    r = lang_recent[0]
                    if r.confidence < self.auto_trigger_threshold:
                        self.trigger_evolution(
                            triggered_by="auto_language_degradation"
                        )

                if code_recent:
                    r = code_recent[0]
                    if r.confidence < self.auto_trigger_threshold:
                        self.trigger_evolution(
                            triggered_by="auto_code_degradation"
                        )

                last_sync = now

            self._stop_event.wait(1.0)

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def register_cycle_callback(
        self, callback: Callable
    ) -> None:
        """진화 사이클 완료 시 호출될 콜백 등록."""
        self._cycle_callbacks.append(callback)
        self.evolution.register_cycle_callback(callback)

    # ------------------------------------------------------------------
    # Disconnect (loose coupling: 언제든 분리 가능)
    # ------------------------------------------------------------------

    def disconnect_all(self) -> None:
        """모든 어댑터를 두뇌에서 분리 (느슨한 결합의 핵심)."""
        self.stop_auto_trigger()
        self.language_adapter.disconnect_from_brain()
        self.coding_adapter.disconnect_from_brain()


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_workshop_integration_hub(
    state_dir: Path | str,
    project_root: Path | str | None = None,
) -> WorkshopIntegrationHub:
    """워크숍 통합 허브 생성."""
    return WorkshopIntegrationHub(
        state_dir=state_dir,
        project_root=project_root,
    )


__all__ = [
    "UnifiedWorkshopMetrics",
    "HubStats",
    "WorkshopIntegrationHub",
    "create_workshop_integration_hub",
    "DEFAULT_AUTO_TRIGGER_THRESHOLD",
    "DEFAULT_SYNC_INTERVAL_SEC",
]

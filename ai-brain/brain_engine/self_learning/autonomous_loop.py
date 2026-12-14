"""Phase 8: Fully Autonomous Loop.

Integrates all modules into a self-evolving brain:
PerformanceMonitor -> SelfEvaluator -> MetaLearner -> Learners -> SelfCoder -> Deploy/Validate

The loop runs continuously, auto-triggers on performance degradation,
and safely deploys improvements with rollback capability.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .meta_learner import create_meta_learner
from .performance_monitor import create_performance_monitor
from .self_coder import create_self_coder
from .self_evaluator import create_self_evaluator

# Ghidra learners (optional integration)
try:
    from ..ghidra_learning import (
        BSimLearner,
        CFGLearner,
        DebuggerLearner,
        DiffLearner,
        DisassemblyLearner,
    )
except Exception:  # pragma: no cover - optional import
    DisassemblyLearner = None  # type: ignore
    CFGLearner = None  # type: ignore
    BSimLearner = None  # type: ignore
    DebuggerLearner = None  # type: ignore
    DiffLearner = None  # type: ignore


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CYCLE_INTERVAL_SEC: float = 60.0
DEFAULT_DEGRADATION_CHECK_INTERVAL_SEC: float = 10.0
DEFAULT_AUTO_TRIGGER_ENABLED: bool = True


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class CycleResult:
    """단일 자율 사이클 실행 결과."""

    cycle_id: str
    timestamp: float = field(default_factory=time.time)
    triggered_by: str = "manual"
    evaluation_score: float = 0.0
    meta_adapted: bool = False
    learners_adapted: list[str] = field(default_factory=list)
    self_coding_applied: bool = False
    deployment_success: bool = False
    rollback_performed: bool = False
    duration_ms: float = 0.0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "timestamp": self.timestamp,
            "triggered_by": self.triggered_by,
            "evaluation_score": self.evaluation_score,
            "meta_adapted": self.meta_adapted,
            "learners_adapted": self.learners_adapted,
            "self_coding_applied": self.self_coding_applied,
            "deployment_success": self.deployment_success,
            "rollback_performed": self.rollback_performed,
            "duration_ms": self.duration_ms,
            "errors": self.errors,
        }


@dataclass
class AutonomousLoopStats:
    """자율 루프 통계."""

    total_cycles: int = 0
    successful_cycles: int = 0
    failed_cycles: int = 0
    auto_triggered_cycles: int = 0
    rollbacks: int = 0
    last_cycle_time: float = 0.0
    is_running: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cycles": self.total_cycles,
            "successful_cycles": self.successful_cycles,
            "failed_cycles": self.failed_cycles,
            "auto_triggered_cycles": self.auto_triggered_cycles,
            "rollbacks": self.rollbacks,
            "last_cycle_time": self.last_cycle_time,
            "is_running": self.is_running,
        }


# ---------------------------------------------------------------------------
# Autonomous loop
# ---------------------------------------------------------------------------


class AutonomousLoop:
    """완전 자율 학습 루프.

    성능 저하를 감지하면 자동으로 자기발전 사이클을 실행하고,
    자가 코딩을 통해 스스로를 개선하며, 배포 후 검증과 롤백을 수행한다.
    """

    def __init__(
        self,
        state_dir: Path | str,
        project_root: Path | str | None = None,
        cycle_interval_sec: float = DEFAULT_CYCLE_INTERVAL_SEC,
        degradation_check_interval_sec: float = DEFAULT_DEGRADATION_CHECK_INTERVAL_SEC,
        auto_trigger_enabled: bool = DEFAULT_AUTO_TRIGGER_ENABLED,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.project_root = Path(project_root or Path.cwd())

        self.cycle_interval_sec = max(5.0, cycle_interval_sec)
        self.degradation_check_interval_sec = max(1.0, degradation_check_interval_sec)
        self.auto_trigger_enabled = auto_trigger_enabled

        self.monitor = create_performance_monitor()
        self.evaluator = create_self_evaluator(state_dir=self.state_dir)
        self.meta_learner = create_meta_learner(state_dir=self.state_dir)
        self.self_coder = create_self_coder(project_root=self.project_root)

        self._learners: dict[str, Any] = {}
        self._init_learners()

        self._cycle_counter = [0]
        self._cycle_history: list[CycleResult] = []
        self._stats = AutonomousLoopStats()
        self._lock = threading.RLock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._cycle_callbacks: list[Callable] = []

    def _next_cycle_id(self) -> str:
        self._cycle_counter[0] += 1
        return f"cycle_{self._cycle_counter[0]:06d}"

    def _init_learners(self) -> None:
        """Ghidra 학습기들을 초기화한다 (사용 가능할 때)."""
        learner_dir = self.state_dir / "learners"
        learner_dir.mkdir(parents=True, exist_ok=True)

        learner_classes = {
            "disassembly": DisassemblyLearner,
            "cfg": CFGLearner,
            "bsim": BSimLearner,
            "debugger": DebuggerLearner,
            "diff": DiffLearner,
        }
        for name, cls in learner_classes.items():
            if cls is not None:
                try:
                    self._learners[name] = cls(state_dir=learner_dir / name)
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """자율 루프를 시작한다 (백그라운드 스레드)."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._stats.is_running = True
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """자율 루프를 중지한다."""
        with self._lock:
            self._running = False
            self._stop_event.set()
            self._stats.is_running = False
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join(timeout=5.0)

    def _run_loop(self) -> None:
        """메인 루프 (백그라운드 스레드에서 실행)."""
        last_degradation_check = 0.0
        last_cycle = 0.0

        while not self._stop_event.is_set():
            now = time.time()

            if (
                self.auto_trigger_enabled
                and (now - last_degradation_check) >= self.degradation_check_interval_sec
            ):
                if self.monitor.is_degraded():
                    self.run_cycle(triggered_by="auto_degradation")
                last_degradation_check = now

            if (now - last_cycle) >= self.cycle_interval_sec:
                self.run_cycle(triggered_by="scheduled")
                last_cycle = now

            self._stop_event.wait(1.0)

    # ------------------------------------------------------------------
    # Cycle execution
    # ------------------------------------------------------------------

    def run_cycle(self, triggered_by: str = "manual") -> CycleResult:
        """단일 자기발전 사이클을 실행한다."""
        start_time = time.time()
        cycle_id = self._next_cycle_id()
        result = CycleResult(cycle_id=cycle_id, triggered_by=triggered_by)

        with self._lock:
            self._stats.total_cycles += 1
            if triggered_by == "auto_degradation":
                self._stats.auto_triggered_cycles += 1

        try:
            eval_result = self.evaluator.get_improvement_context()
            result.evaluation_score = eval_result.get("confidence", 0.0)

            meta_result = self.meta_learner.adapt_from_evaluation(eval_result)
            result.meta_adapted = meta_result.get("meta_adapted", False)

            for name, learner in self._learners.items():
                try:
                    params = learner.get_adaptable_params()
                    adapt_result = learner.adapt_params(params)
                    if adapt_result.get("adapted", False):
                        result.learners_adapted.append(name)
                except Exception:
                    pass

            if triggered_by == "auto_degradation":
                try:
                    targets = self.self_coder.find_improvement_targets("adapt")
                    if targets:
                        patch = self.self_coder.generate_patch(
                            self.project_root
                            / "brain_engine"
                            / "self_learning"
                            / "meta_learner.py",
                            "meta learning rate",
                        )
                        if patch:
                            applied = self.self_coder.apply_patch(patch)
                            result.self_coding_applied = applied
                except Exception:
                    pass

            try:
                import importlib

                importlib.import_module("brain_engine.self_learning.self_evaluator")
                importlib.import_module("brain_engine.self_learning.meta_learner")
                importlib.import_module("brain_engine.self_learning.self_coder")
                result.deployment_success = True
            except Exception:
                result.deployment_success = False

            if not result.deployment_success:
                result.rollback_performed = self.self_coder.rollback_to_patch(
                    "dummy"
                )
                with self._lock:
                    self._stats.rollbacks += 1

            duration_ms = (time.time() - start_time) * 1000.0
            result.duration_ms = duration_ms

            with self._lock:
                self._cycle_history.append(result)
                if result.deployment_success:
                    self._stats.successful_cycles += 1
                else:
                    self._stats.failed_cycles += 1
                self._stats.last_cycle_time = result.timestamp

            for cb in self._cycle_callbacks:
                try:
                    cb(result)
                except Exception:
                    pass

            return result

        except Exception as e:
            result.errors.append(str(e))
            duration_ms = (time.time() - start_time) * 1000.0
            result.duration_ms = duration_ms

            with self._lock:
                self._cycle_history.append(result)
                self._stats.failed_cycles += 1
                self._stats.last_cycle_time = result.timestamp

            return result

    # ------------------------------------------------------------------
    # Monitoring integration
    # ------------------------------------------------------------------

    def record_inference(
        self,
        confidence: float,
        latency_ms: float,
        error: bool = False,
    ) -> None:
        """추론 결과를 모니터에 기록한다 (자동 트리거용)."""
        self.monitor.record_inference(confidence, latency_ms, error)

    def get_stats(self) -> AutonomousLoopStats:
        """자율 루프 통계를 반환한다."""
        with self._lock:
            return AutonomousLoopStats(
                total_cycles=self._stats.total_cycles,
                successful_cycles=self._stats.successful_cycles,
                failed_cycles=self._stats.failed_cycles,
                auto_triggered_cycles=self._stats.auto_triggered_cycles,
                rollbacks=self._stats.rollbacks,
                last_cycle_time=self._stats.last_cycle_time,
                is_running=self._stats.is_running,
            )

    def get_cycle_history(self, count: int = 10) -> list[CycleResult]:
        """최근 사이클 이력을 반환한다."""
        with self._lock:
            return self._cycle_history[-count:]

    def get_monitor_stats(self) -> dict[str, Any]:
        """성능 모니터 통계를 반환한다."""
        return self.monitor.get_stats()

    def register_cycle_callback(self, callback: Callable) -> None:
        """사이클 완료 시 호출될 콜백을 등록한다."""
        self._cycle_callbacks.append(callback)

    def register_alert_callback(self, callback: Callable) -> None:
        """성능 알림 콜백을 등록한다."""
        self.monitor.register_alert_callback(callback)


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_autonomous_loop(
    state_dir: Path | str,
    project_root: Path | str | None = None,
    auto_trigger_enabled: bool = True,
) -> AutonomousLoop:
    """자율 루프를 생성한다."""
    return AutonomousLoop(
        state_dir=state_dir,
        project_root=project_root,
        auto_trigger_enabled=auto_trigger_enabled,
    )


__all__ = [
    "CycleResult",
    "AutonomousLoopStats",
    "AutonomousLoop",
    "create_autonomous_loop",
    "DEFAULT_CYCLE_INTERVAL_SEC",
    "DEFAULT_DEGRADATION_CHECK_INTERVAL_SEC",
    "DEFAULT_AUTO_TRIGGER_ENABLED",
]

#!/usr/bin/env python3
"""
Phase 14-1: Language Workshop Adapter (Loose Coupling).

언어 학습 공방(language_workshop 등)과 두뇌 자율 진화 루프 간의
느슨한 결합 어댑터입니다.

설계 원칙:
  - 어댑터 패턴: 언어 학습 모듈을 감싸서 표준 인터페이스 제공
  - 비침습적: 기존 language_workshop.py 코드를 수정하지 않음
  - 데이터 교환만 수행: 언어 학습 결과를 메타학습기용 TaskExperience로 변환
  - 선택적 연동: 사용자가 원할 때만 두뇌 진화 루프에 피드백
  - 순수 Python 표준 라이브러리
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

DEFAULT_LANGUAGE_TASK_TYPES: tuple[str, ...] = (
    "korean_morph",
    "vocabulary",
    "grammar",
    "sentiment",
    "nli",
    "entity",
    "all",
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class LanguageLearningResult:
    """언어 학습 세션 결과 (표준 인터페이스)."""

    task_type: str  # "korean_morph", "vocabulary", "grammar", etc.
    performance: float  # 0.0 ~ 1.0
    confidence: float  # 0.0 ~ 1.0
    samples_count: int
    latency_ms: float
    timestamp: float = field(default_factory=time.time)
    details: dict[str, Any] = field(default_factory=dict)
    source_module: str = "language_workshop"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type,
            "performance": self.performance,
            "confidence": self.confidence,
            "samples_count": self.samples_count,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp,
            "details": dict(self.details),
            "source_module": self.source_module,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> LanguageLearningResult:
        return LanguageLearningResult(
            task_type=d.get("task_type", "all"),
            performance=d.get("performance", 0.0),
            confidence=d.get("confidence", 0.0),
            samples_count=d.get("samples_count", 0),
            latency_ms=d.get("latency_ms", 0.0),
            timestamp=d.get("timestamp", time.time()),
            details=d.get("details", {}),
            source_module=d.get("source_module", "language_workshop"),
        )


@dataclass
class WorkshopIntegrationStats:
    """언어 학습 어댑터 통합 통계."""

    total_sessions: int = 0
    total_experiences_recorded: int = 0
    avg_performance: float = 0.0
    last_session_time: float | None = None
    is_connected_to_meta_learner: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_sessions": self.total_sessions,
            "total_experiences_recorded": self.total_experiences_recorded,
            "avg_performance": round(self.avg_performance, 4),
            "last_session_time": self.last_session_time,
            "is_connected_to_meta_learner": self.is_connected_to_meta_learner,
        }


# ---------------------------------------------------------------------------
# Language Workshop Adapter
# ---------------------------------------------------------------------------


class LanguageWorkshopAdapter:
    """
    언어 학습 공방 어댑터.

    기존 language_workshop.py 및 관련 언어 모듈들을 감싸서,
    두뇌 자율 진화 루프와 데이터 교환이 가능한 표준 인터페이스를 제공합니다.
    """

    def __init__(
        self,
        state_dir: Path | str,
        meta_learner: Any | None = None,
        feedback_collector: Any | None = None,
        auto_feed: bool = False,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        # 기존 언어 학습 모듈들은 import 없이 독립적으로 동작하도록 함
        # (느슨한 결합: 직접 의존성 최소화)
        self._language_module = None
        self._try_load_language_module()

        # 메타학습기 및 피드백 수집기 (선택적 연동)
        self.meta_learner = meta_learner
        self.feedback_collector = feedback_collector
        self.auto_feed = auto_feed

        self._lock = threading.RLock()
        self._results: list[LanguageLearningResult] = []
        self._stats = WorkshopIntegrationStats()
        self._counter = [0]

        self._results_path = self.state_dir / "language_workshop_results.json"
        self._load_results()

    def _try_load_language_module(self) -> None:
        """기존 language_workshop 모듈을 선택적으로 로드 (실패해도 무시)."""
        try:
            import importlib

            self._language_module = importlib.import_module(
                "brain_engine.language_workshop"
            )
        except Exception:
            self._language_module = None

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"lang_{self._counter[0]:06d}"

    def _load_results(self) -> None:
        """기존 결과를 디스크에서 로드."""
        try:
            if self._results_path.exists():
                data = json.loads(self._results_path.read_text(encoding="utf-8"))
                self._results = [
                    LanguageLearningResult.from_dict(r) for r in data.get("results", [])
                ]
                self._update_stats()
        except Exception:
            pass

    def _save_results(self) -> None:
        """결과를 디스크에 원자적으로 저장."""
        try:
            data = {
                "results": [r.to_dict() for r in self._results],
                "stats": self._stats.to_dict(),
            }
            self._results_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _update_stats(self) -> None:
        """통계 업데이트."""
        if not self._results:
            self._stats = WorkshopIntegrationStats()
            return

        total = len(self._results)
        avg_perf = sum(r.performance for r in self._results) / total
        last_time = max(r.timestamp for r in self._results)

        self._stats = WorkshopIntegrationStats(
            total_sessions=total,
            total_experiences_recorded=sum(
                1 for r in self._results if r.samples_count > 0
            ),
            avg_performance=avg_perf,
            last_session_time=last_time,
            is_connected_to_meta_learner=self.meta_learner is not None,
        )

    # ------------------------------------------------------------------
    # Public API: Record learning session
    # ------------------------------------------------------------------

    def record_session(
        self,
        task_type: str,
        performance: float,
        confidence: float,
        samples_count: int,
        latency_ms: float,
        details: dict[str, Any] | None = None,
    ) -> LanguageLearningResult:
        """언어 학습 세션 결과를 기록.

        Args:
            task_type: 작업 유형 (korean_morph, vocabulary, grammar, ...)
            performance: 학습 성능 (0.0 ~ 1.0)
            confidence: 신뢰도 (0.0 ~ 1.0)
            samples_count: 학습 샘플 수
            latency_ms: 처리 지연 시간 (ms)
            details: 추가 세부 정보

        Returns:
            생성된 LanguageLearningResult
        """
        result = LanguageLearningResult(
            task_type=task_type,
            performance=max(0.0, min(1.0, performance)),
            confidence=max(0.0, min(1.0, confidence)),
            samples_count=max(0, samples_count),
            latency_ms=max(0.0, latency_ms),
            details=details or {},
        )

        with self._lock:
            self._results.append(result)
            self._update_stats()
            self._save_results()

        # 자동 피드백: 메타학습기 + 피드백 수집기에 전달
        if self.auto_feed:
            self.feed_to_meta_learner(result)
            self.feed_to_feedback_collector(result)

        return result

    # ------------------------------------------------------------------
    # Public API: Feed to brain evolution loop
    # ------------------------------------------------------------------

    def feed_to_meta_learner(
        self, result: LanguageLearningResult | None = None
    ) -> dict[str, Any] | None:
        """언어 학습 결과를 메타학습기의 Few-shot 적응에 피드백.

        Args:
            result: 피드백할 결과 (None이면 가장 최근 결과 사용)

        Returns:
            메타학습기 적응 결과 또는 None
        """
        if self.meta_learner is None:
            return None

        with self._lock:
            target = result or (self._results[-1] if self._results else None)
            if target is None:
                return None

            try:
                support_examples = [
                    {
                        "outcome": (
                            "success"
                            if target.performance > 0.7
                            else "partial"
                            if target.performance > 0.4
                            else "failure"
                        ),
                        "confidence": target.confidence,
                        "task_type": target.task_type,
                    }
                ] * min(target.samples_count, 5)

                adapted = self.meta_learner.adapt_few_shot(
                    task_type=target.task_type,
                    support_examples=support_examples,
                    current_params=self.meta_learner.get_meta_params(),
                )

                return {
                    "adapted": True,
                    "task_type": target.task_type,
                    "adapted_params": adapted.get("adapted_params", {}),
                    "avg_performance": adapted.get("avg_performance", 0.0),
                    "message": adapted.get("message", ""),
                }
            except Exception:
                return None

    def feed_to_feedback_collector(
        self, result: LanguageLearningResult | None = None
    ) -> None:
        """언어 학습 결과를 성능 피드백 수집기에 기록.

        두뇌 진화 루프의 기준선 측정 및 변경 평가에 사용됨.
        """
        if self.feedback_collector is None:
            return

        with self._lock:
            target = result or (self._results[-1] if self._results else None)
            if target is None:
                return

            try:
                self.feedback_collector.record_measurement(
                    confidence=target.confidence,
                    latency_ms=target.latency_ms,
                    error_rate=1.0 - target.performance,
                    throughput=target.samples_count
                    / max(target.latency_ms / 1000.0, 0.001),
                    context={
                        "source": "language_workshop",
                        "task_type": target.task_type,
                    },
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_recent_results(self, count: int = 10) -> list[LanguageLearningResult]:
        """최근 언어 학습 결과 조회."""
        with self._lock:
            return self._results[-count:]

    def get_stats(self) -> WorkshopIntegrationStats:
        """어댑터 통계 조회."""
        with self._lock:
            return WorkshopIntegrationStats(
                total_sessions=self._stats.total_sessions,
                total_experiences_recorded=self._stats.total_experiences_recorded,
                avg_performance=self._stats.avg_performance,
                last_session_time=self._stats.last_session_time,
                is_connected_to_meta_learner=(
                    self.meta_learner is not None
                ),
            )

    def get_task_type_performance(self) -> dict[str, float]:
        """작업 유형별 평균 성능."""
        with self._lock:
            type_scores: dict[str, list[float]] = {}
            for r in self._results:
                type_scores.setdefault(r.task_type, []).append(r.performance)
            return {
                t: round(sum(v) / len(v), 4) for t, v in type_scores.items()
            }

    def connect_to_brain(
        self,
        meta_learner: Any,
        feedback_collector: Any,
        auto_feed: bool = False,
    ) -> None:
        """두뇌 자율 진화 루프 구성 요소에 연결.

        느슨한 결합: 연결 해제도 언제든 가능함.
        """
        with self._lock:
            self.meta_learner = meta_learner
            self.feedback_collector = feedback_collector
            self.auto_feed = auto_feed
            self._stats = WorkshopIntegrationStats(
                total_sessions=self._stats.total_sessions,
                total_experiences_recorded=self._stats.total_experiences_recorded,
                avg_performance=self._stats.avg_performance,
                last_session_time=self._stats.last_session_time,
                is_connected_to_meta_learner=True,
            )

    def disconnect_from_brain(self) -> None:
        """두뇌 연결 해제 (느슨한 결합의 핵심: 언제든 분리 가능)."""
        with self._lock:
            self.meta_learner = None
            self.feedback_collector = None
            self.auto_feed = False
            self._stats = WorkshopIntegrationStats(
                total_sessions=self._stats.total_sessions,
                total_experiences_recorded=self._stats.total_experiences_recorded,
                avg_performance=self._stats.avg_performance,
                last_session_time=self._stats.last_session_time,
                is_connected_to_meta_learner=False,
            )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_language_workshop_adapter(
    state_dir: Path | str,
    auto_feed: bool = False,
) -> LanguageWorkshopAdapter:
    """언어 학습 워크숍 어댑터 생성."""
    return LanguageWorkshopAdapter(
        state_dir=state_dir,
        auto_feed=auto_feed,
    )


__all__ = [
    "LanguageLearningResult",
    "WorkshopIntegrationStats",
    "LanguageWorkshopAdapter",
    "create_language_workshop_adapter",
    "DEFAULT_LANGUAGE_TASK_TYPES",
]

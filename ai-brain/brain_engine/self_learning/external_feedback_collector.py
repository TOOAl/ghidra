#!/usr/bin/env python3
"""
Phase 14-5: External Feedback Collector.

외부 소스로부터 피드백을 수집하고 진화 루프에 주입하는 수집기.

수집 소스:
  1. 사용자 평가 (GUI 채팅에서 thumbs up/down, 1-5점 평가, 수정 제안)
  2. 분석 품질 신호 (real_world_pipeline에서 전송된 confidence/latency/error_rate)
  3. 챗 상호작용 신호 (사용자 질문/응답 패턴)
  4. 수동 목표 조정 (사용자가 진화 목표를 직접 변경)

수집된 피드백은 state_dir/external_feedback/에 JSON으로 영구 저장되며,
진화 목표 조정 및 진화 사이클 트리거에 사용된다.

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

DEFAULT_MAX_FEEDBACK_ENTRIES: int = 10_000
DEFAULT_FEEDBACK_RETENTION_DAYS: int = 30


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class FeedbackEntry:
    """단일 외부 피드백 항목."""

    entry_id: str
    timestamp: float
    source: str  # "user", "analysis", "system", "manual"
    feedback_type: str  # "rating", "correction", "quality", "goal_adjustment"
    content: str  # 피드백 내용 (텍스트)
    rating: float | None = None  # 1.0 ~ 5.0 사용자 평가 (선택)
    confidence: float = 0.5  # 피드백 자체의 신뢰도 (0.0 ~ 1.0)
    metadata: dict[str, Any] = field(default_factory=dict)
    processed: bool = False  # 진화 루프에 주입되었는지 여부

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "timestamp": self.timestamp,
            "source": self.source,
            "feedback_type": self.feedback_type,
            "content": self.content,
            "rating": self.rating,
            "confidence": self.confidence,
            "metadata": dict(self.metadata),
            "processed": self.processed,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FeedbackEntry:
        return cls(
            entry_id=d["entry_id"],
            timestamp=d["timestamp"],
            source=d["source"],
            feedback_type=d["feedback_type"],
            content=d["content"],
            rating=d.get("rating"),
            confidence=d.get("confidence", 0.5),
            metadata=d.get("metadata", {}),
            processed=d.get("processed", False),
        )


@dataclass
class AggregatedFeedback:
    """집계된 외부 피드백 요약."""

    total_entries: int
    unprocessed_entries: int
    avg_rating: float | None
    rating_count: int
    correction_count: int
    quality_signal_count: int
    goal_adjustment_count: int
    positive_feedback_ratio: float  # 0.0 ~ 1.0
    last_updated: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_entries": self.total_entries,
            "unprocessed_entries": self.unprocessed_entries,
            "avg_rating": self.avg_rating,
            "rating_count": self.rating_count,
            "correction_count": self.correction_count,
            "quality_signal_count": self.quality_signal_count,
            "goal_adjustment_count": self.goal_adjustment_count,
            "positive_feedback_ratio": self.positive_feedback_ratio,
            "last_updated": self.last_updated,
        }


# ---------------------------------------------------------------------------
# External Feedback Collector
# ---------------------------------------------------------------------------


class ExternalFeedbackCollector:
    """
    외부 피드백을 수집하고 관리하는 수집기.

    GUI 채팅, 분석 파이프라인, 사용자 수동 입력 등에서 들어오는
    피드백을 JSON 파일에 영구 저장하고, 진화 루프에 주입할 수 있도록
    집계·필터링 기능을 제공한다.
    """

    def __init__(
        self,
        state_dir: Path | str,
        max_entries: int = DEFAULT_MAX_FEEDBACK_ENTRIES,
        retention_days: int = DEFAULT_FEEDBACK_RETENTION_DAYS,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.feedback_dir = self.state_dir / "external_feedback"
        self.feedback_dir.mkdir(parents=True, exist_ok=True)

        self.max_entries = max(100, max_entries)
        self.retention_days = max(1, retention_days)

        self._lock = threading.RLock()
        self._entries: dict[str, FeedbackEntry] = {}
        self._counter = [0]

        self._load_existing()

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"ext_fb_{self._counter[0]:06d}"

    def _entry_path(self, entry_id: str) -> Path:
        return self.feedback_dir / f"{entry_id}.json"

    def _load_existing(self) -> None:
        """디스크에서 기존 피드백 항목을 로드한다."""
        try:
            for p in sorted(self.feedback_dir.glob("*.json")):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    entry = FeedbackEntry.from_dict(data)
                    self._entries[entry.entry_id] = entry
                    if entry.entry_id.startswith("ext_fb_"):
                        num = int(entry.entry_id.split("_")[-1])
                        if num >= self._counter[0]:
                            self._counter[0] = num + 1
                except Exception:
                    continue
        except Exception:
            pass

    def _save_entry(self, entry: FeedbackEntry) -> None:
        """단일 항목을 디스크에 저장한다."""
        try:
            self._entry_path(entry.entry_id).write_text(
                json.dumps(entry.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _enforce_retention(self) -> None:
        """보존 기간과 최대 개수를 초과하는 항목을 제거한다."""
        cutoff = time.time() - (self.retention_days * 86400)
        to_remove: list[str] = []

        # 기간 기준 제거
        for eid, entry in self._entries.items():
            if entry.timestamp < cutoff:
                to_remove.append(eid)

        # 개수 기준 제거 (오래된 순)
        if len(self._entries) - len(to_remove) > self.max_entries:
            sorted_entries = sorted(
                self._entries.items(), key=lambda kv: kv[1].timestamp
            )
            excess = len(self._entries) - len(to_remove) - self.max_entries
            for eid, _ in sorted_entries[:excess]:
                if eid not in to_remove:
                    to_remove.append(eid)

        for eid in to_remove:
            entry = self._entries.pop(eid, None)
            if entry is not None:
                try:
                    self._entry_path(eid).unlink()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # 공개 API: 피드백 수집
    # ------------------------------------------------------------------

    def add_user_rating(
        self,
        rating: float,
        content: str = "",
        context: dict[str, Any] | None = None,
    ) -> str:
        """
        사용자 평가 추가 (1.0 ~ 5.0).

        GUI 채팅에서 사용자가 뇌의 응답에 대해 평가할 때 호출된다.
        """
        rating = max(1.0, min(5.0, rating))
        entry = FeedbackEntry(
            entry_id=self._next_id(),
            timestamp=time.time(),
            source="user",
            feedback_type="rating",
            content=content,
            rating=rating,
            confidence=0.9,  # 사용자 직접 평가는 높은 신뢰도
            metadata=context or {},
        )
        with self._lock:
            self._entries[entry.entry_id] = entry
            self._save_entry(entry)
            self._enforce_retention()
        return entry.entry_id

    def add_user_correction(
        self,
        original_content: str,
        corrected_content: str,
        context: dict[str, Any] | None = None,
    ) -> str:
        """
        사용자 수정 제안 추가.

        사용자가 뇌의 출력에 오류를 발견하고 올바른 내용을 제안할 때 호출된다.
        """
        content = f"Original: {original_content}\nCorrected: {corrected_content}"
        entry = FeedbackEntry(
            entry_id=self._next_id(),
            timestamp=time.time(),
            source="user",
            feedback_type="correction",
            content=content,
            confidence=0.85,
            metadata={
                "original": original_content,
                "corrected": corrected_content,
                **(context or {}),
            },
        )
        with self._lock:
            self._entries[entry.entry_id] = entry
            self._save_entry(entry)
            self._enforce_retention()
        return entry.entry_id

    def add_quality_signal(
        self,
        confidence: float,
        latency_ms: float,
        error_rate: float,
        throughput: float,
        source: str = "analysis",
        context: dict[str, Any] | None = None,
    ) -> str:
        """
        분석 품질 신호 추가.

        real_world_pipeline 등에서 분석 결과의 품질 메트릭을 전송할 때 호출된다.
        """
        content = (
            f"Quality: conf={confidence:.3f}, "
            f"latency={latency_ms:.1f}ms, "
            f"error={error_rate:.3f}, "
            f"throughput={throughput:.1f}/s"
        )
        # 품질 신호를 1~5점 척도로 매핑 (confidence 기반, 에러율 페널티)
        quality_score = confidence * (1.0 - error_rate)
        rating = max(1.0, min(5.0, quality_score * 5.0))

        entry = FeedbackEntry(
            entry_id=self._next_id(),
            timestamp=time.time(),
            source=source,
            feedback_type="quality",
            content=content,
            rating=rating,
            confidence=0.95,  # 시스템 자동 측정은 매우 높은 신뢰도
            metadata={
                "confidence": confidence,
                "latency_ms": latency_ms,
                "error_rate": error_rate,
                "throughput": throughput,
                **(context or {}),
            },
        )
        with self._lock:
            self._entries[entry.entry_id] = entry
            self._save_entry(entry)
            self._enforce_retention()
        return entry.entry_id

    def add_goal_adjustment(
        self,
        goal_id: str,
        new_target_value: float,
        reason: str,
        context: dict[str, Any] | None = None,
    ) -> str:
        """
        사용자가 진화 목표를 직접 조정할 때 호출된다.

        예: "분석 신뢰도 목표를 0.9로 상향"
        """
        content = f"Goal adjustment: {goal_id} -> {new_target_value} ({reason})"
        entry = FeedbackEntry(
            entry_id=self._next_id(),
            timestamp=time.time(),
            source="manual",
            feedback_type="goal_adjustment",
            content=content,
            confidence=1.0,  # 사용자 직접 조정은 최고 신뢰도
            metadata={
                "goal_id": goal_id,
                "new_target_value": new_target_value,
                "reason": reason,
                **(context or {}),
            },
        )
        with self._lock:
            self._entries[entry.entry_id] = entry
            self._save_entry(entry)
            self._enforce_retention()
        return entry.entry_id

    # ------------------------------------------------------------------
    # 공개 API: 집계 및 조회
    # ------------------------------------------------------------------

    def get_aggregated(self) -> AggregatedFeedback:
        """피드백을 집계하여 요약을 반환한다."""
        with self._lock:
            entries = list(self._entries.values())

        total = len(entries)
        unprocessed = sum(1 for e in entries if not e.processed)

        ratings = [e.rating for e in entries if e.rating is not None]
        avg_rating = sum(ratings) / len(ratings) if ratings else None

        correction_count = sum(1 for e in entries if e.feedback_type == "correction")
        quality_count = sum(1 for e in entries if e.feedback_type == "quality")
        goal_adj_count = sum(1 for e in entries if e.feedback_type == "goal_adjustment")

        # 긍정적 피드백 비율 (rating >= 3.0 또는 quality signal에서 confidence >= 0.7)
        positive = 0
        for e in entries:
            if e.rating is not None and e.rating >= 3.0:
                positive += 1
            elif e.feedback_type == "quality" and e.metadata.get("confidence", 0) >= 0.7:
                positive += 1
        positive_ratio = positive / total if total > 0 else 0.0

        last_updated = max((e.timestamp for e in entries), default=0.0)

        return AggregatedFeedback(
            total_entries=total,
            unprocessed_entries=unprocessed,
            avg_rating=avg_rating,
            rating_count=len(ratings),
            correction_count=correction_count,
            quality_signal_count=quality_count,
            goal_adjustment_count=goal_adj_count,
            positive_feedback_ratio=round(positive_ratio, 4),
            last_updated=last_updated,
        )

    def get_unprocessed(self) -> list[FeedbackEntry]:
        """처리되지 않은 피드백 항목을 반환한다."""
        with self._lock:
            return [e for e in self._entries.values() if not e.processed]

    def get_recent(self, count: int = 50) -> list[FeedbackEntry]:
        """최근 피드백 항목을 반환한다."""
        with self._lock:
            sorted_entries = sorted(
                self._entries.values(), key=lambda e: e.timestamp, reverse=True
            )
            return sorted_entries[:count]

    def mark_processed(self, entry_id: str) -> bool:
        """항목을 처리됨으로 표시한다."""
        with self._lock:
            entry = self._entries.get(entry_id)
            if entry is None:
                return False
            entry.processed = True
            self._save_entry(entry)
            return True

    def mark_all_processed(self) -> int:
        """모든 미처리 항목을 처리됨으로 표시한다."""
        count = 0
        with self._lock:
            for entry in self._entries.values():
                if not entry.processed:
                    entry.processed = True
                    self._save_entry(entry)
                    count += 1
        return count

    def get_stats(self) -> dict[str, Any]:
        """수집기 통계를 반환한다."""
        agg = self.get_aggregated()
        return {
            "total_entries": agg.total_entries,
            "unprocessed_entries": agg.unprocessed_entries,
            "avg_rating": agg.avg_rating,
            "rating_count": agg.rating_count,
            "correction_count": agg.correction_count,
            "quality_signal_count": agg.quality_signal_count,
            "goal_adjustment_count": agg.goal_adjustment_count,
            "positive_feedback_ratio": agg.positive_feedback_ratio,
            "max_entries": self.max_entries,
            "retention_days": self.retention_days,
        }


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_external_feedback_collector(
    state_dir: Path | str,
) -> ExternalFeedbackCollector:
    """외부 피드백 수집기를 생성한다."""
    return ExternalFeedbackCollector(state_dir=state_dir)


__all__ = [
    "ExternalFeedbackCollector",
    "FeedbackEntry",
    "AggregatedFeedback",
    "create_external_feedback_collector",
    "DEFAULT_MAX_FEEDBACK_ENTRIES",
    "DEFAULT_FEEDBACK_RETENTION_DAYS",
]

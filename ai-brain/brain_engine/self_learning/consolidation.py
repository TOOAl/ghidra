#!/usr/bin/env python3
"""
위-수면 기억 통합기 (Wake-Sleep Consolidator)

BrainCL(중국과학원, 2025)의 wake-sleep 통합 사이클을 바탕으로,
빠른 학습(위상)과 구조적 지식 통합(수면 위상)을 번갈아 수행한다.

주요 특징:
  - Wake Phase: 새로운 경험을 단기 기억에 빠르게 저장 (working memory)
  - Sleep Phase: 단기 기억을 장기 기억으로 선택적 통합, 구조적 지식 재구성
  - 선택적 기억 이전: 유사도 기반 대표 샘플만 장기 기억으로 전송
  - 순수 Python, CPU-only, 외부 API 불필요
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brain_engine.self_learning.memory_system import (
    MultiTimescaleMemory,
    create_memory_system,
)
from brain_engine.semantic_memory import SemanticMemory

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

DEFAULT_WAKE_THRESHOLD = 10  # 위상 → 수상 전환 임계값 (신규 경험 수)
DEFAULT_SLEEP_TOP_K = 10  # 수면 위상 통합 최대 항목 수
DEFAULT_SIMILARITY_THRESHOLD = 0.4  # 통합 후보 최소 유사도
DEFAULT_DYNAMIC_THRESHOLD_ENABLE = True  # 동적 임계값 조정 활성화 (BrainCL)
DEFAULT_MEMORY_PRESSURE_RATIO = 0.85  # 메모리 압박 비율 (위상 조기 종료 기준)


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class ConsolidationCycle:
    """통합 사이클 기록.

    Attributes:
        cycle_id: 사이클 고유 ID
        phase: "wake" 또는 "sleep"
        start_time: 시작 시각
        end_time: 종료 시각 (완료 시)
        items_processed: 처리된 항목 수
        items_consolidated: 통합된 항목 수
        metrics: 사이클별 메트릭
    """

    cycle_id: str
    phase: str
    start_time: float
    end_time: float | None = None
    items_processed: int = 0
    items_consolidated: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """직렬화 가능한 딕셔너리로 변환한다."""
        return {
            "cycle_id": self.cycle_id,
            "phase": self.phase,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "items_processed": self.items_processed,
            "items_consolidated": self.items_consolidated,
            "metrics": self.metrics,
        }

    def finish(self) -> None:
        """사이클 종료 시각을 기록한다."""
        self.end_time = time.time()


# ---------------------------------------------------------------------------
# 위-수면 통합기
# ---------------------------------------------------------------------------


class WakeSleepConsolidator:
    """위-수면 기억 통합 사이클 관리자.

    Args:
        memory: 다중 시간축 기억 시스템
        semantic_memory: SemanticMemory 인스턴스
        wake_threshold: 위상 → 수상 전환 임계값
        sleep_top_k: 수면 위상 통합 최대 항목 수
    """

    def __init__(
        self,
        memory: MultiTimescaleMemory | None = None,
        semantic_memory: SemanticMemory | None = None,
        wake_threshold: int = DEFAULT_WAKE_THRESHOLD,
        sleep_top_k: int = DEFAULT_SLEEP_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        state_dir: Path | str | None = None,
    ) -> None:
        self._lock = threading.RLock()

        if memory is None:
            if state_dir is None:
                state_dir = Path("ai-brain/state")
            memory = create_memory_system(
                state_dir=state_dir, semantic_memory=semantic_memory
            )
        self.memory = memory
        self.wake_threshold = max(1, wake_threshold)
        self.sleep_top_k = max(1, sleep_top_k)
        self.similarity_threshold = max(0.0, min(1.0, similarity_threshold))

        # 사이클 상태
        self._wake_count = 0  # 위상 경험 수
        self._cycle_history: list[ConsolidationCycle] = []
        self._current_cycle: ConsolidationCycle | None = None
        self._total_wake_items = 0
        self._total_sleep_items = 0

        # 동적 임계값 조정 상태 (BrainCL: 기억 압력에 따른 wake-sleep 주기 조정)
        self._dynamic_threshold_enabled = DEFAULT_DYNAMIC_THRESHOLD_ENABLE
        self._memory_pressure_ratio = max(0.0, min(1.0, DEFAULT_MEMORY_PRESSURE_RATIO))
        self._wake_threshold_base = self.wake_threshold

        # 배치 쓰기: 디스크 I/O 병목 완화
        self._dirty: bool = False
        self._flush_interval: int = 5  # 5회 연산마다 디스크 동기화
        self._ops_since_flush: int = 0

    # ------------------------------------------------------------------
    # 내부: 동적 임계값 조정 (BrainCL 기억 압력 기반)
    # ------------------------------------------------------------------

    def _check_memory_pressure(self) -> float:
        """STM 기억 압력 비율을 반환한다 (0.0 ~ 1.0, 높을수록 압박)."""
        if self.memory.stm_capacity <= 0:
            return 0.0
        return len(self.memory._stm) / self.memory.stm_capacity  # noqa: SLF001

    def _adjust_wake_threshold(self) -> None:
        """기억 압력에 따라 wake_threshold를 동적으로 조정한다.

        BrainCL의 해마-신경피질 상호작용 원리에 따라, 단기 기억이
        압박을 받을 때 위상 기간을 단축하여 더 빨리 수면 위상으로
        전환함으로써 망각을 방지한다.
        """
        if not self._dynamic_threshold_enabled:
            return

        pressure = self._check_memory_pressure()

        if pressure >= self._memory_pressure_ratio:
            # 기억 압박: wake_threshold를 낮춰 더 빨리 통합 수행
            self.wake_threshold = max(1, self._wake_threshold_base // 2)
        elif pressure < 0.5:
            # 여유 있음: 기본 임계값으로 복구
            self.wake_threshold = self._wake_threshold_base
        else:
            # 중간: 선형 보간
            self.wake_threshold = max(
                1,
                int(self._wake_threshold_base * (1.5 - pressure)),
            )
            self._mark_dirty()

    def _mark_dirty(self) -> None:
        """데이터 변경 표시 및 배치 임계치 도달 시 디스크 동기화."""
        self._dirty = True
        self._ops_since_flush += 1
        if self._ops_since_flush >= self._flush_interval:
            self.memory.flush()
            self._dirty = False
            self._ops_since_flush = 0

    def flush(self) -> None:
        """명시적으로 디스크에 현재 상태를 동기화한다."""
        self.memory.flush()

    @staticmethod
    def _text_similarity(a: str, b: str) -> float:
        """두 텍스트 간의 간단한 유사도를 계산한다 (0.0 ~ 1.0)."""
        if not a or not b:
            return 0.0
        a_tokens = set(a.lower().split())
        b_tokens = set(b.lower().split())
        if not a_tokens or not b_tokens:
            return 0.0
        intersection = len(a_tokens & b_tokens)
        union = len(a_tokens | b_tokens)
        return intersection / union if union > 0 else 0.0

    # ------------------------------------------------------------------
    # 위상 (Wake Phase): 빠른 학습
    # ------------------------------------------------------------------

    def wake_experience(
        self,
        content: str,
        source: str = "unknown",
        importance: float = 0.5,
        tags: list[str] | None = None,
    ) -> str:
        """위상: 새로운 경험을 단기 기억에 저장한다.

        Args:
            content: 경험 내용
            source: 경험 출처
            importance: 중요도
            tags: 태그 목록

        Returns:
            str: 저장된 항목 ID
        """
        with self._lock:
            # 새 위상 사이클 시작 (필요 시)
            self._ensure_wake_cycle()

            item_id = self.memory.store(
                content=content,
                source=source,
                importance=importance,
                tags=tags,
            )

            self._wake_count += 1
            self._total_wake_items += 1

            # 현재 사이클 업데이트
            if self._current_cycle and self._current_cycle.phase == "wake":
                self._current_cycle.items_processed += 1

            # 기억 압력에 따른 동적 임계값 조정
            self._adjust_wake_threshold()

            # 임계치 도달 시 수상 자동 전환
            if self._wake_count >= self.wake_threshold:
                self.sleep_consolidate()

            return item_id

    def _ensure_wake_cycle(self) -> None:
        """위상 사이클이 없으면 시작한다."""
        if self._current_cycle is None or self._current_cycle.phase != "wake":
            if self._current_cycle is not None:
                self._current_cycle.finish()
            self._current_cycle = ConsolidationCycle(
                cycle_id=f"cycle_{int(time.time() * 1000)}",
                phase="wake",
                start_time=time.time(),
            )
            self._cycle_history.append(self._current_cycle)
            self._wake_count = 0

    # ------------------------------------------------------------------
    # 수상 (Sleep Phase): 구조적 지식 통합
    # ------------------------------------------------------------------

    def sleep_consolidate(self) -> dict[str, Any]:
        """수상: 단기 기억을 장기 기억으로 선택적 통합한다.

        Returns:
            dict: 통합 결과
        """
        with self._lock:
            # 위상 사이클 종료
            if self._current_cycle and self._current_cycle.phase == "wake":
                self._current_cycle.finish()

            # 수상 사이클 시작
            sleep_cycle = ConsolidationCycle(
                cycle_id=f"cycle_{int(time.time() * 1000)}",
                phase="sleep",
                start_time=time.time(),
            )
            self._current_cycle = sleep_cycle
            self._cycle_history.append(sleep_cycle)

            # SemanticMemory 기반 통합
            semantic = self.memory.get_semantic_memory()

            # STM에서 통합 후보 추출 (중요도 순)
            stm_items = list(self.memory._stm)  # noqa: SLF001
            stm_items.sort(key=lambda x: x.importance, reverse=True)

            # BrainCL semi-parametric consolidation: 유사도 기반 중복 제거
            # 이미 통합된 내용과 유사한 항목은 스킵하여 중복 저장 방지
            candidates: list = []
            seen_contents: list[str] = []
            for item in stm_items:
                is_duplicate = False
                for seen in seen_contents:
                    if self._text_similarity(item.content, seen) > self.similarity_threshold:
                        is_duplicate = True
                        break
                if not is_duplicate:
                    candidates.append(item)
                    seen_contents.append(item.content)
                if len(candidates) >= self.sleep_top_k:
                    break

            consolidated = 0
            for item in candidates:
                try:
                    # SemanticMemory로 노트 형식 변환 후 통합
                    note = {
                        "slug": item.item_id,
                        "title": item.item_id,
                        "body": item.content,
                        "category": item.source,
                        "tags": item.tags,
                    }
                    semantic.ensure_trained([note])
                    consolidated += 1
                    self._total_sleep_items += 1
                    sleep_cycle.items_processed += 1
                    sleep_cycle.items_consolidated += 1
                except Exception:
                    continue

            # SemanticMemory 저장 (배치 쓰기: memory_system이 주기적으로 처리)
            self._mark_dirty()

            # 수상 사이클 종료
            sleep_cycle.finish()

            # 통합 후 STM 정리 (중요도 낮은 항목 제거)
            self.memory.consolidate()

            # 새 위상 사이클 준비
            self._wake_count = 0

            result = {
                "cycle_id": sleep_cycle.cycle_id,
                "consolidated": consolidated,
                "candidates": len(candidates),
                "stm_remaining": len(self.memory._stm),  # noqa: SLF001
                "message": f"{consolidated}개 항목 장기 기억 통합 완료",
            }
            sleep_cycle.metrics = result
            return result

    # ------------------------------------------------------------------
    # 공개 API: 상태 및 통계
    # ------------------------------------------------------------------

    def get_cycle_status(self) -> dict[str, Any]:
        """현재 사이클 상태를 반환한다."""
        with self._lock:
            return {
                "current_phase": self._current_cycle.phase
                if self._current_cycle
                else "idle",
                "wake_count": self._wake_count,
                "wake_threshold": self.wake_threshold,
                "total_wake_items": self._total_wake_items,
                "total_sleep_items": self._total_sleep_items,
                "cycle_count": len(self._cycle_history),
                "memory_stats": self.memory.get_stats(),
            }

    def get_cycle_history(self, limit: int = 20) -> list[dict[str, Any]]:
        """최근 사이클 이력을 반환한다."""
        with self._lock:
            return [c.to_dict() for c in self._cycle_history[-limit:]]

    def force_consolidate(self) -> dict[str, Any]:
        """강제 통합을 수행한다."""
        with self._lock:
            return self.sleep_consolidate()

    def get_stats(self) -> dict[str, Any]:
        """통합기 전체 통계를 반환한다."""
        with self._lock:
            return {
                "wake_threshold": self.wake_threshold,
                "sleep_top_k": self.sleep_top_k,
                "similarity_threshold": self.similarity_threshold,
                "total_wake_items": self._total_wake_items,
                "total_sleep_items": self._total_sleep_items,
                "cycle_count": len(self._cycle_history),
                "memory": self.memory.get_stats(),
            }


# ---------------------------------------------------------------------------
# 편의 함수: 통합기 생성
# ---------------------------------------------------------------------------


def create_consolidator(
    state_dir: Path | str,
    semantic_memory: SemanticMemory | None = None,
    wake_threshold: int = DEFAULT_WAKE_THRESHOLD,
) -> WakeSleepConsolidator:
    """위-수면 통합기를 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        semantic_memory: SemanticMemory 인스턴스
        wake_threshold: 위상 임계값

    Returns:
        WakeSleepConsolidator: 생성된 통합기
    """
    memory = create_memory_system(
        state_dir=state_dir, semantic_memory=semantic_memory
    )
    return WakeSleepConsolidator(
        memory=memory,
        semantic_memory=semantic_memory,
        wake_threshold=wake_threshold,
    )

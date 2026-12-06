#!/usr/bin/env python3
"""메모리 모니터링 모듈 (P3-1).

문서 처리 중 메모리 사용량을 추적하고, EKG(지식 그래프) 성장률을 모니터링하며,
메모리 누수 가능성을 경고한다. 순수 Python (tracemalloc) 기반으로 구현되어
외부 의존성이 없다. CPU 전용, KLUE 미사용.
"""

from __future__ import annotations

import tracemalloc
import threading
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MemorySnapshot:
    """단일 시점의 메모리 사용량 스냅샷."""

    timestamp: float
    current_mb: float
    peak_mb: float
    document_count: int
    ekg_node_count: int
    ekg_edge_count: int


@dataclass
class MemoryReport:
    """메모리 모니터링 종합 보고서."""

    snapshots: list[MemorySnapshot] = field(default_factory=list)
    peak_memory_mb: float = 0.0
    avg_memory_mb: float = 0.0
    memory_growth_per_doc_mb: float = 0.0
    leak_detected: bool = False
    leak_warning: str = ""
    short_term_memory_size: int = 0
    document_memory_size: int = 0


class MemoryMonitor:
    """메모리 사용량을 실시간으로 모니터링한다.

    Attributes:
        max_memory_mb: 메모리 임계값 (MB). 초과 시 경고.
        growth_threshold_mb_per_doc: 문서당 메모리 증가 임계값 (MB).
            이 값보다 크게 증가하면 누수 의심.
        sampling_interval_docs: 스냅샷 간격 (문서 수).
    """

    def __init__(
        self,
        max_memory_mb: float = 512.0,
        growth_threshold_mb_per_doc: float = 0.5,
        sampling_interval_docs: int = 10,
    ) -> None:
        self.max_memory_mb = max_memory_mb
        self.growth_threshold_mb_per_doc = growth_threshold_mb_per_doc
        self.sampling_interval_docs = sampling_interval_docs

        self._snapshots: list[MemorySnapshot] = []
        self._started = False
        self._lock = threading.Lock()
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        """메모리 추적을 시작한다."""
        if not tracemalloc.is_tracing():
            tracemalloc.start()
        self._started = True
        self._snapshots = []
        self._stop_event.clear()

    def stop(self) -> None:
        """메모리 추적을 중지한다."""
        self._stop_event.set()
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=5.0)
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        self._started = False

    def record_snapshot(
        self,
        document_count: int,
        ekg_node_count: int = 0,
        ekg_edge_count: int = 0,
    ) -> MemorySnapshot:
        """현재 메모리 상태를 스냅샷으로 기록한다.

        Args:
            document_count: 처리된 문서 수.
            ekg_node_count: EKG 노드 수.
            ekg_edge_count: EKG 에지 수.

        Returns:
            MemorySnapshot: 기록된 스냅샷.
        """
        if not tracemalloc.is_tracing():
            tracemalloc.start()

        current, peak = tracemalloc.get_traced_memory()
        import time

        snapshot = MemorySnapshot(
            timestamp=time.time(),
            current_mb=current / (1024 * 1024),
            peak_mb=peak / (1024 * 1024),
            document_count=document_count,
            ekg_node_count=ekg_node_count,
            ekg_edge_count=ekg_edge_count,
        )

        with self._lock:
            self._snapshots.append(snapshot)

        return snapshot

    def get_report(self) -> MemoryReport:
        """현재까지의 메모리 모니터링 보고서를 반환한다."""
        with self._lock:
            snapshots = list(self._snapshots)

        if not snapshots:
            return MemoryReport()

        peak = max(s.peak_mb for s in snapshots)
        avg = sum(s.current_mb for s in snapshots) / len(snapshots)

        # 문서당 메모리 증가율 계산 (첫 번째와 마지막 스냅샷 비교)
        first = snapshots[0]
        last = snapshots[-1]
        doc_diff = last.document_count - first.document_count
        mem_diff = last.current_mb - first.current_mb
        growth_per_doc = mem_diff / doc_diff if doc_diff > 0 else 0.0

        # 누수 탐지: 문서당 메모리 증가율이 임계값을 초과하고,
        # 마지막 스냅샷 메모리가 최대 임계값의 80%를 넘는 경우
        leak_detected = False
        leak_warning = ""
        if growth_per_doc > self.growth_threshold_mb_per_doc:
            leak_detected = True
            leak_warning = (
                f"문서당 메모리 증가율이 임계값을 초과함: "
                f"{growth_per_doc:.4f} MB/문서 (임계값: {self.growth_threshold_mb_per_doc} MB/문서)"
            )
        if peak > self.max_memory_mb * 0.8:
            if leak_warning:
                leak_warning += " "
            leak_warning += (
                f"최대 메모리 사용량이 임계값의 80%를 초과함: "
                f"{peak:.2f} MB / {self.max_memory_mb} MB"
            )
            leak_detected = True

        return MemoryReport(
            snapshots=snapshots,
            peak_memory_mb=peak,
            avg_memory_mb=avg,
            memory_growth_per_doc_mb=growth_per_doc,
            leak_detected=leak_detected,
            leak_warning=leak_warning,
            short_term_memory_size=0,  # 호출 측에서 설정
            document_memory_size=0,  # 호출 측에서 설정
        )

    def check_memory_pressure(self, current_mb: float) -> bool:
        """현재 메모리 사용량이 임계값을 초과하는지 확인한다."""
        return current_mb > self.max_memory_mb


# 전역 메모리 모니터 인스턴스 (싱글톤)
_memory_monitor: Optional[MemoryMonitor] = None
_monitor_lock = threading.Lock()


def get_memory_monitor() -> MemoryMonitor:
    """전역 MemoryMonitor 인스턴스를 반환한다 (싱글톤)."""
    global _memory_monitor
    with _monitor_lock:
        if _memory_monitor is None:
            _memory_monitor = MemoryMonitor()
        return _memory_monitor


def reset_memory_monitor() -> None:
    """전역 메모리 모니터를 재설정한다 (테스트용)."""
    global _memory_monitor
    with _monitor_lock:
        if _memory_monitor is not None:
            _memory_monitor.stop()
        _memory_monitor = None

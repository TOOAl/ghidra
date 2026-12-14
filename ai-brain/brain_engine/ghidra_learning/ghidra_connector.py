#!/usr/bin/env python3
"""
Phase 12-4: Ghidra 커넥터 (Ghidra Connector).

실제 Ghidra와 순수 Python 구현을 통합하는 메인 인터페이스.
실제 Ghidra가 설치되어 있으면 우선 사용하고,
그렇지 않으면 순수 Python 구현으로 폴백한다.

순수 Python 표준 라이브러리만 사용.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brain_engine.ghidra_learning.ghidra_headless import (
    GhidraHeadlessWrapper,
)

# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class GhidraAnalysisResult:
    """Ghidra 헤드리스 분석 결과."""

    file_path: str
    file_hash: str
    success: bool
    analysis_type: str  # "full" or a comma-separated subset
    confidence: float = 0.0
    completeness: float = 0.0
    accuracy: float = 0.0
    latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    ghidra_used: bool = False  # 실제 Ghidra 사용 여부 (False면 순수 Python fallback)


@dataclass
class GhidraConnectorStats:
    """Ghidra 커넥터 통계."""

    total_requests: int = 0
    ghidra_successes: int = 0
    ghidra_failures: int = 0
    fallback_uses: int = 0
    avg_ghidra_latency_ms: float = 0.0
    avg_fallback_latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Ghidra 커넥터 (메인 인터페이스)
# ---------------------------------------------------------------------------


class GhidraConnector:
    """
    실제 Ghidra와 순수 Python 구현을 통합하는 커넥터.

    실제 Ghidra가 설치되어 있으면 우선 사용하고,
    그렇지 않으면 순수 Python 구현으로 폴백한다.
    """

    def __init__(
        self,
        state_dir: Path | str | None = None,
        prefer_ghidra: bool = True,
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir else Path.cwd() / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.prefer_ghidra = prefer_ghidra
        self.wrapper = GhidraHeadlessWrapper()
        self.stats = GhidraConnectorStats()
        self._lock = threading.RLock()

        # 분석 이력
        self._history: list[GhidraAnalysisResult] = []

    # ------------------------------------------------------------------
    # 공개 API
    # ------------------------------------------------------------------

    def is_ghidra_available(self) -> bool:
        """실제 Ghidra를 사용할 수 있는지 반환한다."""
        return self.wrapper.is_available()

    def get_ghidra_info(self) -> dict[str, Any] | None:
        """Ghidra 설치 정보를 반환한다."""
        return self.wrapper.get_installation_info()

    def analyze_binary(
        self,
        file_path: Path | str,
        analysis_types: list[str] | None = None,
        project_dir: Path | str | None = None,
        project_name: str = "aibrain_project",
    ) -> GhidraAnalysisResult:
        """
        이진 파일을 분석한다.

        실제 Ghidra가 사용 가능하고 prefer_ghidra=True이면 Ghidra를 우선 사용,
        그렇지 않으면 순수 Python fallback을 사용한다.

        Args:
            file_path: 분석할 이진 파일 경로
            analysis_types: 분석 유형 목록
            project_dir: Ghidra 프로젝트 디렉토리
            project_name: Ghidra 프로젝트 이름

        Returns:
            GhidraAnalysisResult: 분석 결과
        """
        file_path = Path(file_path).resolve()

        result = self.wrapper.analyze_binary(
            file_path=file_path,
            analysis_types=analysis_types,
            project_dir=project_dir,
            project_name=project_name,
            prefer_ghidra=self.prefer_ghidra,
        )

        with self._lock:
            self.stats.total_requests += 1
            if result.ghidra_used:
                if result.success:
                    self.stats.ghidra_successes += 1
                else:
                    self.stats.ghidra_failures += 1
                total_ghidra = self.stats.ghidra_successes + self.stats.ghidra_failures
                self.stats.avg_ghidra_latency_ms = (
                    (
                        self.stats.avg_ghidra_latency_ms * (total_ghidra - 1)
                        + result.latency_ms
                    )
                    / max(total_ghidra, 1)
                )
            else:
                self.stats.fallback_uses += 1
                fallback_uses = self.stats.fallback_uses
                self.stats.avg_fallback_latency_ms = (
                    (
                        self.stats.avg_fallback_latency_ms * (fallback_uses - 1)
                        + result.latency_ms
                    )
                    / max(fallback_uses, 1)
                )

            self._history.append(result)

        return result

    def set_prefer_ghidra(self, value: bool) -> None:
        """Ghidra 우선 사용 여부를 설정한다."""
        self.prefer_ghidra = value

    def get_stats(self) -> GhidraConnectorStats:
        """커넥터 통계를 반환한다."""
        with self._lock:
            return GhidraConnectorStats(
                total_requests=self.stats.total_requests,
                ghidra_successes=self.stats.ghidra_successes,
                ghidra_failures=self.stats.ghidra_failures,
                fallback_uses=self.stats.fallback_uses,
                avg_ghidra_latency_ms=self.stats.avg_ghidra_latency_ms,
                avg_fallback_latency_ms=self.stats.avg_fallback_latency_ms,
            )

    def get_history(self, limit: int = 20) -> list[GhidraAnalysisResult]:
        """최근 분석 이력을 반환한다."""
        with self._lock:
            return self._history[-limit:]

    def clear_history(self) -> None:
        """분석 이력을 지운다."""
        with self._lock:
            self._history = []


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_ghidra_connector(
    state_dir: Path | str | None = None,
    prefer_ghidra: bool = True,
) -> GhidraConnector:
    """Ghidra 커넥터를 생성한다."""
    return GhidraConnector(state_dir=state_dir, prefer_ghidra=prefer_ghidra)


def analyze_with_ghidra_if_available(
    file_path: Path | str,
    state_dir: Path | str | None = None,
) -> GhidraAnalysisResult:
    """
    실제 Ghidra가 사용 가능하면 Ghidra로, 그렇지 않으면 순수 Python으로 분석한다.
    """
    connector = create_ghidra_connector(state_dir=state_dir)
    return connector.analyze_binary(file_path)


__all__ = [
    "GhidraConnector",
    "GhidraHeadlessWrapper",
    "GhidraAnalysisResult",
    "GhidraConnectorStats",
    "create_ghidra_connector",
    "analyze_with_ghidra_if_available",
]

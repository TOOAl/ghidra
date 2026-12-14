#!/usr/bin/env python3
"""
Phase 14-1: Coding Workshop Adapter (Loose Coupling).

코딩 작업실(code_generator, code_modifier, code_analyzer 등)과
두뇌 자율 진화 루프 간의 느슨한 결합 어댑터입니다.

설계 원칙:
  - 어댑터 패턴: 코딩 작업실 모듈들을 감싸서 표준 인터페이스 제공
  - 비침습적: 기존 코드 모듈들을 수정하지 않음
  - 데이터 교환만 수행: 코드 생성/수정 결과를 SelfCoder 패치 형식으로 변환
  - 선택적 연동: 사용자가 원할 때만 두뇌 진화 루프에 피드백
  - 순수 Python 표준 라이브러리
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .self_coder import CodeLocation, Patch

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CODE_CHANGE_TYPES: tuple[str, ...] = (
    "refactor",
    "optimize",
    "fix",
    "feature",
    "generate",
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class CodeWorkshopResult:
    """코딩 작업실 결과 (표준 인터페이스)."""

    change_type: str  # "refactor", "optimize", "fix", "feature", "generate"
    file_path: str
    description: str
    old_code: str
    new_code: str
    performance_improvement: float  # 0.0 ~ 1.0 (예상 개선도)
    confidence: float  # 0.0 ~ 1.0
    verification_passed: bool = False
    timestamp: float = field(default_factory=time.time)
    details: dict[str, Any] = field(default_factory=dict)
    source_module: str = "coding_workshop"

    def to_dict(self) -> dict[str, Any]:
        return {
            "change_type": self.change_type,
            "file_path": self.file_path,
            "description": self.description,
            "old_code": self.old_code,
            "new_code": self.new_code,
            "performance_improvement": self.performance_improvement,
            "confidence": self.confidence,
            "verification_passed": self.verification_passed,
            "timestamp": self.timestamp,
            "details": dict(self.details),
            "source_module": self.source_module,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> CodeWorkshopResult:
        return CodeWorkshopResult(
            change_type=d.get("change_type", "refactor"),
            file_path=d.get("file_path", ""),
            description=d.get("description", ""),
            old_code=d.get("old_code", ""),
            new_code=d.get("new_code", ""),
            performance_improvement=d.get("performance_improvement", 0.0),
            confidence=d.get("confidence", 0.0),
            verification_passed=d.get("verification_passed", False),
            timestamp=d.get("timestamp", time.time()),
            details=d.get("details", {}),
            source_module=d.get("source_module", "coding_workshop"),
        )

    def to_patch(self, patch_id: str | None = None) -> Patch:
        """코드 작업실 결과를 SelfCoder Patch 객체로 변환."""

        if patch_id is None:
            patch_id = hashlib.sha256(
                f"{self.file_path}:{self.description}:{time.time()}".encode()
            ).hexdigest()[:16]

        return Patch(
            patch_id=patch_id,
            description=self.description,
            target_file=self.file_path,
            original_code=self.old_code,
            new_code=self.new_code,
            location=CodeLocation(
                file_path=self.file_path,
                line_start=1,
                line_end=max(1, len(self.old_code.splitlines())),
            ),
            tested=False,
            test_passed=self.verification_passed,
        )


@dataclass
class WorkshopIntegrationStats:
    """코딩 작업실 어댑터 통합 통계."""

    total_changes: int = 0
    total_patches_generated: int = 0
    total_applied: int = 0
    avg_performance_improvement: float = 0.0
    last_change_time: float | None = None
    is_connected_to_self_coder: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_changes": self.total_changes,
            "total_patches_generated": self.total_patches_generated,
            "total_applied": self.total_applied,
            "avg_performance_improvement": round(
                self.avg_performance_improvement, 4
            ),
            "last_change_time": self.last_change_time,
            "is_connected_to_self_coder": self.is_connected_to_self_coder,
        }


# ---------------------------------------------------------------------------
# Coding Workshop Adapter
# ---------------------------------------------------------------------------


class CodingWorkshopAdapter:
    """
    코딩 작업실 어댑터.

    기존 code_generator.py, code_modifier.py, code_analyzer.py,
    code_semantic_review.py 등을 감싸서 두뇌 자율 진화 루프와
    데이터 교환이 가능한 표준 인터페이스를 제공합니다.
    """

    def __init__(
        self,
        state_dir: Path | str,
        project_root: Path | str | None = None,
        self_coder: Any | None = None,
        auto_feed: bool = False,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.project_root = Path(project_root or Path.cwd())

        # 기존 코드 모듈들은 import 없이 독립적으로 동작하도록 함
        self._code_generator = None
        self._code_modifier = None
        self._code_analyzer = None
        self._try_load_code_modules()

        # SelfCoder (선택적 연동)
        self.self_coder = self_coder
        self.auto_feed = auto_feed

        self._lock = threading.RLock()
        self._results: list[CodeWorkshopResult] = []
        self._stats = WorkshopIntegrationStats()
        self._counter = [0]

        self._results_path = self.state_dir / "coding_workshop_results.json"
        self._load_results()

    def _try_load_code_modules(self) -> None:
        """기존 코드 모듈들을 선택적으로 로드 (실패해도 무시)."""
        try:
            import importlib

            self._code_generator = importlib.import_module(
                "brain_engine.code_generator"
            )
        except Exception:
            pass
        try:
            import importlib

            self._code_modifier = importlib.import_module(
                "brain_engine.code_modifier"
            )
        except Exception:
            pass
        try:
            import importlib

            self._code_analyzer = importlib.import_module(
                "brain_engine.code_analyzer"
            )
        except Exception:
            pass

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"code_{self._counter[0]:06d}"

    def _load_results(self) -> None:
        """기존 결과를 디스크에서 로드."""
        try:
            if self._results_path.exists():
                data = json.loads(self._results_path.read_text(encoding="utf-8"))
                self._results = [
                    CodeWorkshopResult.from_dict(r) for r in data.get("results", [])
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
        avg_imp = sum(r.performance_improvement for r in self._results) / total
        last_time = max(r.timestamp for r in self._results)

        self._stats = WorkshopIntegrationStats(
            total_changes=total,
            total_patches_generated=sum(1 for r in self._results if r.new_code),
            total_applied=sum(1 for r in self._results if r.verification_passed),
            avg_performance_improvement=avg_imp,
            last_change_time=last_time,
            is_connected_to_self_coder=self.self_coder is not None,
        )

    # ------------------------------------------------------------------
    # Public API: Record code change
    # ------------------------------------------------------------------

    def record_change(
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
        """코드 변경 결과를 기록.

        Args:
            change_type: 변경 유형 (refactor, optimize, fix, feature, generate)
            file_path: 대상 파일 경로
            description: 변경 설명
            old_code: 변경 전 코드
            new_code: 변경 후 코드
            performance_improvement: 예상 성능 개선도 (0.0 ~ 1.0)
            confidence: 신뢰도 (0.0 ~ 1.0)
            verification_passed: 검증 통과 여부
            details: 추가 세부 정보

        Returns:
            생성된 CodeWorkshopResult
        """
        result = CodeWorkshopResult(
            change_type=change_type,
            file_path=file_path,
            description=description,
            old_code=old_code,
            new_code=new_code,
            performance_improvement=max(0.0, min(1.0, performance_improvement)),
            confidence=max(0.0, min(1.0, confidence)),
            verification_passed=verification_passed,
            details=details or {},
        )

        with self._lock:
            self._results.append(result)
            self._update_stats()
            self._save_results()

        # 자동 피드백: SelfCoder에 패치로 전달
        if self.auto_feed and self.self_coder is not None:
            self.feed_to_self_coder(result)

        return result

    # ------------------------------------------------------------------
    # Public API: Feed to brain evolution loop
    # ------------------------------------------------------------------

    def feed_to_self_coder(
        self, result: CodeWorkshopResult | None = None
    ) -> Patch | None:
        """코드 작업실 결과를 SelfCoder 패치로 피드백.

        두뇌가 스스로 코드를 수정할 때 이 패치를 적용 대상 후보로 사용함.

        Args:
            result: 피드백할 결과 (None이면 가장 최근 결과 사용)

        Returns:
            생성된 Patch 또는 None
        """
        if self.self_coder is None:
            return None

        with self._lock:
            target = result or (self._results[-1] if self._results else None)
            if target is None:
                return None

            try:
                patch = target.to_patch()
                self.self_coder._patches[patch.patch_id] = patch
                return patch
            except Exception:
                return None

    def generate_patch_from_code_analysis(
        self,
        target_file: str,
        improvement_hint: str = "optimize",
    ) -> Patch | None:
        """코드 정적 분석을 바탕으로 SelfCoder 패치 생성.

        code_analyzer의 결과를 바탕으로 개선 패치를 생성함.
        """
        if self.self_coder is None:
            return None

        try:
            # SelfCoder의 find_improvement_targets 및 generate_patch 사용
            targets = self.self_coder.find_improvement_targets(improvement_hint)
            if not targets:
                return None

            patch = self.self_coder.generate_patch(target_file, improvement_hint)
            return patch
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_recent_results(self, count: int = 10) -> list[CodeWorkshopResult]:
        """최근 코딩 작업실 결과 조회."""
        with self._lock:
            return self._results[-count:]

    def get_stats(self) -> WorkshopIntegrationStats:
        """어댑터 통계 조회."""
        with self._lock:
            return WorkshopIntegrationStats(
                total_changes=self._stats.total_changes,
                total_patches_generated=self._stats.total_patches_generated,
                total_applied=self._stats.total_applied,
                avg_performance_improvement=self._stats.avg_performance_improvement,
                last_change_time=self._stats.last_change_time,
                is_connected_to_self_coder=(
                    self.self_coder is not None
                ),
            )

    def get_change_type_stats(self) -> dict[str, int]:
        """변경 유형별 개수."""
        with self._lock:
            type_counts: dict[str, int] = {}
            for r in self._results:
                type_counts[r.change_type] = type_counts.get(r.change_type, 0) + 1
            return type_counts

    def connect_to_brain(
        self,
        self_coder: Any,
        auto_feed: bool = False,
    ) -> None:
        """두뇌 자율 진화 루프의 SelfCoder에 연결.

        느슨한 결합: 연결 해제도 언제든 가능함.
        """
        with self._lock:
            self.self_coder = self_coder
            self.auto_feed = auto_feed
            self._stats = WorkshopIntegrationStats(
                total_changes=self._stats.total_changes,
                total_patches_generated=self._stats.total_patches_generated,
                total_applied=self._stats.total_applied,
                avg_performance_improvement=self._stats.avg_performance_improvement,
                last_change_time=self._stats.last_change_time,
                is_connected_to_self_coder=True,
            )

    def disconnect_from_brain(self) -> None:
        """두뇌 연결 해제 (느슨한 결합의 핵심: 언제든 분리 가능)."""
        with self._lock:
            self.self_coder = None
            self.auto_feed = False
            self._stats = WorkshopIntegrationStats(
                total_changes=self._stats.total_changes,
                total_patches_generated=self._stats.total_patches_generated,
                total_applied=self._stats.total_applied,
                avg_performance_improvement=self._stats.avg_performance_improvement,
                last_change_time=self._stats.last_change_time,
                is_connected_to_self_coder=False,
            )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_coding_workshop_adapter(
    state_dir: Path | str,
    project_root: Path | str | None = None,
    auto_feed: bool = False,
) -> CodingWorkshopAdapter:
    """코딩 워크숍 어댑터 생성."""
    return CodingWorkshopAdapter(
        state_dir=state_dir,
        project_root=project_root,
        auto_feed=auto_feed,
    )


__all__ = [
    "CodeWorkshopResult",
    "WorkshopIntegrationStats",
    "CodingWorkshopAdapter",
    "create_coding_workshop_adapter",
    "DEFAULT_CODE_CHANGE_TYPES",
]

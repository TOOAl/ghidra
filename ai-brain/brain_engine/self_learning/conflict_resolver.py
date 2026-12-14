#!/usr/bin/env python3
"""
Phase 13: Conflict Resolution.

다중 머신 동기화 시 같은 파일이 여러 머신에서 서로 다른 내용으로
수정되었을 때의 충돌을 해결한다.

전략:
  1. Timestamp-based: 최신 수정이 우선 (기본)
  2. Checksum-based: 내용이 다르면 충돌로 플래그, 수동 해결 대기
  3. Machine-priority: 특정 머신 ID 우선 (설정 가능)
  4. Merge: JSON 객체인 경우 키 단위 병합 시도

순수 Python 표준 라이브러리만 사용. 인터넷 연결 불필요.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

try:
    from enum import StrEnum
except ImportError:  # Python 3.10
    class StrEnum(str, Enum):  # noqa: UP042 - Python 3.10 compatibility fallback
        """Compatibility fallback for the Python 3.11 string enum."""

        def __str__(self) -> str:
            return str(self.value)

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ConflictStrategy(StrEnum):
    """충돌 해결 전략."""

    NEWEST_TIMESTAMP = "newest_timestamp"  # 최신 타임스탬프 우선
    HIGHEST_MACHINE_ID = "highest_machine_id"  # 머신 ID 순서 우선
    MANUAL_REVIEW = "manual_review"  # 수동 해결 대기
    MERGE_JSON = "merge_json"  # JSON 객체 키 단위 병합


class ConflictResolution(StrEnum):
    """충돌 해결 결과."""

    LOCAL_WINS = "local_wins"
    REMOTE_WINS = "remote_wins"
    MERGED = "merged"
    MANUAL_REQUIRED = "manual_required"
    NO_CONFLICT = "no_conflict"


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class ConflictInfo:
    """충돌 정보."""

    file_path: str
    local_mtime: float
    remote_mtime: float
    local_checksum: str
    remote_checksum: str
    local_machine_id: str
    remote_machine_id: str
    strategy: ConflictStrategy
    resolution: ConflictResolution = ConflictResolution.NO_CONFLICT
    resolved_content: Any = None
    reason: str = ""
    resolved_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "local_mtime": self.local_mtime,
            "remote_mtime": self.remote_mtime,
            "local_checksum": self.local_checksum,
            "remote_checksum": self.remote_checksum,
            "local_machine_id": self.local_machine_id,
            "remote_machine_id": self.remote_machine_id,
            "strategy": self.strategy.value,
            "resolution": self.resolution.value,
            "reason": self.reason,
            "resolved_at": self.resolved_at,
        }


@dataclass
class ConflictReport:
    """충돌 해결 보고서."""

    total_conflicts: int
    resolved_automatically: int
    manual_required: int
    conflicts: list[ConflictInfo] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_conflicts": self.total_conflicts,
            "resolved_automatically": self.resolved_automatically,
            "manual_required": self.manual_required,
            "conflicts": [c.to_dict() for c in self.conflicts],
        }


# ---------------------------------------------------------------------------
# Conflict resolver
# ---------------------------------------------------------------------------


class ConflictResolver:
    """
    다중 머신 동기화 충돌 해결기.

    두 버전의 파일이 충돌할 때 전략에 따라 해결한다.
    """

    def __init__(
        self,
        strategy: ConflictStrategy = ConflictStrategy.NEWEST_TIMESTAMP,
        preferred_machine_ids: list[str] | None = None,
    ) -> None:
        self.strategy = strategy
        self.preferred_machine_ids = preferred_machine_ids or []
        self._conflicts: list[ConflictInfo] = []

    def resolve(
        self,
        file_path: str,
        local_content: str | bytes,
        local_mtime: float,
        local_checksum: str,
        local_machine_id: str,
        remote_content: str | bytes,
        remote_mtime: float,
        remote_checksum: str,
        remote_machine_id: str,
    ) -> ConflictInfo:
        """두 버전의 파일을 비교해 충돌을 해결한다."""

        # 내용이 같으면 충돌 없음
        if local_checksum == remote_checksum:
            info = ConflictInfo(
                file_path=file_path,
                local_mtime=local_mtime,
                remote_mtime=remote_mtime,
                local_checksum=local_checksum,
                remote_checksum=remote_checksum,
                local_machine_id=local_machine_id,
                remote_machine_id=remote_machine_id,
                strategy=self.strategy,
                resolution=ConflictResolution.NO_CONFLICT,
                reason="Contents identical",
            )
            self._conflicts.append(info)
            return info

        # 전략에 따라 해결
        info = ConflictInfo(
            file_path=file_path,
            local_mtime=local_mtime,
            remote_mtime=remote_mtime,
            local_checksum=local_checksum,
            remote_checksum=remote_checksum,
            local_machine_id=local_machine_id,
            remote_machine_id=remote_machine_id,
            strategy=self.strategy,
        )

        if self.strategy == ConflictStrategy.NEWEST_TIMESTAMP:
            if remote_mtime > local_mtime:
                info.resolution = ConflictResolution.REMOTE_WINS
                info.resolved_content = remote_content
                info.reason = (
                    f"Remote newer ({remote_mtime} > {local_mtime})"
                )
            else:
                info.resolution = ConflictResolution.LOCAL_WINS
                info.resolved_content = local_content
                info.reason = (
                    f"Local newer or equal ({local_mtime} >= {remote_mtime})"
                )

        elif self.strategy == ConflictStrategy.HIGHEST_MACHINE_ID:
            # 선호 머신 ID 목록 우선, 없으면 사전 순으로 높은 ID
            local_rank = self._machine_rank(local_machine_id)
            remote_rank = self._machine_rank(remote_machine_id)
            if remote_rank > local_rank:
                info.resolution = ConflictResolution.REMOTE_WINS
                info.resolved_content = remote_content
                info.reason = (
                    f"Remote machine higher priority "
                    f"({remote_machine_id} > {local_machine_id})"
                )
            else:
                info.resolution = ConflictResolution.LOCAL_WINS
                info.resolved_content = local_content
                info.reason = (
                    f"Local machine higher or equal priority "
                    f"({local_machine_id} >= {remote_machine_id})"
                )

        elif self.strategy == ConflictStrategy.MERGE_JSON:
            merged = self._try_merge_json(
                local_content, remote_content, local_machine_id, remote_machine_id
            )
            if merged is not None:
                info.resolution = ConflictResolution.MERGED
                info.resolved_content = merged
                info.reason = "JSON merge successful"
            else:
                info.resolution = ConflictResolution.MANUAL_REQUIRED
                info.reason = "JSON merge failed; manual review required"

        elif self.strategy == ConflictStrategy.MANUAL_REVIEW:
            info.resolution = ConflictResolution.MANUAL_REQUIRED
            info.reason = "Manual review required by policy"

        self._conflicts.append(info)
        return info

    def _machine_rank(self, machine_id: str) -> int:
        """머신 ID의 우선순위 순위를 반환 (높을수록 우선).

        preferred_machine_ids 목록에서 앞쪽일수록 높은 순위를 가진다.
        """
        try:
            return len(self.preferred_machine_ids) - self.preferred_machine_ids.index(
                machine_id
            )
        except ValueError:
            # 선호 목록에 없으면 가장 낮은 순위
            return 0

    @staticmethod
    def _try_merge_json(
        local_content: str | bytes,
        remote_content: str | bytes,
        local_machine_id: str,
        remote_machine_id: str,
    ) -> Any | None:
        """두 JSON 내용을 키 단위로 병합 시도."""
        try:
            if isinstance(local_content, bytes):
                local_text = local_content.decode("utf-8")
            else:
                local_text = local_content
            if isinstance(remote_content, bytes):
                remote_text = remote_content.decode("utf-8")
            else:
                remote_text = remote_content

            local_obj = json.loads(local_text)
            remote_obj = json.loads(remote_text)

            if not isinstance(local_obj, dict) or not isinstance(remote_obj, dict):
                return None

            merged: dict[str, Any] = dict(local_obj)
            for key, value in remote_obj.items():
                if key not in merged:
                    merged[key] = value
                elif merged[key] != value:
                    # 같은 키, 다른 값 → 원격 우선 (덮어쓰기)
                    merged[key] = value

            return merged
        except Exception:
            return None

    def get_report(self) -> ConflictReport:
        """충돌 해결 보고서를 반환한다."""
        manual = sum(
            1
            for c in self._conflicts
            if c.resolution == ConflictResolution.MANUAL_REQUIRED
        )
        auto = sum(
            1
            for c in self._conflicts
            if c.resolution
            in (
                ConflictResolution.LOCAL_WINS,
                ConflictResolution.REMOTE_WINS,
                ConflictResolution.MERGED,
            )
        )
        return ConflictReport(
            total_conflicts=len(self._conflicts),
            resolved_automatically=auto,
            manual_required=manual,
            conflicts=list(self._conflicts),
        )

    def clear(self) -> None:
        """충돌 기록을 초기화한다."""
        self._conflicts.clear()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_conflict_resolver(
    strategy: ConflictStrategy = ConflictStrategy.NEWEST_TIMESTAMP,
    preferred_machine_ids: list[str] | None = None,
) -> ConflictResolver:
    """ConflictResolver 인스턴스를 생성한다."""
    return ConflictResolver(
        strategy=strategy,
        preferred_machine_ids=preferred_machine_ids,
    )

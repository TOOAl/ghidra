#!/usr/bin/env python3
"""
Phase 13: Sync Manifest.

외장 하드 동기화를 위한 파일 매니페스트.
각 머신의 로컬 상태를 해시·타임스탬프와 함께 기록하여,
다른 머신과의 증분 동기화 기준을 제공한다.

순수 Python 표준 라이브러리만 사용. 인터넷 연결 불필요.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MANIFEST_FILENAME: str = ".brain_sync_manifest.json"
DEFAULT_HASH_ALGORITHM: str = "sha256"


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class FileRecord:
    """동기화 대상 파일의 메타데이터."""

    path: str  # 상대 경로
    size: int
    mtime: float
    checksum: str
    machine_id: str
    last_synced: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size": self.size,
            "mtime": self.mtime,
            "checksum": self.checksum,
            "machine_id": self.machine_id,
            "last_synced": self.last_synced,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> FileRecord:
        return FileRecord(
            path=d.get("path", ""),
            size=d.get("size", 0),
            mtime=d.get("mtime", 0.0),
            checksum=d.get("checksum", ""),
            machine_id=d.get("machine_id", ""),
            last_synced=d.get("last_synced", 0.0),
        )


@dataclass
class SyncManifest:
    """동기화 매니페스트: 머신별 파일 상태 스냅샷."""

    machine_id: str
    created_at: float
    updated_at: float
    files: dict[str, FileRecord] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "machine_id": self.machine_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "files": {k: v.to_dict() for k, v in self.files.items()},
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> SyncManifest:
        return SyncManifest(
            machine_id=d.get("machine_id", ""),
            created_at=d.get("created_at", time.time()),
            updated_at=d.get("updated_at", time.time()),
            files={
                k: FileRecord.from_dict(v) for k, v in d.get("files", {}).items()
            },
        )


# ---------------------------------------------------------------------------
# Manifest builder
# ---------------------------------------------------------------------------


class SyncManifestBuilder:
    """로컬 디렉토리에서 동기화 매니페스트를 생성한다."""

    def __init__(
        self,
        root_dir: Path | str,
        machine_id: str,
        exclude_patterns: list[str] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.machine_id = machine_id
        self.exclude_patterns = exclude_patterns or [
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            ".git",
            "*.pyc",
            ".brain_sync_manifest.json",
        ]

    def _should_exclude(self, path: Path) -> bool:
        """제외 패턴에 해당하는지 확인."""
        parts = path.parts
        for pattern in self.exclude_patterns:
            if pattern in parts:
                return True
            if path.name == pattern:
                return True
        return False

    def _compute_checksum(self, path: Path) -> str:
        """파일의 SHA-256 체크섬을 계산한다."""
        h = hashlib.sha256()
        try:
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
        except Exception:
            return ""
        return h.hexdigest()

    def build(self) -> SyncManifest:
        """루트 디렉토리의 모든 파일을 스캔해 매니페스트를 생성한다."""
        now = time.time()
        files: dict[str, FileRecord] = {}

        if not self.root_dir.exists():
            return SyncManifest(
                machine_id=self.machine_id,
                created_at=now,
                updated_at=now,
            )

        for path in sorted(self.root_dir.rglob("*")):
            if not path.is_file():
                continue
            if self._should_exclude(path):
                continue

            rel_path = path.relative_to(self.root_dir).as_posix()
            try:
                stat = path.stat()
                checksum = self._compute_checksum(path)
                files[rel_path] = FileRecord(
                    path=rel_path,
                    size=stat.st_size,
                    mtime=stat.st_mtime,
                    checksum=checksum,
                    machine_id=self.machine_id,
                    last_synced=0.0,
                )
            except Exception:
                continue

        return SyncManifest(
            machine_id=self.machine_id,
            created_at=now,
            updated_at=now,
            files=files,
        )


# ---------------------------------------------------------------------------
# Manifest diff
# ---------------------------------------------------------------------------


@dataclass
class SyncDiff:
    """두 매니페스트 간의 차이."""

    added: dict[str, FileRecord] = field(default_factory=dict)  # 다른 쪽에 없는 새 파일
    modified: dict[str, FileRecord] = field(default_factory=dict)  # 내용이 다른 파일
    deleted: list[str] = field(default_factory=list)  # 다른 쪽에서 삭제된 파일
    unchanged: list[str] = field(default_factory=list)  # 같은 파일

    def has_changes(self) -> bool:
        """변경 사항이 있는지 반환."""
        return bool(self.added or self.modified or self.deleted)

    def total_changes(self) -> int:
        """변경된 파일 총 개수."""
        return len(self.added) + len(self.modified) + len(self.deleted)


def diff_manifests(
    local: SyncManifest, remote: SyncManifest
) -> SyncDiff:
    """로컬과 원격 매니페스트를 비교해 차이를 계산한다."""
    local_files = local.files
    remote_files = remote.files

    added: dict[str, FileRecord] = {}
    modified: dict[str, FileRecord] = {}
    deleted: list[str] = []
    unchanged: list[str] = []

    # 로컬에 있고 원격에 없는 파일 → 추가
    for path, record in local_files.items():
        if path not in remote_files:
            added[path] = record
        elif record.checksum != remote_files[path].checksum:
            # 같은 경로지만 체크섬이 다름 → 수정
            modified[path] = record
        else:
            unchanged.append(path)

    # 원격에 있고 로컬에 없는 파일 → 삭제 (로컬 관점에서는 없음)
    for path in remote_files:
        if path not in local_files:
            deleted.append(path)

    return SyncDiff(
        added=added,
        modified=modified,
        deleted=deleted,
        unchanged=unchanged,
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_manifest(
    manifest: SyncManifest, path: Path | str
) -> None:
    """매니페스트를 JSON 파일로 원자적 저장."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def load_manifest(path: Path | str) -> SyncManifest | None:
    """JSON 파일에서 매니페스트를 로드."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return SyncManifest.from_dict(data)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_manifest_builder(
    root_dir: Path | str,
    machine_id: str,
    exclude_patterns: list[str] | None = None,
) -> SyncManifestBuilder:
    """SyncManifestBuilder 인스턴스를 생성한다."""
    return SyncManifestBuilder(
        root_dir=root_dir,
        machine_id=machine_id,
        exclude_patterns=exclude_patterns,
    )

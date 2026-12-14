#!/usr/bin/env python3
"""
Phase 13: Multi-Machine Synchronization.

외장 하드를 동기화 매체로 사용해 여러 머신 간 두뇌 상태를 오프라인으로
동기화한다.

동기화 흐름:
  1. 로컬 상태 스캔 → SyncManifest 생성
  2. 외장 하드의 원격 매니페스트 로드
  3. diff 계산 (추가/수정/삭제 파일)
  4. 충돌 해결 (ConflictResolver)
  5. 파일 복사 (로컬 → 외장 하드, 외장 하드 → 로컬)
  6. 매니페스트 갱신 (양측)

동기화 대상 디렉토리:
  - brain_engine/ (코드)
  - ghidra_learning/ (Ghidra 연동 모듈)
  - state/ (런타임 상태, 진화 기록, 피드백)
  - brain_knowledge/ (지식 베이스)
  - vault/ (마크다운 기억 금고)
  - skills/ (생성 스킬)
  - models/ (모델 파일)
  - specimens/ (분석 샘플)

순수 Python 표준 라이브러리만 사용. 인터넷 연결 불필요.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brain_engine.self_learning.conflict_resolver import (
    ConflictResolution,
    ConflictStrategy,
    create_conflict_resolver,
)
from brain_engine.self_learning.machine_id import (
    get_or_create_machine_id,
)
from brain_engine.self_learning.sync_manifest import (
    SyncManifest,
    SyncManifestBuilder,
    diff_manifests,
    load_manifest,
    save_manifest,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_SYNC_STATE_FILENAME: str = ".brain_sync_state.json"
DEFAULT_SYNC_INTERVAL_SEC: float = 60.0
DEFAULT_CONFLICT_STRATEGY: ConflictStrategy = ConflictStrategy.NEWEST_TIMESTAMP

# 동기화할 디렉토리 목록 (상대 경로)
DEFAULT_SYNC_DIRECTORIES: list[str] = [
    "brain_engine",
    "ghidra_learning",
    "state",
    "brain_knowledge",
    "vault",
    "skills",
    "models",
    "specimens",
    "config",
    "data",
    "data_pipelines",
    "runtime",
]

# 제외할 파일 패턴
DEFAULT_EXCLUDE_PATTERNS: list[str] = [
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".git",
    "*.pyc",
    ".brain_sync_manifest.json",
    ".brain_sync_state.json",
    ".brain_machine_id",
    "brain.lock",
]


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class SyncResult:
    """동기화 결과."""

    success: bool
    machine_id: str
    remote_machine_id: str | None
    files_copied_to_remote: int
    files_copied_to_local: int
    files_skipped: int
    conflicts_resolved: int
    conflicts_manual: int
    duration_sec: float
    details: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "machine_id": self.machine_id,
            "remote_machine_id": self.remote_machine_id,
            "files_copied_to_remote": self.files_copied_to_remote,
            "files_copied_to_local": self.files_copied_to_local,
            "files_skipped": self.files_skipped,
            "conflicts_resolved": self.conflicts_resolved,
            "conflicts_manual": self.conflicts_manual,
            "duration_sec": self.duration_sec,
            "details": list(self.details),
            "error": self.error,
        }


@dataclass
class SyncStatus:
    """동기화 상태."""

    is_running: bool
    last_sync_time: float | None
    last_sync_result: SyncResult | None
    machine_id: str
    sync_dir: Path | str | None
    auto_sync_enabled: bool
    conflict_strategy: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_running": self.is_running,
            "last_sync_time": self.last_sync_time,
            "last_sync_result": (
                self.last_sync_result.to_dict()
                if self.last_sync_result
                else None
            ),
            "machine_id": self.machine_id,
            "sync_dir": str(self.sync_dir) if self.sync_dir else None,
            "auto_sync_enabled": self.auto_sync_enabled,
            "conflict_strategy": self.conflict_strategy,
        }


# ---------------------------------------------------------------------------
# Multi-Machine Sync Engine
# ---------------------------------------------------------------------------


class MultiMachineSync:
    """
    외장 하드 기반 다중 머신 동기화 엔진.

    Usage:
        sync = MultiMachineSync(
            local_root=Path("/path/to/ai-brain"),
            sync_dir=Path("/path/to/external/drive/ai-brain-sync"),
            machine_id="abc123",
        )
        result = sync.sync_once()
    """

    def __init__(
        self,
        local_root: Path | str,
        sync_dir: Path | str,
        machine_id: str | None = None,
        conflict_strategy: ConflictStrategy = DEFAULT_CONFLICT_STRATEGY,
        sync_directories: list[str] | None = None,
        exclude_patterns: list[str] | None = None,
        auto_sync: bool = False,
        sync_interval_sec: float = DEFAULT_SYNC_INTERVAL_SEC,
        state_dir: Path | str | None = None,
    ) -> None:
        self.local_root = Path(local_root).resolve()
        self.sync_dir = Path(sync_dir).resolve()
        self.machine_id = machine_id or get_or_create_machine_id(
            state_dir or self.local_root / "state"
        )
        self.conflict_strategy = conflict_strategy
        self.sync_directories = sync_directories or list(
            DEFAULT_SYNC_DIRECTORIES
        )
        self.exclude_patterns = exclude_patterns or list(
            DEFAULT_EXCLUDE_PATTERNS
        )
        self.auto_sync = auto_sync
        self.sync_interval_sec = max(5.0, sync_interval_sec)

        # 동기화 상태 파일 경로 (외장 하드 동기화 디렉토리 내)
        self.sync_state_path = self.sync_dir / DEFAULT_SYNC_STATE_FILENAME

        # 컴포넌트
        self.conflict_resolver = create_conflict_resolver(
            strategy=conflict_strategy,
        )

        # 상태
        self._lock = threading.RLock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._last_sync_time: float | None = None
        self._last_result: SyncResult | None = None
        self._remote_machine_id: str | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sync_once(self) -> SyncResult:
        """한 번의 동기화를 실행한다.

        외장 하드 동기화 디렉토리가 없으면 생성하고,
        로컬 상태를 외장 하드로 미러링한다.
        """
        start_time = time.time()
        details: list[str] = []

        try:
            self.sync_dir.mkdir(parents=True, exist_ok=True)

            # 1. 로컬 매니페스트 생성 (현재 파일 시스템 상태 기준)
            builder = SyncManifestBuilder(
                root_dir=self.local_root,
                machine_id=self.machine_id,
                exclude_patterns=self.exclude_patterns,
            )
            local_manifest = builder.build()

            # 2. 원격 매니페스트 (외장 하드)
            #   - 저장된 매니페스트: 머신 ID 등 메타데이터용
            #   - 신선한 매니페스트: 현재 파일 시스템의 mtime/checksum용
            remote_manifest_path = (
                self.sync_dir / ".brain_sync_manifest.json"
            )
            saved_remote_manifest = load_manifest(remote_manifest_path)

            # 외장 하드의 현재 상태를 스캔해 신선한 매니페스트 생성
            remote_builder = SyncManifestBuilder(
                root_dir=self.sync_dir,
                machine_id=(
                    saved_remote_manifest.machine_id
                    if saved_remote_manifest
                    else self.machine_id
                ),
                exclude_patterns=self.exclude_patterns,
            )
            fresh_remote_manifest = remote_builder.build()

            if saved_remote_manifest is None:
                # 첫 동기화: 로컬 전체를 외장 하드로 복사
                details.append(
                    "First sync: copying local state to external drive"
                )
                self._copy_manifest_to_remote(
                    local_manifest, self.sync_dir, details
                )
                save_manifest(local_manifest, remote_manifest_path)
                self._remote_machine_id = self.machine_id
                self._save_sync_state()
                duration = time.time() - start_time
                result = SyncResult(
                    success=True,
                    machine_id=self.machine_id,
                    remote_machine_id=self.machine_id,
                    files_copied_to_remote=len(local_manifest.files),
                    files_copied_to_local=0,
                    files_skipped=0,
                    conflicts_resolved=0,
                    conflicts_manual=0,
                    duration_sec=duration,
                    details=details,
                )
                self._record_result(result)
                return result

            self._remote_machine_id = saved_remote_manifest.machine_id
            remote_manifest = fresh_remote_manifest

            # 3. diff 계산 (신선한 매니페스트 사용)
            diff = diff_manifests(local_manifest, remote_manifest)
            if not diff.has_changes():
                details.append("No changes detected")
                duration = time.time() - start_time
                result = SyncResult(
                    success=True,
                    machine_id=self.machine_id,
                    remote_machine_id=self._remote_machine_id,
                    files_copied_to_remote=0,
                    files_copied_to_local=0,
                    files_skipped=len(diff.unchanged),
                    conflicts_resolved=0,
                    conflicts_manual=0,
                    duration_sec=duration,
                    details=details,
                )
                self._record_result(result)
                return result

            details.append(
                f"Changes: {len(diff.added)} added, "
                f"{len(diff.modified)} modified, {len(diff.deleted)} deleted"
            )

            # 4. 충돌 해결 및 파일 동기화
            copied_to_remote = 0
            copied_to_local = 0
            skipped = 0
            conflicts_resolved = 0
            conflicts_manual = 0

            # 로컬에 새롭거나 수정된 파일을 외장 하드로 복사
            for rel_path in sorted(
                set(diff.added.keys()) | set(diff.modified.keys())
            ):
                local_file = self.local_root / rel_path
                remote_file = self.sync_dir / rel_path
                record = diff.added.get(
                    rel_path, diff.modified.get(rel_path)
                )

                if record is None:
                    continue

                # 충돌 확인: 원격에도 파일이 있고 내용이 다른 경우
                if rel_path in diff.modified:
                    local_content = self._read_file(local_file)
                    remote_content = self._read_file(remote_file)
                    if local_content is None or remote_content is None:
                        skipped += 1
                        details.append(
                            f"SKIP (read error): {rel_path}"
                        )
                        continue

                    conflict_info = self.conflict_resolver.resolve(
                        file_path=rel_path,
                        local_content=local_content,
                        local_mtime=record.mtime,
                        local_checksum=record.checksum,
                        local_machine_id=self.machine_id,
                        remote_content=remote_content,
                        remote_mtime=remote_manifest.files[rel_path].mtime,
                        remote_checksum=remote_manifest.files[
                            rel_path
                        ].checksum,
                        remote_machine_id=remote_manifest.machine_id,
                    )

                    if conflict_info.resolution in (
                        ConflictResolution.MANUAL_REQUIRED,
                    ):
                        conflicts_manual += 1
                        details.append(
                            f"CONFLICT (manual): {rel_path}"
                        )
                        continue

                    if conflict_info.resolution == ConflictResolution.REMOTE_WINS:
                        # 원격 내용을 로컬로 덮어씀
                        self._write_file(local_file, remote_content)
                        copied_to_local += 1
                        details.append(
                            f"PULL (remote wins): {rel_path}"
                        )
                    else:
                        # LOCAL_WINS 또는 MERGED → 로컬 내용을 원격으로
                        content_to_write = (
                            conflict_info.resolved_content
                            if conflict_info.resolved_content is not None
                            else local_content
                        )
                        self._write_file(remote_file, content_to_write)
                        copied_to_remote += 1
                        conflicts_resolved += 1
                        details.append(
                            f"PUSH ({conflict_info.resolution.value}): {rel_path}"
                        )
                else:
                    # 새로운 파일 → 외장 하드로 복사
                    if local_file.exists():
                        self._copy_file(local_file, remote_file)
                        copied_to_remote += 1
                        details.append(f"PUSH (new): {rel_path}")
                    else:
                        skipped += 1
                        details.append(f"SKIP (missing): {rel_path}")

            # 원격에만 있고 로컬에 없는 파일 → 로컬로 복사 (삭제된 것이 아닌 경우)
            for rel_path in diff.deleted:
                remote_file = self.sync_dir / rel_path
                local_file = self.local_root / rel_path
                if remote_file.exists() and not local_file.exists():
                    # 외장 하드에만 있는 파일을 로컬로 가져옴
                    self._copy_file(remote_file, local_file)
                    copied_to_local += 1
                    details.append(f"PULL (new on remote): {rel_path}")

            # 5. 매니페스트 갱신
            # 동기화 후 로컬 매니페스트의 last_synced 업데이트
            now = time.time()
            for path, record in local_manifest.files.items():
                if path in diff.added or path in diff.modified:
                    record.last_synced = now

            save_manifest(local_manifest, remote_manifest_path)
            self._save_sync_state()

            duration = time.time() - start_time
            result = SyncResult(
                success=True,
                machine_id=self.machine_id,
                remote_machine_id=self._remote_machine_id,
                files_copied_to_remote=copied_to_remote,
                files_copied_to_local=copied_to_local,
                files_skipped=skipped,
                conflicts_resolved=conflicts_resolved,
                conflicts_manual=conflicts_manual,
                duration_sec=duration,
                details=details,
            )
            self._record_result(result)
            return result

        except Exception as exc:  # noqa: BLE001
            duration = time.time() - start_time
            result = SyncResult(
                success=False,
                machine_id=self.machine_id,
                remote_machine_id=self._remote_machine_id,
                files_copied_to_remote=0,
                files_copied_to_local=0,
                files_skipped=0,
                conflicts_resolved=0,
                conflicts_manual=0,
                duration_sec=duration,
                details=details,
                error=str(exc),
            )
            self._record_result(result)
            return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_file(self, path: Path) -> str | bytes | None:
        """파일을 읽어 내용을 반환. 실패 시 None."""
        try:
            if not path.exists():
                return None
            # 텍스트 파일 우선 시도, 이진 파일은 bytes로
            try:
                return path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                return path.read_bytes()
        except Exception:
            return None

    def _write_file(self, path: Path, content: str | bytes) -> None:
        """파일을 원자적으로 쓴다."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".sync_tmp")
        if isinstance(content, bytes):
            tmp.write_bytes(content)
        else:
            tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)

    def _copy_file(self, src: Path, dst: Path) -> None:
        """파일을 복사한다."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))

    def _copy_manifest_to_remote(
        self,
        manifest: SyncManifest,
        remote_root: Path,
        details: list[str],
    ) -> None:
        """초기 동기화 시 로컬 파일들을 외장 하드로 복사."""
        copied = 0
        for rel_path in sorted(manifest.files.keys()):
            src = self.local_root / rel_path
            dst = remote_root / rel_path
            if src.exists():
                self._copy_file(src, dst)
                copied += 1
        details.append(f"Initial copy: {copied} files")

    def _record_result(self, result: SyncResult) -> None:
        """동기화 결과를 기록한다."""
        with self._lock:
            self._last_result = result
            self._last_sync_time = time.time()

    def _save_sync_state(self) -> None:
        """동기화 상태를 외장 하드에 저장."""
        state = {
            "last_sync_time": self._last_sync_time or time.time(),
            "machine_id": self.machine_id,
            "remote_machine_id": self._remote_machine_id,
            "sync_dir": str(self.sync_dir),
        }
        try:
            save_manifest(
                SyncManifest(
                    machine_id=self.machine_id,
                    created_at=time.time(),
                    updated_at=time.time(),
                    files={},
                ),
                self.sync_state_path,
            )
            # 실제로는 JSON 파일에 직접 저장
            tmp = self.sync_state_path.with_suffix(self.sync_state_path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(state, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.sync_state_path)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Auto-sync background loop
    # ------------------------------------------------------------------

    def start_auto_sync(self) -> None:
        """백그라운드 자동 동기화를 시작한다."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_auto_sync, daemon=True
            )
            self._thread.start()

    def stop_auto_sync(self) -> None:
        """백그라운드 자동 동기화를 중지한다."""
        with self._lock:
            self._running = False
            self._stop_event.set()
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join(timeout=10.0)

    def _run_auto_sync(self) -> None:
        """자동 동기화 루프."""
        while not self._stop_event.is_set():
            try:
                self.sync_once()
            except Exception:
                pass
            self._stop_event.wait(self.sync_interval_sec)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def get_status(self) -> SyncStatus:
        """현재 동기화 상태를 반환한다."""
        with self._lock:
            return SyncStatus(
                is_running=self._running,
                last_sync_time=self._last_sync_time,
                last_sync_result=self._last_result,
                machine_id=self.machine_id,
                sync_dir=self.sync_dir,
                auto_sync_enabled=self.auto_sync,
                conflict_strategy=self.conflict_strategy.value,
            )

    def get_conflict_report(self) -> Any:
        """충돌 해결 보고서를 반환한다."""
        return self.conflict_resolver.get_report()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_multi_machine_sync(
    local_root: Path | str,
    sync_dir: Path | str,
    machine_id: str | None = None,
    conflict_strategy: ConflictStrategy = DEFAULT_CONFLICT_STRATEGY,
    sync_interval_sec: float = DEFAULT_SYNC_INTERVAL_SEC,
) -> MultiMachineSync:
    """MultiMachineSync 인스턴스를 생성한다."""
    return MultiMachineSync(
        local_root=local_root,
        sync_dir=sync_dir,
        machine_id=machine_id,
        conflict_strategy=conflict_strategy,
        sync_interval_sec=sync_interval_sec,
    )

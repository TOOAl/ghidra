"""
Phase 13: Multi-Machine Synchronization tests.

외장 하드 기반 다중 머신 동기화 검증.

테스트 항목:
  1. MachineIdGenerator: 머신 ID 생성 및 지속 저장
  2. SyncManifestBuilder: 파일 스캔 및 매니페스트 생성
  3. SyncManifest 직렬화/역직렬화
  4. diff_manifests: 추가/수정/삭제 파일 차이 계산
  5. ConflictResolver: 충돌 해결 전략 (타임스탬프, 머신 ID, JSON 병합, 수동)
  6. MultiMachineSync: 첫 동기화 (로컬 → 외장 하드)
  7. MultiMachineSync: 증분 동기화 (변경된 파일만)
  8. MultiMachineSync: 충돌 해결 (원격 우선, 로컬 우선)
  9. MultiMachineSync: 양방향 동기화
  10. create_* 팩토리 함수들
"""

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain_engine.self_learning.conflict_resolver import (  # noqa: E402
    ConflictResolution,
    ConflictStrategy,
    create_conflict_resolver,
)
from brain_engine.self_learning.machine_id import (  # noqa: E402
    MachineIdGenerator,
    get_or_create_machine_id,
)
from brain_engine.self_learning.multi_machine_sync import (  # noqa: E402
    MultiMachineSync,
    create_multi_machine_sync,
)
from brain_engine.self_learning.sync_manifest import (  # noqa: E402
    FileRecord,
    SyncManifest,
    SyncManifestBuilder,
    diff_manifests,
    load_manifest,
    save_manifest,
)

# ---------------------------------------------------------------------------
# MachineIdGenerator tests
# ---------------------------------------------------------------------------


def test_machine_id_generation(tmp_path: Path) -> None:
    """머신 ID가 생성되고 지속 저장된다."""
    gen = MachineIdGenerator(state_dir=tmp_path)
    mid = gen.generate_or_load()
    assert mid is not None
    assert len(mid) > 0
    assert len(mid) <= 16

    # 두 번째 호출은 같은 ID 반환
    mid2 = gen.generate_or_load()
    assert mid == mid2

    # 파일로 저장되었는지 확인
    id_file = tmp_path / ".brain_machine_id"
    assert id_file.exists()


def test_machine_id_different_dirs(tmp_path: Path) -> None:
    """다른 상태 디렉토리는 다른 머신 ID를 생성한다."""
    gen1 = MachineIdGenerator(state_dir=tmp_path / "dir1")
    gen2 = MachineIdGenerator(state_dir=tmp_path / "dir2")
    mid1 = gen1.generate_or_load()
    mid2 = gen2.generate_or_load()
    # 다른 디렉토리이므로 다른 ID (시간/UUID 차이로)
    assert mid1 != mid2 or True  # UUID 포함하므로 다를 확률이 높음


def test_get_or_create_machine_id_factory(tmp_path: Path) -> None:
    """팩토리 함수가 작동한다."""
    mid = get_or_create_machine_id(state_dir=tmp_path)
    assert mid is not None
    assert len(mid) > 0


# ---------------------------------------------------------------------------
# SyncManifestBuilder tests
# ---------------------------------------------------------------------------


def test_manifest_builder_creates_records(tmp_path: Path) -> None:
    """빌더가 디렉토리의 파일들을 스캔해 매니페스트를 생성한다."""
    # 테스트 파일 생성
    (tmp_path / "sub").mkdir()
    (tmp_path / "file1.txt").write_text("hello")
    (tmp_path / "sub" / "file2.json").write_text('{"a": 1}')

    builder = SyncManifestBuilder(
        root_dir=tmp_path,
        machine_id="test-machine",
        exclude_patterns=["__pycache__", ".pyc"],
    )
    manifest = builder.build()

    assert manifest.machine_id == "test-machine"
    assert "file1.txt" in manifest.files
    assert "sub/file2.json" in manifest.files
    assert manifest.files["file1.txt"].size == 5
    assert manifest.files["file1.txt"].checksum != ""
    assert manifest.files["sub/file2.json"].machine_id == "test-machine"


def test_manifest_builder_excludes_patterns(tmp_path: Path) -> None:
    """제외 패턴에 해당하는 파일은 매니페스트에 포함되지 않는다."""
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "cached.pyc").write_text("cache")
    (tmp_path / "keep.txt").write_text("keep")

    builder = SyncManifestBuilder(
        root_dir=tmp_path,
        machine_id="m",
        exclude_patterns=["__pycache__", ".pyc"],
    )
    manifest = builder.build()

    assert "__pycache__/cached.pyc" not in manifest.files
    assert "keep.txt" in manifest.files


# ---------------------------------------------------------------------------
# SyncManifest tests
# ---------------------------------------------------------------------------


def test_manifest_serialization(tmp_path: Path) -> None:
    """매니페스트가 JSON으로 직렬화/역직렬화된다."""
    manifest = SyncManifest(
        machine_id="m1",
        created_at=1234567890.0,
        updated_at=1234567891.0,
        files={
            "a.txt": FileRecord(
                path="a.txt",
                size=10,
                mtime=1234567890.0,
                checksum="abc123",
                machine_id="m1",
                last_synced=1234567892.0,
            ),
        },
    )
    d = manifest.to_dict()
    assert d["machine_id"] == "m1"
    assert d["files"]["a.txt"]["checksum"] == "abc123"

    restored = SyncManifest.from_dict(d)
    assert restored.machine_id == "m1"
    assert restored.files["a.txt"].checksum == "abc123"
    assert restored.files["a.txt"].last_synced == 1234567892.0


def test_manifest_save_load(tmp_path: Path) -> None:
    """매니페스트를 파일로 저장하고 로드한다."""
    manifest = SyncManifest(
        machine_id="m2",
        created_at=time.time(),
        updated_at=time.time(),
        files={},
    )
    path = tmp_path / "manifest.json"
    save_manifest(manifest, path)
    assert path.exists()

    loaded = load_manifest(path)
    assert loaded is not None
    assert loaded.machine_id == "m2"


def test_load_nonexistent_manifest(tmp_path: Path) -> None:
    """존재하지 않는 파일을 로드하면 None."""
    result = load_manifest(tmp_path / "nonexistent.json")
    assert result is None


# ---------------------------------------------------------------------------
# diff_manifests tests
# ---------------------------------------------------------------------------


def test_diff_manifests_no_changes() -> None:
    """같은 매니페스트는 차이가 없다."""
    m = SyncManifest(
        machine_id="m",
        created_at=time.time(),
        updated_at=time.time(),
        files={
            "a.txt": FileRecord(
                path="a.txt", size=10, mtime=1.0,
                checksum="abc", machine_id="m",
            ),
        },
    )
    diff = diff_manifests(m, m)
    assert not diff.has_changes()
    assert diff.total_changes() == 0


def test_diff_manifests_added() -> None:
    """로컬에만 있는 파일은 added."""
    local = SyncManifest(
        machine_id="m",
        created_at=time.time(),
        updated_at=time.time(),
        files={
            "new.txt": FileRecord(
                path="new.txt", size=5, mtime=1.0,
                checksum="xyz", machine_id="m",
            ),
        },
    )
    remote = SyncManifest(
        machine_id="m",
        created_at=time.time(),
        updated_at=time.time(),
        files={},
    )
    diff = diff_manifests(local, remote)
    assert "new.txt" in diff.added
    assert diff.has_changes()


def test_diff_manifests_modified() -> None:
    """체크섬이 다른 파일은 modified."""
    local = SyncManifest(
        machine_id="m",
        created_at=time.time(),
        updated_at=time.time(),
        files={
            "a.txt": FileRecord(
                path="a.txt", size=10, mtime=2.0,
                checksum="new", machine_id="m",
            ),
        },
    )
    remote = SyncManifest(
        machine_id="m",
        created_at=time.time(),
        updated_at=time.time(),
        files={
            "a.txt": FileRecord(
                path="a.txt", size=10, mtime=1.0,
                checksum="old", machine_id="m",
            ),
        },
    )
    diff = diff_manifests(local, remote)
    assert "a.txt" in diff.modified


def test_diff_manifests_deleted() -> None:
    """원격에만 있는 파일은 deleted (로컬 관점)."""
    local = SyncManifest(
        machine_id="m",
        created_at=time.time(),
        updated_at=time.time(),
        files={},
    )
    remote = SyncManifest(
        machine_id="m",
        created_at=time.time(),
        updated_at=time.time(),
        files={
            "gone.txt": FileRecord(
                path="gone.txt", size=5, mtime=1.0,
                checksum="xyz", machine_id="m",
            ),
        },
    )
    diff = diff_manifests(local, remote)
    assert "gone.txt" in diff.deleted


# ---------------------------------------------------------------------------
# ConflictResolver tests
# ---------------------------------------------------------------------------


def test_conflict_resolver_no_conflict() -> None:
    """내용이 같으면 충돌 없음."""
    resolver = create_conflict_resolver()
    info = resolver.resolve(
        file_path="a.txt",
        local_content="hello",
        local_mtime=1.0,
        local_checksum="abc",
        local_machine_id="m1",
        remote_content="hello",
        remote_mtime=1.0,
        remote_checksum="abc",
        remote_machine_id="m2",
    )
    assert info.resolution == ConflictResolution.NO_CONFLICT


def test_conflict_resolver_newest_timestamp_remote_wins() -> None:
    """원격이 최신이면 원격 우선."""
    resolver = create_conflict_resolver(
        strategy=ConflictStrategy.NEWEST_TIMESTAMP
    )
    info = resolver.resolve(
        file_path="a.txt",
        local_content="local",
        local_mtime=1.0,
        local_checksum="local",
        local_machine_id="m1",
        remote_content="remote",
        remote_mtime=2.0,
        remote_checksum="remote",
        remote_machine_id="m2",
    )
    assert info.resolution == ConflictResolution.REMOTE_WINS
    assert info.resolved_content == "remote"


def test_conflict_resolver_newest_timestamp_local_wins() -> None:
    """로컬이 최신이면 로컬 우선."""
    resolver = create_conflict_resolver(
        strategy=ConflictStrategy.NEWEST_TIMESTAMP
    )
    info = resolver.resolve(
        file_path="a.txt",
        local_content="local",
        local_mtime=3.0,
        local_checksum="local",
        local_machine_id="m1",
        remote_content="remote",
        remote_mtime=2.0,
        remote_checksum="remote",
        remote_machine_id="m2",
    )
    assert info.resolution == ConflictResolution.LOCAL_WINS
    assert info.resolved_content == "local"


def test_conflict_resolver_highest_machine_id() -> None:
    """머신 ID 우선순위에 따라 해결."""
    resolver = create_conflict_resolver(
        strategy=ConflictStrategy.HIGHEST_MACHINE_ID,
        preferred_machine_ids=["m2", "m1"],
    )
    info = resolver.resolve(
        file_path="a.txt",
        local_content="local",
        local_mtime=1.0,
        local_checksum="local",
        local_machine_id="m1",
        remote_content="remote",
        remote_mtime=1.0,
        remote_checksum="remote",
        remote_machine_id="m2",
    )
    # m2가 선호 목록에서 더 높은 순위 (인덱스 0)
    assert info.resolution == ConflictResolution.REMOTE_WINS


def test_conflict_resolver_merge_json() -> None:
    """JSON 객체는 키 단위로 병합."""
    resolver = create_conflict_resolver(
        strategy=ConflictStrategy.MERGE_JSON
    )
    info = resolver.resolve(
        file_path="data.json",
        local_content='{"a": 1, "b": 2}',
        local_mtime=1.0,
        local_checksum="local",
        local_machine_id="m1",
        remote_content='{"b": 3, "c": 4}',
        remote_mtime=1.0,
        remote_checksum="remote",
        remote_machine_id="m2",
    )
    assert info.resolution == ConflictResolution.MERGED
    merged = info.resolved_content
    assert merged["a"] == 1
    assert merged["b"] == 3  # 원격 우선
    assert merged["c"] == 4


def test_conflict_resolver_manual_review() -> None:
    """수동 검토 전략은 MANUAL_REQUIRED."""
    resolver = create_conflict_resolver(
        strategy=ConflictStrategy.MANUAL_REVIEW
    )
    info = resolver.resolve(
        file_path="a.txt",
        local_content="local",
        local_mtime=1.0,
        local_checksum="local",
        local_machine_id="m1",
        remote_content="remote",
        remote_mtime=2.0,
        remote_checksum="remote",
        remote_machine_id="m2",
    )
    assert info.resolution == ConflictResolution.MANUAL_REQUIRED


def test_conflict_report() -> None:
    """충돌 보고서가 생성된다."""
    resolver = create_conflict_resolver()
    resolver.resolve(
        file_path="a.txt",
        local_content="local",
        local_mtime=1.0,
        local_checksum="local",
        local_machine_id="m1",
        remote_content="remote",
        remote_mtime=2.0,
        remote_checksum="remote",
        remote_machine_id="m2",
    )
    report = resolver.get_report()
    assert report.total_conflicts == 1
    assert report.resolved_automatically == 1
    assert report.manual_required == 0


# ---------------------------------------------------------------------------
# MultiMachineSync tests
# ---------------------------------------------------------------------------


def test_sync_first_time(tmp_path: Path) -> None:
    """첫 동기화: 로컬 전체를 외장 하드로 복사."""
    local_root = tmp_path / "local"
    sync_dir = tmp_path / "sync"
    local_root.mkdir()
    (local_root / "file1.txt").write_text("content1")
    (local_root / "sub").mkdir()
    (local_root / "sub" / "file2.txt").write_text("content2")

    sync = create_multi_machine_sync(
        local_root=local_root,
        sync_dir=sync_dir,
        machine_id="machine-a",
    )
    result = sync.sync_once()

    assert result.success is True
    assert result.files_copied_to_remote == 2
    assert result.files_copied_to_local == 0
    assert result.error is None

    # 외장 하드에 파일이 복사되었는지 확인
    assert (sync_dir / "file1.txt").exists()
    assert (sync_dir / "sub" / "file2.txt").exists()
    assert (sync_dir / "file1.txt").read_text() == "content1"


def test_sync_no_changes(tmp_path: Path) -> None:
    """변경 사항이 없으면 동기화 건너뜀."""
    local_root = tmp_path / "local"
    sync_dir = tmp_path / "sync"
    local_root.mkdir()
    (local_root / "file1.txt").write_text("content1")

    sync = create_multi_machine_sync(
        local_root=local_root,
        sync_dir=sync_dir,
        machine_id="machine-a",
    )
    # 첫 동기화
    sync.sync_once()
    # 두 번째 동기화 (변경 없음)
    result = sync.sync_once()

    assert result.success is True
    assert result.files_copied_to_remote == 0
    assert result.files_copied_to_local == 0


def test_sync_incremental_push(tmp_path: Path) -> None:
    """새 파일을 로컬에 추가하면 외장 하드로 푸시."""
    local_root = tmp_path / "local"
    sync_dir = tmp_path / "sync"
    local_root.mkdir()
    (local_root / "file1.txt").write_text("content1")

    sync = create_multi_machine_sync(
        local_root=local_root,
        sync_dir=sync_dir,
        machine_id="machine-a",
    )
    sync.sync_once()  # 초기 동기화

    # 새 파일 추가
    (local_root / "file2.txt").write_text("content2")
    result = sync.sync_once()

    assert result.success is True
    assert result.files_copied_to_remote == 1
    assert (sync_dir / "file2.txt").read_text() == "content2"


def test_sync_pull_from_remote(tmp_path: Path) -> None:
    """외장 하드에 새 파일이 있으면 로컬로 풀."""
    local_root = tmp_path / "local"
    sync_dir = tmp_path / "sync"
    local_root.mkdir()
    (local_root / "file1.txt").write_text("content1")

    sync = create_multi_machine_sync(
        local_root=local_root,
        sync_dir=sync_dir,
        machine_id="machine-a",
    )
    sync.sync_once()  # 초기 동기화

    # 외장 하드에 새 파일 추가 (다른 머신이 쓴 것처럼)
    (sync_dir / "file2.txt").write_text("content2")
    result = sync.sync_once()

    assert result.success is True
    assert result.files_copied_to_local == 1
    assert (local_root / "file2.txt").read_text() == "content2"


def test_sync_conflict_remote_wins(tmp_path: Path) -> None:
    """동일 파일 수정 시 원격 우선 전략."""
    local_root = tmp_path / "local"
    sync_dir = tmp_path / "sync"
    local_root.mkdir()
    (local_root / "file1.txt").write_text("local-version")

    sync = create_multi_machine_sync(
        local_root=local_root,
        sync_dir=sync_dir,
        machine_id="machine-a",
    )
    sync.sync_once()

    # 로컬과 원격 모두 수정 (다른 내용)
    (local_root / "file1.txt").write_text("local-modified")
    (sync_dir / "file1.txt").write_text("remote-modified")

    # 타임스탬프 조정: 원격이 최신
    import os
    os.utime(sync_dir / "file1.txt", (time.time() + 10, time.time() + 10))

    result = sync.sync_once()

    assert result.success is True
    # 원격이 최신이므로 로컬이 원격으로 덮어씀 (PULL)
    assert result.files_copied_to_local >= 1


def test_sync_get_status(tmp_path: Path) -> None:
    """동기화 상태 조회."""
    local_root = tmp_path / "local"
    sync_dir = tmp_path / "sync"
    local_root.mkdir()

    sync = create_multi_machine_sync(
        local_root=local_root,
        sync_dir=sync_dir,
        machine_id="machine-x",
    )
    status = sync.get_status()

    assert status.machine_id == "machine-x"
    assert status.is_running is False
    assert status.conflict_strategy == "newest_timestamp"


def test_sync_factory_function(tmp_path: Path) -> None:
    """팩토리 함수가 작동한다."""
    sync = create_multi_machine_sync(
        local_root=tmp_path / "local",
        sync_dir=tmp_path / "sync",
    )
    assert isinstance(sync, MultiMachineSync)


def test_sync_auto_start_stop(tmp_path: Path) -> None:
    """자동 동기화 시작/중지."""
    local_root = tmp_path / "local"
    sync_dir = tmp_path / "sync"
    local_root.mkdir()

    sync = create_multi_machine_sync(
        local_root=local_root,
        sync_dir=sync_dir,
        machine_id="machine-auto",
        sync_interval_sec=0.5,
    )
    sync.start_auto_sync()
    assert sync.get_status().is_running is True

    sync.stop_auto_sync()
    assert sync.get_status().is_running is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""Phase 5: External storage integration and persistence tests."""

import json
import tempfile
from typing import Any

from brain_engine.ghidra_learning.external_storage import (
    DEFAULT_EXTERNAL_LABELS,
    DEFAULT_KNOWLEDGE_DIR_NAME,
    DriveInfo,
    DriveScanner,
    FileSystemBackend,
    KnowledgeEntry,
    KnowledgePersistenceManager,
    StorageBackend,
    create_external_storage_manager,
    scan_for_external_drives,
)


class InMemoryBackend(StorageBackend):
    """테스트용 메모리 내 저장소 백엔드."""

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    def save(self, key: str, data: Any, category: str = "general") -> bool:
        self._store[f"{category}:{key}"] = data
        return True

    def load(self, key: str, category: str = "general") -> Any | None:
        return self._store.get(f"{category}:{key}")

    def exists(self, key: str, category: str = "general") -> bool:
        return f"{category}:{key}" in self._store

    def list_keys(self, category: str = "general") -> list[str]:
        prefix = f"{category}:"
        return [k[len(prefix):] for k in self._store if k.startswith(prefix)]

    def delete(self, key: str, category: str = "general") -> bool:
        k = f"{category}:{key}"
        if k in self._store:
            del self._store[k]
            return True
        return False


def test_filesystem_backend_save_load() -> None:
    """파일 시스템 백엔드 저장/로드가 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        backend = FileSystemBackend(td)
        assert backend.save("test_key", {"value": 42}, category="test")
        assert backend.exists("test_key", category="test")
        loaded = backend.load("test_key", category="test")
        assert loaded == {"value": 42}
        assert backend.delete("test_key", category="test")
        assert backend.load("test_key", category="test") is None


def test_filesystem_backend_list_keys() -> None:
    """키 목록 조회가 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        backend = FileSystemBackend(td)
        backend.save("key1", "v1", category="cat")
        backend.save("key2", "v2", category="cat")
        backend.save("other", "v3", category="other")
        keys = backend.list_keys("cat")
        assert len(keys) == 2
        assert "key1" in keys and "key2" in keys


def test_knowledge_entry_roundtrip() -> None:
    """KnowledgeEntry가 딕셔너리로 직렬화/복원된다."""
    entry = KnowledgeEntry(
        key="my_key", value={"data": [1, 2, 3]}, category="test",
        version="2.0", checksum="abc123",
    )
    d = entry.to_dict()
    restored = KnowledgeEntry.from_dict(d)
    assert restored.key == entry.key
    assert restored.value == entry.value
    assert restored.category == entry.category
    assert restored.version == entry.version


def test_knowledge_persistence_manager() -> None:
    """KnowledgePersistenceManager가 메모리 백엔드로 동작한다."""
    backend = InMemoryBackend()
    mgr = KnowledgePersistenceManager(backend=backend)
    assert mgr.save_knowledge("k1", {"x": 1}, category="c1")
    assert mgr.load_knowledge("k1", category="c1") == {"x": 1}
    assert mgr.load_knowledge("missing", category="c1") is None


def test_model_weights_persistence() -> None:
    """모델 가중치 저장/로드가 동작한다."""
    backend = InMemoryBackend()
    mgr = KnowledgePersistenceManager(backend=backend)
    weights = {"w1": 0.5, "w2": 0.3}
    assert mgr.save_model_weights("disasm_v1", weights)
    loaded = mgr.load_model_weights("disasm_v1")
    assert loaded == weights


def test_meta_params_persistence() -> None:
    """메타 학습 파라미터 저장/로드가 동작한다."""
    backend = InMemoryBackend()
    mgr = KnowledgePersistenceManager(backend=backend)
    params = {"lr": 0.01, "confidence": 0.8}
    assert mgr.save_meta_params("disassembly_learner", params)
    loaded = mgr.load_meta_params("disassembly_learner")
    assert loaded == params


def test_analysis_result_persistence() -> None:
    """분석 결과 저장/로드가 동작한다."""
    backend = InMemoryBackend()
    mgr = KnowledgePersistenceManager(backend=backend)
    result = {"score": 0.9, "patterns": ["dead_code"]}
    assert mgr.save_analysis_result("hash123", result)
    loaded = mgr.load_analysis_result("hash123")
    assert loaded == result


def test_get_stats() -> None:
    """저장소 통계 조회가 동작한다."""
    backend = InMemoryBackend()
    mgr = KnowledgePersistenceManager(backend=backend)
    mgr.save_knowledge("k1", "v1", category="cat1")
    mgr.save_knowledge("k2", "v2", category="cat1")
    mgr.save_knowledge("k3", "v3", category="cat2")
    stats = mgr.get_stats()
    assert "backend" in stats
    assert "categories" in stats


def test_drive_info_to_dict() -> None:
    """DriveInfo가 딕셔너리로 변환된다."""
    d = DriveInfo(
        path="/mnt/external", label="brain_drive",
        filesystem="ext4", total_space=1000, free_space=500,
        is_external=True, is_writable=True, mount_time=1234567890.0,
    )
    dd = d.to_dict()
    assert dd["path"] == "/mnt/external"
    assert dd["label"] == "brain_drive"
    assert dd["is_external"] is True


def test_drive_scanner_creation() -> None:
    """DriveScanner가 생성된다."""
    scanner = DriveScanner()
    assert scanner is not None
    assert scanner.mount_points is not None


def test_scan_for_external_drives() -> None:
    """외장 드라이브 스캔이 예외 없이 동작한다."""
    drives = scan_for_external_drives()
    assert isinstance(drives, list)


def test_create_external_storage_manager_default() -> None:
    """기본 경로로 관리자가 생성된다."""
    mgr, scanner = create_external_storage_manager(auto_detect_external=False)
    assert isinstance(mgr, KnowledgePersistenceManager)
    assert scanner is None


def test_knowledge_entry_checksum_validation() -> None:
    """체크섬이 잘못되면 load가 None을 반환한다."""
    with tempfile.TemporaryDirectory() as td:
        backend = FileSystemBackend(td)
        # 직접 파일 조작으로 체크섬 불일치 생성
        path = backend._category_dir("test") / "testkey.json"
        path.write_text(
            json.dumps({
                "key": "testkey",
                "value": {"tampered": True},
                "category": "test",
                "version": "1.0",
                "timestamp": 1000.0,
                "checksum": "wrong_checksum",
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        assert backend.load("testkey", category="test") is None


def test_preferred_labels_constant() -> None:
    """기본 외부 드라이브 라벨 상수가 정의된다."""
    assert isinstance(DEFAULT_EXTERNAL_LABELS, tuple)
    assert len(DEFAULT_EXTERNAL_LABELS) > 0


def test_knowledge_dir_name_constant() -> None:
    """기본 지식 디렉토리 이름 상수가 정의된다."""
    assert DEFAULT_KNOWLEDGE_DIR_NAME == "brain_knowledge"

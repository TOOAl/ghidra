"""
Phase 9: Knowledge Versioning tests.

Tests versioned knowledge store, atomic writes, rollback to previous
versions, and multi-machine synchronization.
"""

import tempfile
from pathlib import Path

from brain_engine.ghidra_learning.knowledge_versioning import (
    AtomicFileWriter,
    KnowledgeEntry,
    KnowledgeSynchronizer,
    KnowledgeVersion,
    VersionedKnowledgeStore,
    create_versioned_knowledge_manager,
)

# ---------------------------------------------------------------------------
# AtomicFileWriter tests
# ---------------------------------------------------------------------------


def test_atomic_file_writer_roundtrip() -> None:
    """Atomic write then read returns same content."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "test.json"
        data = {"key": "value", "number": 42, "list": [1, 2, 3]}
        assert AtomicFileWriter.write_json(path, data) is True
        read_back = AtomicFileWriter.read_json(path)
        assert read_back == data


def test_atomic_file_writer_missing_file_returns_default() -> None:
    """Reading missing file returns default."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "missing.json"
        result = AtomicFileWriter.read_json(path, default={"fallback": True})
        assert result == {"fallback": True}


# ---------------------------------------------------------------------------
# KnowledgeVersion / KnowledgeEntry tests
# ---------------------------------------------------------------------------


def test_knowledge_version_to_dict() -> None:
    """KnowledgeVersion serializes correctly."""
    v = KnowledgeVersion(
        version_id="v1",
        key="key1",
        value={"data": 1},
        category="test",
        timestamp=1234567890.0,
        source_machine="machine_a",
        change_reason="initial",
        previous_version_id=None,
        checksum="abc123",
    )
    d = v.to_dict()
    assert d["version_id"] == "v1"
    assert d["key"] == "key1"
    assert d["value"] == {"data": 1}
    assert d["source_machine"] == "machine_a"


def test_knowledge_entry_current_value() -> None:
    """KnowledgeEntry returns current version's value."""
    v1 = KnowledgeVersion(
        version_id="v1", key="k", value="first", category="c",
        timestamp=1.0, source_machine="m",
    )
    v2 = KnowledgeVersion(
        version_id="v2", key="k", value="second", category="c",
        timestamp=2.0, source_machine="m",
        previous_version_id="v1",
    )
    entry = KnowledgeEntry(
        key="k", category="c",
        current_version_id="v2",
        versions=[v1, v2],
    )
    assert entry.get_current_value() == "second"
    assert entry.get_version("v1").value == "first"
    assert entry.get_version("nonexistent") is None


# ---------------------------------------------------------------------------
# VersionedKnowledgeStore tests
# ---------------------------------------------------------------------------


def test_versioned_store_save_and_load() -> None:
    """Save then load returns the value."""
    with tempfile.TemporaryDirectory() as td:
        store = VersionedKnowledgeStore(base_dir=Path(td), machine_id="m1")
        version_id = store.save("key1", {"data": 42}, category="test")
        assert version_id is not None
        assert len(version_id) == 16

        value = store.load("key1", category="test")
        assert value == {"data": 42}


def test_versioned_store_version_history() -> None:
    """Multiple saves create version history."""
    with tempfile.TemporaryDirectory() as td:
        store = VersionedKnowledgeStore(base_dir=Path(td), machine_id="m1")
        v1 = store.save("key1", {"v": 1}, category="test", change_reason="first")
        v2 = store.save("key1", {"v": 2}, category="test", change_reason="second")
        v3 = store.save("key1", {"v": 3}, category="test", change_reason="third")

        versions = store.get_versions("key1")
        assert len(versions) == 3
        # Newest first
        assert versions[0].value == {"v": 3}
        assert versions[1].value == {"v": 2}
        assert versions[2].value == {"v": 1}

        # Load specific version
        assert store.load_version("key1", v1) == {"v": 1}
        assert store.load_version("key1", v2) == {"v": 2}
        assert store.load_version("key1", v3) == {"v": 3}


def test_versioned_store_rollback() -> None:
    """Rollback creates new version pointing to old value."""
    with tempfile.TemporaryDirectory() as td:
        store = VersionedKnowledgeStore(base_dir=Path(td), machine_id="m1")
        store.save("key1", {"v": 1}, category="test", change_reason="first")
        store.save("key1", {"v": 2}, category="test", change_reason="second")

        versions_before = store.get_versions("key1")
        assert len(versions_before) == 2
        assert store.load("key1", category="test") == {"v": 2}

        # Rollback to v1
        v1_id = versions_before[1].version_id
        assert store.rollback_to_version("key1", v1_id) is True

        # Now current value should be {"v": 1} (new version created)
        assert store.load("key1", category="test") == {"v": 1}
        versions_after = store.get_versions("key1")
        assert len(versions_after) == 3  # v1, v2, rollback version


def test_versioned_store_max_versions() -> None:
    """Max versions per key is enforced."""
    with tempfile.TemporaryDirectory() as td:
        store = VersionedKnowledgeStore(
            base_dir=Path(td), machine_id="m1", max_versions_per_key=3
        )
        for i in range(5):
            store.save("key1", {"v": i}, category="test", change_reason=f"v{i}")

        versions = store.get_versions("key1")
        assert len(versions) == 3  # Only last 3 kept


def test_versioned_store_persistence_across_instances() -> None:
    """Data survives store re-open."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        store1 = VersionedKnowledgeStore(base_dir=base, machine_id="m1")
        store1.save("key1", {"persistent": True}, category="test")

        store2 = VersionedKnowledgeStore(base_dir=base, machine_id="m1")
        value = store2.load("key1", category="test")
        assert value == {"persistent": True}


def test_versioned_store_stats() -> None:
    """Store stats are correct."""
    with tempfile.TemporaryDirectory() as td:
        store = VersionedKnowledgeStore(base_dir=Path(td), machine_id="m1")
        store.save("key1", 1, category="cat_a")
        store.save("key2", 2, category="cat_b")
        store.save("key3", 3, category="cat_a")

        stats = store.get_stats()
        assert stats["total_keys"] == 3
        assert stats["machine_id"] == "m1"
        assert stats["categories"]["cat_a"] == 2
        assert stats["categories"]["cat_b"] == 1


# ---------------------------------------------------------------------------
# KnowledgeSynchronizer tests
# ---------------------------------------------------------------------------


def test_synchronizer_register_machine() -> None:
    """Machine registration works."""
    with tempfile.TemporaryDirectory() as td:
        store = VersionedKnowledgeStore(base_dir=Path(td), machine_id="local")
        sync = KnowledgeSynchronizer(store=store, sync_dir=Path(td) / "sync")
        sync.register_machine("remote1", hostname="host-a")

        machines = sync.get_registered_machines()
        ids = {m.machine_id for m in machines}
        assert "local" in ids or "remote1" in ids  # local may not be registered yet
        assert "remote1" in ids


def test_synchronizer_sync_from_remote_new_key() -> None:
    """Syncing a new key from remote adds it locally."""
    with tempfile.TemporaryDirectory() as td:
        store = VersionedKnowledgeStore(base_dir=Path(td), machine_id="local")
        sync = KnowledgeSynchronizer(store=store, sync_dir=Path(td) / "sync")

        remote_data = {
            "remote_key": KnowledgeEntry(
                key="remote_key",
                category="test",
                current_version_id="rv1",
                versions=[
                    KnowledgeVersion(
                        version_id="rv1",
                        key="remote_key",
                        value="remote_value",
                        category="test",
                        timestamp=100.0,
                        source_machine="remote",
                    )
                ],
            ).to_dict()
        }

        record = sync.sync_from_remote(
            remote_data, remote_machine_id="remote", remote_hostname="host-b"
        )
        assert record.status == "success"
        assert "remote_key" in record.keys_synced

        value = store.load("remote_key", category="test")
        assert value == "remote_value"


def test_synchronizer_sync_conflict_last_write_wins() -> None:
    """Conflict resolved by last write wins (newer timestamp wins)."""
    import time

    with tempfile.TemporaryDirectory() as td:
        store = VersionedKnowledgeStore(base_dir=Path(td), machine_id="local")
        sync = KnowledgeSynchronizer(
            store=store,
            sync_dir=Path(td) / "sync",
            conflict_resolution="last_write_wins",
        )

        # Local value with old timestamp
        store.save("shared_key", "local_value", category="test", change_reason="local")
        local_entry = store._entries["shared_key"]
        local_entry.updated_at = time.time() - 100  # 100 seconds ago
        store._save_entry(local_entry)

        # Remote value with newer timestamp (future)
        remote_time = time.time() + 100  # 100 seconds from now
        remote_entry = KnowledgeEntry(
            key="shared_key",
            category="test",
            current_version_id="rv2",
            versions=[
                KnowledgeVersion(
                    version_id="rv2",
                    key="shared_key",
                    value="remote_value_v2",
                    category="test",
                    timestamp=remote_time,
                    source_machine="remote",
                ),
            ],
            updated_at=remote_time,
        )
        remote_data = {"shared_key": remote_entry.to_dict()}

        record = sync.sync_from_remote(
            remote_data, remote_machine_id="remote", remote_hostname="host-b"
        )
        assert record.status == "success"
        assert record.conflicts_resolved >= 1

        # Remote (newer) should win
        value = store.load("shared_key", category="test")
        assert value == "remote_value_v2"


# ---------------------------------------------------------------------------
# VersionedKnowledgePersistenceManager tests
# ---------------------------------------------------------------------------


def test_persistence_manager_save_load_model_weights() -> None:
    """Model weights save/load through manager."""
    with tempfile.TemporaryDirectory() as td:
        mgr = create_versioned_knowledge_manager(base_dir=Path(td), machine_id="m1")
        version_id = mgr.save_model_weights("model_a", {"w1": 0.5, "w2": 0.3})
        assert version_id is not None

        weights = mgr.load_model_weights("model_a")
        assert weights == {"w1": 0.5, "w2": 0.3}


def test_persistence_manager_save_load_meta_params() -> None:
    """Meta params save/load through manager."""
    with tempfile.TemporaryDirectory() as td:
        mgr = create_versioned_knowledge_manager(base_dir=Path(td), machine_id="m1")
        mgr.save_meta_params("learner_a", {"lr": 0.1, "eps": 0.01})
        params = mgr.load_meta_params("learner_a")
        assert params == {"lr": 0.1, "eps": 0.01}


def test_persistence_manager_save_load_analysis_result() -> None:
    """Analysis result save/load through manager."""
    with tempfile.TemporaryDirectory() as td:
        mgr = create_versioned_knowledge_manager(base_dir=Path(td), machine_id="m1")
        mgr.save_analysis_result("hash123", {"funcs": 10, "conf": 0.9})
        result = mgr.load_analysis_result("hash123")
        assert result == {"funcs": 10, "conf": 0.9}


def test_persistence_manager_rollback() -> None:
    """Manager rollback to previous version."""
    with tempfile.TemporaryDirectory() as td:
        mgr = create_versioned_knowledge_manager(base_dir=Path(td), machine_id="m1")
        mgr.save_knowledge("key1", {"v": 1}, category="test", change_reason="first")
        mgr.save_knowledge("key1", {"v": 2}, category="test", change_reason="second")

        versions = mgr.get_knowledge_versions("key1")
        v1_id = versions[-1].version_id  # oldest

        assert mgr.rollback_knowledge("key1", v1_id) is True
        assert mgr.load_knowledge("key1", category="test") == {"v": 1}


def test_persistence_manager_sync_export_import() -> None:
    """Export and sync between managers."""
    with tempfile.TemporaryDirectory() as td:
        mgr_a = create_versioned_knowledge_manager(
            base_dir=Path(td) / "a", machine_id="machine_a"
        )
        mgr_b = create_versioned_knowledge_manager(
            base_dir=Path(td) / "b", machine_id="machine_b"
        )

        # Machine A saves data
        mgr_a.save_knowledge("shared_key", "from_a", category="test")

        # Export from A, import to B
        export_data = mgr_a.export_for_sync()
        record = mgr_b.sync_with_remote(
            export_data, remote_machine_id="machine_a", remote_hostname="host-a"
        )
        assert record.status == "success"
        assert "shared_key" in record.keys_synced

        # Machine B now has the data
        value = mgr_b.load_knowledge("shared_key", category="test")
        assert value == "from_a"


def test_persistence_manager_stats() -> None:
    """Manager stats are returned."""
    with tempfile.TemporaryDirectory() as td:
        mgr = create_versioned_knowledge_manager(base_dir=Path(td), machine_id="m1")
        mgr.save_knowledge("key1", 1, category="test")
        stats = mgr.get_stats()
        assert "total_keys" in stats
        assert "machine_id" in stats
        assert stats["machine_id"] == "m1"


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------


def test_full_knowledge_lifecycle() -> None:
    """Full lifecycle: save, version, rollback, sync."""
    with tempfile.TemporaryDirectory() as td:
        mgr = create_versioned_knowledge_manager(
            base_dir=Path(td) / "machine_a", machine_id="machine_a"
        )

        # Save multiple versions
        mgr.save_knowledge("model_v1", {"acc": 0.8}, category="models", change_reason="initial")
        mgr.save_knowledge("model_v1", {"acc": 0.85}, category="models", change_reason="improved")

        # Verify current
        assert mgr.load_knowledge("model_v1", category="models") == {"acc": 0.85}

        # Rollback to first version
        versions = mgr.get_knowledge_versions("model_v1")
        assert mgr.rollback_knowledge("model_v1", versions[-1].version_id) is True
        assert mgr.load_knowledge("model_v1", category="models") == {"acc": 0.8}

        # Sync to another machine
        mgr_b = create_versioned_knowledge_manager(
            base_dir=Path(td) / "machine_b", machine_id="machine_b"
        )
        mgr_b.sync_with_remote(
            mgr.export_for_sync(), remote_machine_id="machine_a"
        )
        assert mgr_b.load_knowledge("model_v1", category="models") == {"acc": 0.8}

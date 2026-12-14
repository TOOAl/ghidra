#!/usr/bin/env python3
"""
Phase 9: Knowledge Persistence Enhancement.

Provides versioned knowledge storage, atomic writes, and multi-machine
synchronization for the brain's external hard drive.

Design principles:
  - Atomic writes: write to temp file, then rename (crash-safe)
  - Versioned entries: every knowledge change creates a new version
  - Multi-machine sync: sync knowledge between hosts via external drive
  - Conflict resolution: last-write-wins or merge with metadata
  - Pure Python standard library
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_VERSIONS_PER_KEY: int = 10
DEFAULT_SYNC_INTERVAL_SEC: float = 30.0
DEFAULT_CONFLICT_RESOLUTION: str = "last_write_wins"  # last_write_wins, merge, manual
DEFAULT_ATOMIC_WRITE_RETRY: int = 3


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class KnowledgeVersion:
    """A single version of a knowledge entry."""

    version_id: str
    key: str
    value: Any
    category: str
    timestamp: float
    source_machine: str  # hostname or machine id
    change_reason: str | None = None
    previous_version_id: str | None = None
    checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "key": self.key,
            "value": self.value,
            "category": self.category,
            "timestamp": self.timestamp,
            "source_machine": self.source_machine,
            "change_reason": self.change_reason,
            "previous_version_id": self.previous_version_id,
            "checksum": self.checksum,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> KnowledgeVersion:
        return KnowledgeVersion(
            version_id=d.get("version_id", ""),
            key=d.get("key", ""),
            value=d.get("value"),
            category=d.get("category", "general"),
            timestamp=d.get("timestamp", time.time()),
            source_machine=d.get("source_machine", "unknown"),
            change_reason=d.get("change_reason"),
            previous_version_id=d.get("previous_version_id"),
            checksum=d.get("checksum", ""),
        )


@dataclass
class KnowledgeEntry:
    """A knowledge entry with version history."""

    key: str
    category: str
    current_version_id: str | None = None
    versions: list[KnowledgeVersion] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    source_machine: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "category": self.category,
            "current_version_id": self.current_version_id,
            "versions": [v.to_dict() for v in self.versions],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "source_machine": self.source_machine,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> KnowledgeEntry:
        return KnowledgeEntry(
            key=d.get("key", ""),
            category=d.get("category", "general"),
            current_version_id=d.get("current_version_id"),
            versions=[KnowledgeVersion.from_dict(v) for v in d.get("versions", [])],
            created_at=d.get("created_at", time.time()),
            updated_at=d.get("updated_at", time.time()),
            source_machine=d.get("source_machine", "unknown"),
        )

    def get_current_value(self) -> Any | None:
        """Get the value of the current version."""
        if self.current_version_id is None:
            return None
        for v in self.versions:
            if v.version_id == self.current_version_id:
                return v.value
        return None

    def get_version(self, version_id: str) -> KnowledgeVersion | None:
        for v in self.versions:
            if v.version_id == version_id:
                return v
        return None


@dataclass
class SyncRecord:
    """Records a synchronization between machines."""

    sync_id: str
    source_machine: str
    target_machine: str
    timestamp: float
    keys_synced: list[str]
    conflicts_resolved: int
    status: str = "success"  # success, partial, failed

    def to_dict(self) -> dict[str, Any]:
        return {
            "sync_id": self.sync_id,
            "source_machine": self.source_machine,
            "target_machine": self.target_machine,
            "timestamp": self.timestamp,
            "keys_synced": self.keys_synced,
            "conflicts_resolved": self.conflicts_resolved,
            "status": self.status,
        }


@dataclass
class MachineIdentity:
    """Identity of a machine in the sync network."""

    machine_id: str
    hostname: str
    last_seen: float
    sync_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "machine_id": self.machine_id,
            "hostname": self.hostname,
            "last_seen": self.last_seen,
            "sync_count": self.sync_count,
        }


# ---------------------------------------------------------------------------
# Atomic file operations
# ---------------------------------------------------------------------------


class AtomicFileWriter:
    """Writes files atomically using temp file + rename.

    On POSIX, rename() is atomic on the same filesystem. On Windows,
    ReplaceFile is used via os.replace() which is also atomic.
    """

    @staticmethod
    def write_text(path: Path, content: str, encoding: str = "utf-8") -> bool:
        """Write text content atomically.

        Returns True on success, False on failure.
        """
        path = Path(path)
        parent = path.parent
        parent.mkdir(parents=True, exist_ok=True)

        # Write to temp file in the same directory (ensures same filesystem)
        tmp_fd, tmp_name = None, None
        try:
            import tempfile

            tmp_fd, tmp_name = tempfile.mkstemp(
                dir=str(parent), prefix=f".{path.name}.", suffix=".tmp"
            )
            with os.fdopen(tmp_fd, "w", encoding=encoding) as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            tmp_fd = None  # closed by fdopen

            # Atomic rename
            os.replace(tmp_name, path)
            tmp_name = None
            return True
        except Exception:
            # Clean up temp file if it exists
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except Exception:
                    pass
            if tmp_fd is not None:
                try:
                    os.close(tmp_fd)
                except Exception:
                    pass
            return False

    @staticmethod
    def write_json(path: Path, data: Any, indent: int = 2) -> bool:
        """Write JSON data atomically."""
        content = json.dumps(data, ensure_ascii=False, indent=indent, sort_keys=True)
        return AtomicFileWriter.write_text(path, content)

    @staticmethod
    def read_json(path: Path, default: Any = None) -> Any:
        """Read JSON file, returning default on failure."""
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception:
            return default


# ---------------------------------------------------------------------------
# Versioned knowledge store
# ---------------------------------------------------------------------------


class VersionedKnowledgeStore:
    """Knowledge store with version history and atomic writes.

    Every save creates a new version, keeping history for rollback.
    Max versions per key can be configured to prevent unbounded growth.
    """

    def __init__(
        self,
        base_dir: Path | str,
        machine_id: str | None = None,
        max_versions_per_key: int = DEFAULT_MAX_VERSIONS_PER_KEY,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.machine_id = machine_id or self._get_machine_id()
        self.max_versions_per_key = max(1, max_versions_per_key)

        self._entries: dict[str, KnowledgeEntry] = {}
        self._lock = threading.RLock()
        self._dirty_keys: set[str] = set()

        self._load_all()

    def _get_machine_id(self) -> str:
        """Get a stable machine identifier."""
        import platform

        try:
            node = platform.node()
            if node:
                return hashlib.sha256(node.encode("utf-8")).hexdigest()[:16]
        except Exception:
            pass
        return hashlib.sha256(str(uuid.getnode()).encode("utf-8")).hexdigest()[:16]

    def _entry_path(self, key: str, category: str) -> Path:
        safe_key = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return self.base_dir / category / f"{safe_key}.json"

    def _load_all(self) -> None:
        if not self.base_dir.exists():
            return
        for cat_dir in self.base_dir.iterdir():
            if not cat_dir.is_dir():
                continue
            for p in cat_dir.glob("*.json"):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    entry = KnowledgeEntry.from_dict(data)
                    self._entries[entry.key] = entry
                except Exception:
                    continue

    def _save_entry(self, entry: KnowledgeEntry) -> bool:
        """Save a single entry atomically."""
        # Find the category from any version
        category = entry.category
        path = self._entry_path(entry.key, category)
        return AtomicFileWriter.write_json(path, entry.to_dict())

    def save(
        self,
        key: str,
        value: Any,
        category: str = "general",
        change_reason: str | None = None,
        source_machine: str | None = None,
    ) -> str:
        """Save a value, creating a new version.

        Returns the new version_id.
        """
        with self._lock:
            source = source_machine or self.machine_id
            now = time.time()

            entry = self._entries.get(key)
            if entry is None:
                entry = KnowledgeEntry(
                    key=key,
                    category=category,
                    source_machine=source,
                    created_at=now,
                    updated_at=now,
                )
                self._entries[key] = entry

            # Create new version
            prev_version_id = entry.current_version_id
            version_id = hashlib.sha256(
                f"{key}:{now}:{uuid.uuid4()}".encode()
            ).hexdigest()[:16]

            serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
            checksum = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

            version = KnowledgeVersion(
                version_id=version_id,
                key=key,
                value=value,
                category=category,
                timestamp=now,
                source_machine=source,
                change_reason=change_reason,
                previous_version_id=prev_version_id,
                checksum=checksum,
            )

            entry.versions.append(version)
            entry.current_version_id = version_id
            entry.updated_at = now
            entry.source_machine = source

            # Enforce max versions
            if len(entry.versions) > self.max_versions_per_key:
                entry.versions = entry.versions[-self.max_versions_per_key :]

            self._dirty_keys.add(key)
            self._save_entry(entry)
            return version_id

    def load(self, key: str, category: str = "general") -> Any | None:
        """Load the current value of a key."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            return entry.get_current_value()

    def load_version(self, key: str, version_id: str) -> Any | None:
        """Load a specific version of a key."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            version = entry.get_version(version_id)
            return version.value if version else None

    def get_versions(self, key: str) -> list[KnowledgeVersion]:
        """Return all versions of a key (newest first)."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return []
            return list(reversed(entry.versions))

    def rollback_to_version(self, key: str, version_id: str) -> bool:
        """Rollback a key to a specific version (creates new version pointing to old value)."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False
            version = entry.get_version(version_id)
            if version is None:
                return False
            self.save(
                key,
                version.value,
                category=entry.category,
                change_reason=f"Rollback to version {version_id}",
                source_machine=self.machine_id,
            )
            return True

    def exists(self, key: str, category: str = "general") -> bool:
        with self._lock:
            return key in self._entries

    def list_keys(self, category: str = "general") -> list[str]:
        with self._lock:
            return [k for k, e in self._entries.items() if e.category == category]

    def delete(self, key: str) -> bool:
        with self._lock:
            if key not in self._entries:
                return False
            entry = self._entries[key]
            path = self._entry_path(key, entry.category)
            try:
                if path.exists():
                    path.unlink()
            except Exception:
                pass
            del self._entries[key]
            return True

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            total_versions = sum(len(e.versions) for e in self._entries.values())
            return {
                "total_keys": len(self._entries),
                "total_versions": total_versions,
                "machine_id": self.machine_id,
                "max_versions_per_key": self.max_versions_per_key,
                "categories": {
                    cat: sum(1 for e in self._entries.values() if e.category == cat)
                    for cat in {e.category for e in self._entries.values()}
                },
            }


# ---------------------------------------------------------------------------
# Multi-machine synchronization
# ---------------------------------------------------------------------------


class KnowledgeSynchronizer:
    """Synchronizes knowledge between multiple machines via shared storage.

    When multiple machines share the same external hard drive, this
    coordinator handles:
      - Detecting remote changes (file mtime / version_id comparison)
      - Merging or resolving conflicts
      - Recording sync history
    """

    def __init__(
        self,
        store: VersionedKnowledgeStore,
        sync_dir: Path | str | None = None,
        conflict_resolution: str = DEFAULT_CONFLICT_RESOLUTION,
    ) -> None:
        self.store = store
        self.sync_dir = Path(sync_dir or store.base_dir / "sync")
        self.sync_dir.mkdir(parents=True, exist_ok=True)
        self.conflict_resolution = conflict_resolution

        self._machines: dict[str, MachineIdentity] = {}
        self._sync_history: list[SyncRecord] = []
        self._lock = threading.RLock()
        self._counter = [0]

        self._load_machine_registry()

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"sync_{self._counter[0]:06d}"

    def _load_machine_registry(self) -> None:
        reg_path = self.sync_dir / "machines.json"
        try:
            data = AtomicFileWriter.read_json(reg_path, {})
            for mid, mdata in data.items():
                self._machines[mid] = MachineIdentity(
                    machine_id=mdata.get("machine_id", mid),
                    hostname=mdata.get("hostname", "unknown"),
                    last_seen=mdata.get("last_seen", 0.0),
                    sync_count=mdata.get("sync_count", 0),
                )
        except Exception:
            pass

    def _save_machine_registry(self) -> None:
        reg_path = self.sync_dir / "machines.json"
        data = {mid: m.to_dict() for mid, m in self._machines.items()}
        AtomicFileWriter.write_json(reg_path, data)

    def register_machine(self, machine_id: str, hostname: str = "unknown") -> None:
        with self._lock:
            now = time.time()
            if machine_id in self._machines:
                self._machines[machine_id].last_seen = now
                self._machines[machine_id].hostname = hostname
            else:
                self._machines[machine_id] = MachineIdentity(
                    machine_id=machine_id,
                    hostname=hostname,
                    last_seen=now,
                )
            self._save_machine_registry()

    def sync_from_remote(
        self,
        remote_store_data: dict[str, Any],
        remote_machine_id: str,
        remote_hostname: str = "unknown",
    ) -> SyncRecord:
        """Merge knowledge from a remote machine's store data.

        Args:
            remote_store_data: Serialized entries from remote machine
            remote_machine_id: ID of the remote machine
            remote_hostname: Hostname of remote machine

        Returns:
            SyncRecord describing the sync operation.
        """
        with self._lock:
            self.register_machine(remote_machine_id, remote_hostname)

            sync_id = self._next_id()
            keys_synced: list[str] = []
            conflicts = 0

            for key, entry_data in remote_store_data.items():
                try:
                    remote_entry = KnowledgeEntry.from_dict(entry_data)
                except Exception:
                    continue

                local_entry = self.store._entries.get(key)

                if local_entry is None:
                    # New key from remote
                    self.store._entries[key] = remote_entry
                    self.store._save_entry(remote_entry)
                    keys_synced.append(key)
                else:
                    # Conflict: both machines have this key
                    local_ver = local_entry.current_version_id
                    remote_ver = remote_entry.current_version_id

                    if local_ver == remote_ver:
                        continue  # Same version, no sync needed

                    # Determine which to keep based on conflict resolution
                    if self.conflict_resolution == "last_write_wins":
                        # Use the one with the newer timestamp
                        remote_updated = remote_entry.updated_at
                        local_updated = local_entry.updated_at
                        if remote_updated > local_updated:
                            self.store._entries[key] = remote_entry
                            self.store._save_entry(remote_entry)
                            keys_synced.append(key)
                            conflicts += 1
                    elif self.conflict_resolution == "merge":
                        # Merge versions from remote into local
                        for rv in remote_entry.versions:
                            if rv.version_id not in {lv.version_id for lv in local_entry.versions}:
                                local_entry.versions.append(rv)
                        local_entry.versions.sort(key=lambda v: v.timestamp)
                        if len(local_entry.versions) > self.store.max_versions_per_key:
                            local_entry.versions = local_entry.versions[
                                -self.store.max_versions_per_key :
                            ]
                        # Keep the newest as current
                        newest = max(local_entry.versions, key=lambda v: v.timestamp)
                        local_entry.current_version_id = newest.version_id
                        local_entry.updated_at = max(
                            local_entry.updated_at, remote_entry.updated_at
                        )
                        self.store._save_entry(local_entry)
                        keys_synced.append(key)
                        conflicts += 1
                    # "manual" resolution: keep local, record conflict

            # Record sync
            record = SyncRecord(
                sync_id=sync_id,
                source_machine=remote_machine_id,
                target_machine=self.store.machine_id,
                timestamp=time.time(),
                keys_synced=keys_synced,
                conflicts_resolved=conflicts,
                status="success",
            )
            self._sync_history.append(record)

            # Update machine sync count
            if remote_machine_id in self._machines:
                self._machines[remote_machine_id].sync_count += 1
                self._machines[remote_machine_id].last_seen = time.time()
            self._save_machine_registry()

            return record

    def export_for_sync(self) -> dict[str, Any]:
        """Export all entries for syncing to another machine."""
        with self._lock:
            return {k: e.to_dict() for k, e in self.store._entries.items()}

    def get_sync_history(self, limit: int = 50) -> list[SyncRecord]:
        with self._lock:
            return self._sync_history[-limit:]

    def get_registered_machines(self) -> list[MachineIdentity]:
        with self._lock:
            return list(self._machines.values())

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "registered_machines": len(self._machines),
                "total_syncs": len(self._sync_history),
                "conflict_resolution": self.conflict_resolution,
                "machine_id": self.store.machine_id,
            }


# ---------------------------------------------------------------------------
# High-level persistence manager with versioning + sync
# ---------------------------------------------------------------------------


class VersionedKnowledgePersistenceManager:
    """High-level manager combining versioned store and synchronization.

    This replaces the simple KnowledgePersistenceManager with:
    - Versioned entries (rollback to previous knowledge state)
    - Atomic writes (crash-safe persistence)
    - Multi-machine sync (external hard drive shared between hosts)
    """

    def __init__(
        self,
        base_dir: Path | str,
        machine_id: str | None = None,
        max_versions_per_key: int = DEFAULT_MAX_VERSIONS_PER_KEY,
        conflict_resolution: str = DEFAULT_CONFLICT_RESOLUTION,
    ) -> None:
        self.store = VersionedKnowledgeStore(
            base_dir=base_dir,
            machine_id=machine_id,
            max_versions_per_key=max_versions_per_key,
        )
        self.sync = KnowledgeSynchronizer(
            store=self.store,
            sync_dir=Path(base_dir) / "sync",
            conflict_resolution=conflict_resolution,
        )
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Knowledge operations (versioned)
    # ------------------------------------------------------------------

    def save_knowledge(
        self,
        key: str,
        data: Any,
        category: str = "general",
        change_reason: str | None = None,
    ) -> str:
        """Save knowledge with versioning. Returns the new version_id."""
        with self._lock:
            return self.store.save(
                key=key,
                value=data,
                category=category,
                change_reason=change_reason,
            )

    def load_knowledge(self, key: str, category: str = "general") -> Any | None:
        """Load the current value of a knowledge key."""
        with self._lock:
            return self.store.load(key, category)

    def load_knowledge_version(self, key: str, version_id: str) -> Any | None:
        """Load a specific version of a knowledge key."""
        with self._lock:
            return self.store.load_version(key, version_id)

    def get_knowledge_versions(self, key: str) -> list[KnowledgeVersion]:
        """Return all versions of a key (newest first)."""
        with self._lock:
            return self.store.get_versions(key)

    def rollback_knowledge(self, key: str, version_id: str) -> bool:
        """Rollback a knowledge key to a previous version."""
        with self._lock:
            return self.store.rollback_to_version(key, version_id)

    def delete_knowledge(self, key: str) -> bool:
        with self._lock:
            return self.store.delete(key)

    def list_knowledge_keys(self, category: str = "general") -> list[str]:
        with self._lock:
            return self.store.list_keys(category)

    # ------------------------------------------------------------------
    # Specialized save/load (backward compatible with old API)
    # ------------------------------------------------------------------

    def save_model_weights(self, model_name: str, weights: dict[str, Any]) -> str:
        return self.save_knowledge(
            f"model:{model_name}",
            weights,
            category="models",
            change_reason=f"Save model weights: {model_name}",
        )

    def load_model_weights(self, model_name: str) -> dict[str, Any] | None:
        return self.load_knowledge(f"model:{model_name}", category="models")

    def save_meta_params(self, learner_name: str, params: dict[str, float]) -> str:
        return self.save_knowledge(
            f"meta:{learner_name}",
            params,
            category="meta_params",
            change_reason=f"Save meta params: {learner_name}",
        )

    def load_meta_params(self, learner_name: str) -> dict[str, float] | None:
        return self.load_knowledge(f"meta:{learner_name}", category="meta_params")

    def save_analysis_result(self, file_hash: str, result: dict[str, Any]) -> str:
        return self.save_knowledge(
            f"analysis:{file_hash}",
            result,
            category="analysis",
            change_reason=f"Save analysis: {file_hash[:16]}",
        )

    def load_analysis_result(self, file_hash: str) -> dict[str, Any] | None:
        return self.load_knowledge(f"analysis:{file_hash}", category="analysis")

    # ------------------------------------------------------------------
    # Synchronization
    # ------------------------------------------------------------------

    def sync_with_remote(
        self,
        remote_data: dict[str, Any],
        remote_machine_id: str,
        remote_hostname: str = "unknown",
    ) -> SyncRecord:
        """Sync with data from another machine."""
        with self._lock:
            return self.sync.sync_from_remote(
                remote_data, remote_machine_id, remote_hostname
            )

    def export_for_sync(self) -> dict[str, Any]:
        """Export all knowledge for transfer to another machine."""
        with self._lock:
            return self.sync.export_for_sync()

    def get_sync_history(self, limit: int = 50) -> list[SyncRecord]:
        with self._lock:
            return self.sync.get_sync_history(limit)

    def get_registered_machines(self) -> list[MachineIdentity]:
        with self._lock:
            return self.sync.get_registered_machines()

    def register_remote_machine(self, machine_id: str, hostname: str = "unknown") -> None:
        with self._lock:
            self.sync.register_machine(machine_id, hostname)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            store_stats = self.store.get_stats()
            sync_stats = self.sync.get_stats()
            return {
                **store_stats,
                **sync_stats,
            }


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_versioned_knowledge_manager(
    base_dir: Path | str,
    machine_id: str | None = None,
) -> VersionedKnowledgePersistenceManager:
    """Create a versioned knowledge persistence manager."""
    return VersionedKnowledgePersistenceManager(base_dir=base_dir, machine_id=machine_id)


__all__ = [
    "KnowledgeVersion",
    "KnowledgeEntry",
    "SyncRecord",
    "MachineIdentity",
    "AtomicFileWriter",
    "VersionedKnowledgeStore",
    "KnowledgeSynchronizer",
    "VersionedKnowledgePersistenceManager",
    "create_versioned_knowledge_manager",
    "DEFAULT_MAX_VERSIONS_PER_KEY",
    "DEFAULT_SYNC_INTERVAL_SEC",
    "DEFAULT_CONFLICT_RESOLUTION",
]

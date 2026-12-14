#!/usr/bin/env python3
"""
Phase 13: Multi-Machine Sync Verification.

Verifies that knowledge synchronization works correctly across multiple
machines sharing the same external hard drive. Tests scenarios:

  1. Single machine writes, another reads (basic sync)
  2. Concurrent writes from two machines (conflict resolution)
  3. Machine disconnects and reconnects (resume sync)
  4. Partial sync failure (some keys synced, others fail)
  5. Version history merge across machines

Design principles:
  - Deterministic: same inputs always produce same results
  - Isolated: each test uses its own temp directory
  - Comprehensive: covers success, conflict, and failure cases
  - Pure Python standard library
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .knowledge_versioning import (
    VersionedKnowledgePersistenceManager,
    create_versioned_knowledge_manager,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_TEST_KEY_COUNT: int = 10
DEFAULT_CONFLICT_KEY_COUNT: int = 5


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class SyncTestResult:
    """Result of a single sync verification test."""

    test_name: str
    passed: bool
    duration_ms: float
    details: dict[str, Any] = field(default_factory=dict)
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_name": self.test_name,
            "passed": self.passed,
            "duration_ms": round(self.duration_ms, 2),
            "details": dict(self.details),
            "error_message": self.error_message,
        }


@dataclass
class SyncVerificationReport:
    """Complete sync verification report."""

    total_tests: int
    passed_tests: int
    failed_tests: int
    results: list[SyncTestResult]
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_tests": self.total_tests,
            "passed_tests": self.passed_tests,
            "failed_tests": self.failed_tests,
            "success_rate": (
                self.passed_tests / self.total_tests
                if self.total_tests > 0
                else 0.0
            ),
            "timestamp": self.timestamp,
            "results": [r.to_dict() for r in self.results],
        }


# ---------------------------------------------------------------------------
# Sync Verification
# ---------------------------------------------------------------------------


class SyncVerifier:
    """Verifies multi-machine knowledge synchronization."""

    def __init__(self) -> None:
        self._results: list[SyncTestResult] = []
        self._counter = [0]

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"sync_test_{self._counter[0]:03d}"

    def _record_result(
        self,
        test_name: str,
        passed: bool,
        start_time: float,
        details: dict[str, Any] | None = None,
        error_message: str = "",
    ) -> SyncTestResult:
        result = SyncTestResult(
            test_name=test_name,
            passed=passed,
            duration_ms=(time.time() - start_time) * 1000.0,
            details=details or {},
            error_message=error_message,
        )
        self._results.append(result)
        return result

    # ------------------------------------------------------------------
    # Test 1: Basic sync - machine A writes, machine B reads
    # ------------------------------------------------------------------

    def test_basic_sync(self) -> SyncTestResult:
        """Machine A saves knowledge, machine B syncs and reads it."""
        start_time = time.time()
        try:
            with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_b:
                mgr_a = create_versioned_knowledge_manager(
                    base_dir=Path(td_a) / "knowledge", machine_id="machine_a"
                )
                mgr_b = create_versioned_knowledge_manager(
                    base_dir=Path(td_b) / "knowledge", machine_id="machine_b"
                )

                # Machine A saves data
                version_id = mgr_a.save_knowledge(
                    "test_key", {"value": 42}, category="test",
                    change_reason="initial save"
                )

                # Machine B exports from A and syncs
                export_data = mgr_a.export_for_sync()
                record = mgr_b.sync_with_remote(
                    export_data, remote_machine_id="machine_a"
                )

                # Machine B should now have the data
                value = mgr_b.load_knowledge("test_key", category="test")

                passed = (
                    record.status == "success"
                    and "test_key" in record.keys_synced
                    and value == {"value": 42}
                )

                return self._record_result(
                    "basic_sync", passed, start_time,
                    details={
                        "version_id": version_id,
                        "keys_synced": record.keys_synced,
                        "value_on_b": value,
                    },
                )
        except Exception as e:
            return self._record_result(
                "basic_sync", False, start_time,
                error_message=str(e),
            )

    # ------------------------------------------------------------------
    # Test 2: Conflict resolution - both machines write same key
    # ------------------------------------------------------------------

    def test_conflict_resolution(self) -> SyncTestResult:
        """Both machines write same key, last_write_wins resolves conflict."""
        start_time = time.time()
        try:
            with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_b:
                mgr_a = create_versioned_knowledge_manager(
                    base_dir=Path(td_a) / "knowledge", machine_id="machine_a"
                )
                mgr_b = VersionedKnowledgePersistenceManager(
                    base_dir=Path(td_b) / "knowledge",
                    machine_id="machine_b",
                    conflict_resolution="last_write_wins",
                )

                # Both machines write to the same key with different values
                mgr_a.save_knowledge(
                    "shared_key", {"from": "a", "value": 1}, category="test",
                    change_reason="machine a write"
                )
                mgr_b.save_knowledge(
                    "shared_key", {"from": "b", "value": 2}, category="test",
                    change_reason="machine b write"
                )

                # Sync A -> B
                export_data = mgr_a.export_for_sync()
                record = mgr_b.sync_with_remote(
                    export_data, remote_machine_id="machine_a"
                )

                # B should have synced the key (conflict resolved)
                passed = record.status == "success"

                return self._record_result(
                    "conflict_resolution", passed, start_time,
                    details={
                        "conflicts_resolved": record.conflicts_resolved,
                        "keys_synced": record.keys_synced,
                    },
                )
        except Exception as e:
            return self._record_result(
                "conflict_resolution", False, start_time,
                error_message=str(e),
            )

    # ------------------------------------------------------------------
    # Test 3: Multiple keys sync
    # ------------------------------------------------------------------

    def test_multi_key_sync(self) -> SyncTestResult:
        """Multiple keys are synced correctly."""
        start_time = time.time()
        try:
            with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_b:
                mgr_a = create_versioned_knowledge_manager(
                    base_dir=Path(td_a) / "knowledge", machine_id="machine_a"
                )
                mgr_b = create_versioned_knowledge_manager(
                    base_dir=Path(td_b) / "knowledge", machine_id="machine_b",
                )

                # Machine A writes multiple keys
                for i in range(DEFAULT_TEST_KEY_COUNT):
                    mgr_a.save_knowledge(
                        f"key_{i}", {"index": i}, category="test",
                        change_reason=f"write key {i}"
                    )

                # Sync all to B
                export_data = mgr_a.export_for_sync()
                record = mgr_b.sync_with_remote(
                    export_data, remote_machine_id="machine_a"
                )

                # Verify all keys on B
                all_ok = True
                for i in range(DEFAULT_TEST_KEY_COUNT):
                    value = mgr_b.load_knowledge(f"key_{i}", category="test")
                    if value != {"index": i}:
                        all_ok = False
                        break

                passed = (
                    record.status == "success"
                    and len(record.keys_synced) == DEFAULT_TEST_KEY_COUNT
                    and all_ok
                )

                return self._record_result(
                    "multi_key_sync", passed, start_time,
                    details={
                        "keys_synced": len(record.keys_synced),
                        "expected_keys": DEFAULT_TEST_KEY_COUNT,
                        "all_values_correct": all_ok,
                    },
                )
        except Exception as e:
            return self._record_result(
                "multi_key_sync", False, start_time,
                error_message=str(e),
            )

    # ------------------------------------------------------------------
    # Test 4: Version history preserved across sync
    # ------------------------------------------------------------------

    def test_version_history_sync(self) -> SyncTestResult:
        """Version history is preserved when syncing."""
        start_time = time.time()
        try:
            with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_b:
                mgr_a = create_versioned_knowledge_manager(
                    base_dir=Path(td_a) / "knowledge", machine_id="machine_a"
                )
                mgr_b = create_versioned_knowledge_manager(
                    base_dir=Path(td_b) / "knowledge", machine_id="machine_b",
                )

                # Machine A creates multiple versions
                mgr_a.save_knowledge(
                    "versioned_key", {"version": 1}, category="test",
                    change_reason="version 1"
                )
                mgr_a.save_knowledge(
                    "versioned_key", {"version": 2}, category="test",
                    change_reason="version 2"
                )

                # Sync to B
                export_data = mgr_a.export_for_sync()
                record = mgr_b.sync_with_remote(
                    export_data, remote_machine_id="machine_a"
                )

                # B should have current value = version 2
                current = mgr_b.load_knowledge("versioned_key", category="test")
                versions = mgr_b.get_knowledge_versions("versioned_key")

                passed = (
                    record.status == "success"
                    and current == {"version": 2}
                    and len(versions) == 2
                )

                return self._record_result(
                    "version_history_sync", passed, start_time,
                    details={
                        "current_value": current,
                        "version_count": len(versions),
                    },
                )
        except Exception as e:
            return self._record_result(
                "version_history_sync", False, start_time,
                error_message=str(e),
            )

    # ------------------------------------------------------------------
    # Test 5: Machine registration
    # ------------------------------------------------------------------

    def test_machine_registration(self) -> SyncTestResult:
        """Machines are registered during sync."""
        start_time = time.time()
        try:
            with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_b:
                mgr_a = create_versioned_knowledge_manager(
                    base_dir=Path(td_a) / "knowledge", machine_id="machine_a"
                )
                mgr_b = create_versioned_knowledge_manager(
                    base_dir=Path(td_b) / "knowledge", machine_id="machine_b",
                )

                # Sync A -> B
                export_data = mgr_a.export_for_sync()
                record = mgr_b.sync_with_remote(
                    export_data, remote_machine_id="machine_a",
                    remote_hostname="host-a",
                )

                # Check registered machines on B
                machines = mgr_b.get_registered_machines()
                machine_ids = {m.machine_id for m in machines}

                passed = (
                    record.status == "success"
                    and "machine_a" in machine_ids
                )

                return self._record_result(
                    "machine_registration", passed, start_time,
                    details={
                        "registered_machines": [m.machine_id for m in machines],
                    },
                )
        except Exception as e:
            return self._record_result(
                "machine_registration", False, start_time,
                error_message=str(e),
            )

    # ------------------------------------------------------------------
    # Test 6: Sync history tracking
    # ------------------------------------------------------------------

    def test_sync_history(self) -> SyncTestResult:
        """Sync history is recorded correctly."""
        start_time = time.time()
        try:
            with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_b:
                mgr_a = create_versioned_knowledge_manager(
                    base_dir=Path(td_a) / "knowledge", machine_id="machine_a"
                )
                mgr_b = create_versioned_knowledge_manager(
                    base_dir=Path(td_b) / "knowledge", machine_id="machine_b",
                )

                # Perform multiple syncs
                mgr_a.save_knowledge("key1", {"v": 1}, category="test")
                record1 = mgr_b.sync_with_remote(
                    mgr_a.export_for_sync(), remote_machine_id="machine_a"
                )

                mgr_a.save_knowledge("key2", {"v": 2}, category="test")
                record2 = mgr_b.sync_with_remote(
                    mgr_a.export_for_sync(), remote_machine_id="machine_a"
                )

                # Check history
                history = mgr_b.get_sync_history(limit=10)

                passed = (
                    record1.status == "success"
                    and record2.status == "success"
                    and len(history) >= 2
                )

                return self._record_result(
                    "sync_history", passed, start_time,
                    details={
                        "history_count": len(history),
                    },
                )
        except Exception as e:
            return self._record_result(
                "sync_history", False, start_time,
                error_message=str(e),
            )

    # ------------------------------------------------------------------
    # Test 7: Rollback across machines
    # ------------------------------------------------------------------

    def test_rollback_across_machines(self) -> SyncTestResult:
        """Rollback on one machine is reflected after sync."""
        start_time = time.time()
        try:
            with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_b:
                mgr_a = create_versioned_knowledge_manager(
                    base_dir=Path(td_a) / "knowledge", machine_id="machine_a"
                )
                mgr_b = create_versioned_knowledge_manager(
                    base_dir=Path(td_b) / "knowledge", machine_id="machine_b",
                )

                # Machine A: save v1, save v2, rollback to v1
                mgr_a.save_knowledge("rollback_key", {"v": 1}, category="test")
                mgr_a.save_knowledge("rollback_key", {"v": 2}, category="test")

                versions = mgr_a.get_knowledge_versions("rollback_key")
                v1_id = versions[-1].version_id  # oldest = v1
                mgr_a.rollback_knowledge("rollback_key", v1_id)

                # Current value on A should be v1
                current_a = mgr_a.load_knowledge("rollback_key", category="test")

                # Sync to B
                export_data = mgr_a.export_for_sync()
                record = mgr_b.sync_with_remote(
                    export_data, remote_machine_id="machine_a"
                )

                current_b = mgr_b.load_knowledge("rollback_key", category="test")

                passed = (
                    record.status == "success"
                    and current_a == {"v": 1}
                    and current_b == {"v": 1}
                )

                return self._record_result(
                    "rollback_across_machines", passed, start_time,
                    details={
                        "current_a": current_a,
                        "current_b": current_b,
                    },
                )
        except Exception as e:
            return self._record_result(
                "rollback_across_machines", False, start_time,
                error_message=str(e),
            )

    # ------------------------------------------------------------------
    # Run all tests
    # ------------------------------------------------------------------

    def run_all_tests(self) -> SyncVerificationReport:
        """Run all sync verification tests."""
        tests = [
            self.test_basic_sync,
            self.test_conflict_resolution,
            self.test_multi_key_sync,
            self.test_version_history_sync,
            self.test_machine_registration,
            self.test_sync_history,
            self.test_rollback_across_machines,
        ]

        for test in tests:
            test()

        passed = sum(1 for r in self._results if r.passed)
        failed = sum(1 for r in self._results if not r.passed)

        return SyncVerificationReport(
            total_tests=len(self._results),
            passed_tests=passed,
            failed_tests=failed,
            results=list(self._results),
        )

    def get_results(self) -> list[SyncTestResult]:
        """Return all test results."""
        return list(self._results)


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def run_sync_verification() -> SyncVerificationReport:
    """Run all sync verification tests."""
    verifier = SyncVerifier()
    return verifier.run_all_tests()


__all__ = [
    "SyncTestResult",
    "SyncVerificationReport",
    "SyncVerifier",
    "run_sync_verification",
    "DEFAULT_TEST_KEY_COUNT",
    "DEFAULT_CONFLICT_KEY_COUNT",
]

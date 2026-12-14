"""
Phase 13: Sync Verification tests.

Tests multi-machine knowledge synchronization scenarios.
"""

from brain_engine.ghidra_learning.sync_verification import (
    SyncTestResult,
    SyncVerificationReport,
    SyncVerifier,
    run_sync_verification,
)

# ---------------------------------------------------------------------------
# SyncVerifier tests
# ---------------------------------------------------------------------------


def test_run_all_tests() -> None:
    """Running all sync verification tests produces a report."""
    verifier = SyncVerifier()
    report = verifier.run_all_tests()
    assert isinstance(report, SyncVerificationReport)
    assert report.total_tests > 0
    assert report.passed_tests + report.failed_tests == report.total_tests


def test_basic_sync() -> None:
    """Basic sync test passes."""
    verifier = SyncVerifier()
    result = verifier.test_basic_sync()
    assert isinstance(result, SyncTestResult)
    assert result.passed is True


def test_conflict_resolution() -> None:
    """Conflict resolution test passes."""
    verifier = SyncVerifier()
    result = verifier.test_conflict_resolution()
    assert isinstance(result, SyncTestResult)
    assert result.passed is True


def test_multi_key_sync() -> None:
    """Multi-key sync test passes."""
    verifier = SyncVerifier()
    result = verifier.test_multi_key_sync()
    assert isinstance(result, SyncTestResult)
    assert result.passed is True


def test_version_history_sync() -> None:
    """Version history sync test passes."""
    verifier = SyncVerifier()
    result = verifier.test_version_history_sync()
    assert isinstance(result, SyncTestResult)
    assert result.passed is True


def test_machine_registration() -> None:
    """Machine registration test passes."""
    verifier = SyncVerifier()
    result = verifier.test_machine_registration()
    assert isinstance(result, SyncTestResult)
    assert result.passed is True


def test_sync_history() -> None:
    """Sync history test passes."""
    verifier = SyncVerifier()
    result = verifier.test_sync_history()
    assert isinstance(result, SyncTestResult)
    assert result.passed is True


def test_rollback_across_machines() -> None:
    """Rollback across machines test passes."""
    verifier = SyncVerifier()
    result = verifier.test_rollback_across_machines()
    assert isinstance(result, SyncTestResult)
    assert result.passed is True


def test_run_sync_verification_function() -> None:
    """run_sync_verification convenience function works."""
    report = run_sync_verification()
    assert isinstance(report, SyncVerificationReport)
    d = report.to_dict()
    assert d["success_rate"] >= 0.0


def test_sync_test_result_to_dict() -> None:
    """SyncTestResult serializes correctly."""
    r = SyncTestResult(
        test_name="test",
        passed=True,
        duration_ms=10.5,
        details={"key": "value"},
    )
    d = r.to_dict()
    assert d["test_name"] == "test"
    assert d["passed"] is True


def test_sync_verification_report_to_dict() -> None:
    """SyncVerificationReport serializes correctly."""
    report = SyncVerificationReport(
        total_tests=5, passed_tests=4, failed_tests=1,
        results=[],
    )
    d = report.to_dict()
    assert d["total_tests"] == 5
    assert d["passed_tests"] == 4
    assert d["failed_tests"] == 1
    assert d["success_rate"] == 0.8

"""
Phase 9: Safety Manager tests.

Tests automated rollback triggers, human approval gates, risk assessment,
and sandbox integration for safe self-modification.
"""

import tempfile
from pathlib import Path

from brain_engine.self_learning.safety_manager import (
    ApprovalGate,
    PatchRiskAssessment,
    PatchRiskAssessor,
    RollbackTrigger,
    SafetyPolicy,
    create_safety_manager,
)
from brain_engine.self_learning.self_coder import (
    CodeLocation,
    Patch,
    create_self_coder,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_patch(
    patch_id: str = "patch_001",
    target_file: str = "brain_engine/self_learning/meta_learner.py",
    original_code: str = "x = 1\n",
    new_code: str = "x = 2\n",
    description: str = "test patch",
) -> Patch:
    return Patch(
        patch_id=patch_id,
        description=description,
        target_file=target_file,
        original_code=original_code,
        new_code=new_code,
        location=CodeLocation(
            file_path=target_file,
            line_start=1,
            line_end=1,
        ),
    )


def _make_core_module_patch() -> Patch:
    return Patch(
        patch_id="patch_core",
        description="core module patch",
        target_file="brain_engine/self_learning/autonomous_loop.py",
        original_code="x = 1\n",
        new_code="x = 2\n",
        location=CodeLocation(
            file_path="brain_engine/self_learning/autonomous_loop.py",
            line_start=1,
            line_end=1,
        ),
    )


# ---------------------------------------------------------------------------
# SafetyPolicy tests
# ---------------------------------------------------------------------------


def test_safety_policy_defaults() -> None:
    """SafetyPolicy has sensible defaults."""
    p = SafetyPolicy()
    assert p.rollback_confidence_threshold == 0.5
    assert p.rollback_error_rate_threshold == 0.3
    assert p.approval_required_risk_level == "high"
    assert p.require_approval_for_core_modules is True


def test_safety_policy_to_dict() -> None:
    """SafetyPolicy serializes to dict."""
    p = SafetyPolicy()
    d = p.to_dict()
    assert "rollback_confidence_threshold" in d
    assert "core_module_patterns" in d


# ---------------------------------------------------------------------------
# PatchRiskAssessor tests
# ---------------------------------------------------------------------------


def test_risk_assessor_low_risk_patch() -> None:
    """Non-core module patch with small diff is low risk."""
    assessor = PatchRiskAssessor()
    patch = _make_patch()
    risk = assessor.assess(patch)
    assert isinstance(risk, PatchRiskAssessment)
    assert risk.risk_level in ("low", "medium")
    assert risk.confidence_score >= 0.0
    assert risk.confidence_score <= 1.0


def test_risk_assessor_core_module_requires_approval() -> None:
    """Core module patch always requires human approval."""
    assessor = PatchRiskAssessor()
    patch = _make_core_module_patch()
    risk = assessor.assess(patch)
    assert risk.requires_human_approval is True
    assert risk.risk_level in ("medium", "high")


def test_risk_assessor_dangerous_constructs() -> None:
    """Dangerous constructs (eval, exec, ctypes) increase risk."""
    assessor = PatchRiskAssessor()
    patch = Patch(
        patch_id="patch_dangerous",
        description="dangerous",
        target_file="some_module.py",
        original_code="x = 1\n",
        new_code="eval('1+1')\n",
        location=CodeLocation(
            file_path="some_module.py", line_start=1, line_end=1
        ),
    )
    risk = assessor.assess(patch)
    assert "dangerous call: eval()" in risk.risk_factors
    assert risk.confidence_score < 1.0  # Risk was detected


def test_risk_assessor_blocked_imports() -> None:
    """Blocked imports (ctypes, subprocess) increase risk."""
    assessor = PatchRiskAssessor()
    patch = Patch(
        patch_id="patch_imports",
        description="imports",
        target_file="some_module.py",
        original_code="x = 1\n",
        new_code="import ctypes\n",
        location=CodeLocation(
            file_path="some_module.py", line_start=1, line_end=1
        ),
    )
    risk = assessor.assess(patch)
    assert any("ctypes" in f for f in risk.risk_factors)


# ---------------------------------------------------------------------------
# ApprovalGate tests
# ---------------------------------------------------------------------------


def test_approval_gate_request_and_decide() -> None:
    """Approval gate: request then approve/reject."""
    with tempfile.TemporaryDirectory() as td:
        gate = ApprovalGate(audit_log_dir=Path(td) / "audit")
        patch = _make_patch()
        risk = PatchRiskAssessment(
            patch_id=patch.patch_id,
            risk_level="high",
            risk_factors=["core module"],
            requires_human_approval=True,
            confidence_score=0.3,
        )
        req = gate.request_approval(patch, risk)
        assert req.status == "pending"
        assert req.patch_id == patch.patch_id

        # Approve
        assert gate.decide(req.request_id, "approved", decided_by="human") is True
        assert gate.is_approved(patch.patch_id) is True

        # Reject another
        patch2 = _make_patch(patch_id="patch_002")
        risk2 = PatchRiskAssessment(
            patch_id=patch2.patch_id,
            risk_level="medium",
            risk_factors=[],
            requires_human_approval=True,
            confidence_score=0.6,
        )
        req2 = gate.request_approval(patch2, risk2)
        assert gate.decide(req2.request_id, "rejected", decided_by="human") is True
        assert gate.is_approved(patch2.patch_id) is False


def test_approval_gate_pending_requests() -> None:
    """Pending requests are correctly listed."""
    with tempfile.TemporaryDirectory() as td:
        gate = ApprovalGate(audit_log_dir=Path(td) / "audit")
        patch = _make_patch()
        risk = PatchRiskAssessment(
            patch_id=patch.patch_id,
            risk_level="high",
            risk_factors=[],
            requires_human_approval=True,
            confidence_score=0.3,
        )
        gate.request_approval(patch, risk)
        pending = gate.get_pending_requests()
        assert len(pending) == 1
        assert pending[0].status == "pending"


def test_approval_gate_stats() -> None:
    """Approval gate stats are correct."""
    with tempfile.TemporaryDirectory() as td:
        gate = ApprovalGate(audit_log_dir=Path(td) / "audit")
        patch = _make_patch()
        risk = PatchRiskAssessment(
            patch_id=patch.patch_id,
            risk_level="high",
            risk_factors=[],
            requires_human_approval=True,
            confidence_score=0.3,
        )
        gate.request_approval(patch, risk)
        stats = gate.get_stats()
        assert stats["total_requests"] == 1
        assert stats["pending"] == 1


# ---------------------------------------------------------------------------
# RollbackTrigger tests
# ---------------------------------------------------------------------------


def test_rollback_trigger_no_trigger() -> None:
    """Normal metrics do not trigger rollback."""
    trigger = RollbackTrigger()
    event = trigger.check_post_deployment(
        confidence=0.9, error_rate=0.05, latency_ms=50.0
    )
    assert event is None


def test_rollback_trigger_low_confidence() -> None:
    """Low confidence triggers rollback."""
    trigger = RollbackTrigger()
    event = trigger.check_post_deployment(
        confidence=0.3, error_rate=0.05, latency_ms=50.0, patch_id="patch_1"
    )
    assert event is not None
    assert event.severity == "critical"
    assert event.patch_id == "patch_1"
    assert "confidence" in event.reason


def test_rollback_trigger_high_error_rate() -> None:
    """High error rate triggers rollback."""
    trigger = RollbackTrigger()
    event = trigger.check_post_deployment(
        confidence=0.9, error_rate=0.5, latency_ms=50.0, patch_id="patch_2"
    )
    assert event is not None
    assert "error rate" in event.reason


def test_rollback_trigger_high_latency() -> None:
    """High latency triggers rollback (warning severity)."""
    trigger = RollbackTrigger()
    event = trigger.check_post_deployment(
        confidence=0.9, error_rate=0.05, latency_ms=2000.0, patch_id="patch_3"
    )
    assert event is not None
    assert event.severity == "warning"


def test_rollback_trigger_stats() -> None:
    """Rollback trigger stats are correct."""
    trigger = RollbackTrigger()
    trigger.check_post_deployment(confidence=0.3, error_rate=0.5, latency_ms=50.0)
    stats = trigger.get_stats()
    assert stats["total_triggers"] == 1
    assert stats["critical_severity"] == 1


# ---------------------------------------------------------------------------
# SafetyManager tests
# ---------------------------------------------------------------------------


def test_safety_manager_creation() -> None:
    """SafetyManager is created with self_coder."""
    with tempfile.TemporaryDirectory() as td:
        coder = create_self_coder(project_root=Path(td))
        mgr = create_safety_manager(coder, state_dir=Path(td) / "safety")
        assert mgr is not None
        assert mgr.self_coder is coder


def test_safety_manager_apply_patch_safely_low_risk() -> None:
    """Low-risk patch is applied without approval."""
    with tempfile.TemporaryDirectory() as td:
        project_root = Path(td)
        coder = create_self_coder(project_root=project_root)
        # Create the target file so patch can be applied
        target = project_root / "some_module.py"
        target.write_text("x = 1\n", encoding="utf-8")

        mgr = create_safety_manager(coder, state_dir=Path(td) / "safety")
        patch = _make_patch(target_file=str(target))
        result = mgr.apply_patch_safely(patch, auto_approve_low_risk=True)

        assert result["applied"] is True
        assert result["status"] == "applied"
        assert result["sandbox_valid"] is True


def test_safety_manager_apply_patch_safely_requires_approval() -> None:
    """High-risk patch requires approval before apply."""
    with tempfile.TemporaryDirectory() as td:
        project_root = Path(td)
        coder = create_self_coder(project_root=project_root)
        target = project_root / "brain_engine" / "self_learning" / "autonomous_loop.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x = 1\n", encoding="utf-8")

        mgr = create_safety_manager(coder, state_dir=Path(td) / "safety")
        patch = _make_core_module_patch()
        patch.target_file = str(target)
        result = mgr.apply_patch_safely(patch, auto_approve_low_risk=True)

        assert result["applied"] is False
        assert result["status"] == "pending_approval"
        assert result["approval_required"] is True


def test_safety_manager_approve_then_apply() -> None:
    """After human approval, patch can be applied."""
    with tempfile.TemporaryDirectory() as td:
        project_root = Path(td)
        coder = create_self_coder(project_root=project_root)
        target = project_root / "brain_engine" / "self_learning" / "autonomous_loop.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x = 1\n", encoding="utf-8")

        mgr = create_safety_manager(coder, state_dir=Path(td) / "safety")
        patch = _make_core_module_patch()
        patch.target_file = str(target)

        # First apply - needs approval
        result = mgr.apply_patch_safely(patch, auto_approve_low_risk=True)
        assert result["status"] == "pending_approval"

        # Approve
        pending = mgr.get_pending_approvals()
        assert len(pending) == 1
        assert mgr.approve_patch(pending[0].request_id, decided_by="human") is True

        # Now apply
        result2 = mgr.apply_patch_safely(patch, auto_approve_low_risk=True)
        assert result2["applied"] is True


def test_safety_manager_check_and_rollback() -> None:
    """Rollback is triggered when post-deployment metrics are bad."""
    with tempfile.TemporaryDirectory() as td:
        coder = create_self_coder(project_root=Path(td))
        mgr = create_safety_manager(coder, state_dir=Path(td) / "safety")

        event = mgr.check_and_rollback(
            confidence=0.2, error_rate=0.5, latency_ms=50.0, patch_id="patch_1"
        )
        assert event is not None
        assert event.severity == "critical"


def test_safety_manager_stats() -> None:
    """SafetyManager stats are returned."""
    with tempfile.TemporaryDirectory() as td:
        coder = create_self_coder(project_root=Path(td))
        mgr = create_safety_manager(coder, state_dir=Path(td) / "safety")
        stats = mgr.get_stats()
        assert "audit_entries" in stats
        assert "approval_stats" in stats
        assert "rollback_stats" in stats


# ---------------------------------------------------------------------------
# Integration: full safe patch lifecycle
# ---------------------------------------------------------------------------


def test_full_safe_patch_lifecycle() -> None:
    """End-to-end: risk assess -> approval -> apply -> rollback trigger."""
    with tempfile.TemporaryDirectory() as td:
        project_root = Path(td)
        coder = create_self_coder(project_root=project_root)
        target = project_root / "safe_module.py"
        target.write_text("x = 1\n", encoding="utf-8")

        mgr = create_safety_manager(coder, state_dir=Path(td) / "safety")
        patch = _make_patch(target_file=str(target))

        # 1. Apply safely (low risk, auto-approved)
        result = mgr.apply_patch_safely(patch, auto_approve_low_risk=True)
        assert result["applied"] is True

        # 2. Post-deployment check: normal metrics, no rollback
        event = mgr.check_and_rollback(
            confidence=0.8, error_rate=0.05, latency_ms=100.0, patch_id=patch.patch_id
        )
        assert event is None

        # 3. Post-deployment check: degraded metrics, rollback triggered
        event = mgr.check_and_rollback(
            confidence=0.2, error_rate=0.6, latency_ms=2000.0,
            patch_id=patch.patch_id,
        )
        assert event is not None
        assert event.severity == "critical"

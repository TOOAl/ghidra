#!/usr/bin/env python3
"""
Phase 9: Safety Manager for Autonomous Self-Improvement.

Provides safety mechanisms for the brain's self-modification loop:
  - Automated rollback triggers based on post-deployment performance
  - Human approval gate for critical patches
  - Enhanced sandbox isolation for patch validation
  - Audit trail of all safety decisions

Design principles:
  - Fail-safe: any failure triggers rollback, never silent degradation
  - Transparency: every decision is logged with reason and severity
  - Gradual rollout: low-risk changes auto-approved, high-risk need human
  - Pure Python standard library, CPU-only
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .sandbox import (
    SandboxExecutor,
    create_sandbox_executor,
    detect_import_violations,
)
from .self_coder import Patch, SelfCoder

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_ROLLBACK_CONFIDENCE_THRESHOLD: float = 0.5
DEFAULT_ROLLBACK_ERROR_RATE_THRESHOLD: float = 0.3
DEFAULT_ROLLBACK_LATENCY_THRESHOLD_MS: float = 1000.0
DEFAULT_APPROVAL_REQUIRED_RISK_LEVEL: str = "high"  # low, medium, high
DEFAULT_MAX_PATCH_AGE_SEC: float = 86400.0  # 24 hours
DEFAULT_AUDIT_LOG_MAX_ENTRIES: int = 1000


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class SafetyPolicy:
    """Safety policy configuration.

    Controls when rollback is triggered and when human approval is required.
    """

    rollback_confidence_threshold: float = DEFAULT_ROLLBACK_CONFIDENCE_THRESHOLD
    rollback_error_rate_threshold: float = DEFAULT_ROLLBACK_ERROR_RATE_THRESHOLD
    rollback_latency_threshold_ms: float = DEFAULT_ROLLBACK_LATENCY_THRESHOLD_MS
    approval_required_risk_level: str = DEFAULT_APPROVAL_REQUIRED_RISK_LEVEL
    max_patch_age_sec: float = DEFAULT_MAX_PATCH_AGE_SEC
    require_approval_for_core_modules: bool = True
    core_module_patterns: tuple[str, ...] = (
        "brain_engine/self_learning/autonomous_loop.py",
        "brain_engine/self_learning/self_coder.py",
        "brain_engine/self_learning/safety_manager.py",
        "brain_engine/self_learning/sandbox.py",
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollback_confidence_threshold": self.rollback_confidence_threshold,
            "rollback_error_rate_threshold": self.rollback_error_rate_threshold,
            "rollback_latency_threshold_ms": self.rollback_latency_threshold_ms,
            "approval_required_risk_level": self.approval_required_risk_level,
            "max_patch_age_sec": self.max_patch_age_sec,
            "require_approval_for_core_modules": self.require_approval_for_core_modules,
            "core_module_patterns": list(self.core_module_patterns),
        }


@dataclass
class PatchRiskAssessment:
    """Risk assessment for a patch before application."""

    patch_id: str
    risk_level: str  # "low", "medium", "high"
    risk_factors: list[str]
    requires_human_approval: bool
    confidence_score: float  # 0.0 (risky) to 1.0 (safe)
    assessed_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "risk_level": self.risk_level,
            "risk_factors": self.risk_factors,
            "requires_human_approval": self.requires_human_approval,
            "confidence_score": self.confidence_score,
            "assessed_at": self.assessed_at,
        }


@dataclass
class ApprovalRequest:
    """Human approval request for a patch."""

    request_id: str
    patch_id: str
    target_file: str
    risk_level: str
    description: str
    status: str = "pending"  # pending, approved, rejected, expired
    requested_at: float = field(default_factory=time.time)
    decided_at: float | None = None
    decided_by: str | None = None
    decision_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "patch_id": self.patch_id,
            "target_file": self.target_file,
            "risk_level": self.risk_level,
            "description": self.description,
            "status": self.status,
            "requested_at": self.requested_at,
            "decided_at": self.decided_at,
            "decided_by": self.decided_by,
            "decision_reason": self.decision_reason,
        }


@dataclass
class RollbackTriggerEvent:
    """A rollback trigger event."""

    trigger_id: str
    patch_id: str | None
    reason: str
    severity: str  # "info", "warning", "critical"
    confidence: float
    error_rate: float
    latency_ms: float
    triggered_at: float = field(default_factory=time.time)
    rollback_performed: bool = False
    rollback_success: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "trigger_id": self.trigger_id,
            "patch_id": self.patch_id,
            "reason": self.reason,
            "severity": self.severity,
            "confidence": self.confidence,
            "error_rate": self.error_rate,
            "latency_ms": self.latency_ms,
            "triggered_at": self.triggered_at,
            "rollback_performed": self.rollback_performed,
            "rollback_success": self.rollback_success,
        }


@dataclass
class SafetyAuditEntry:
    """Audit log entry for safety decisions."""

    entry_id: str
    timestamp: float
    event_type: str  # "patch_assessed", "approval_requested", "approval_decided",
                     # "rollback_triggered", "rollback_performed", "sandbox_violation"
    patch_id: str | None
    target_file: str | None
    decision: str  # "allow", "deny", "rollback", "pending_approval"
    reason: str
    severity: str
    actor: str = "system"  # "system" or "human"

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "patch_id": self.patch_id,
            "target_file": self.target_file,
            "decision": self.decision,
            "reason": self.reason,
            "severity": self.severity,
            "actor": self.actor,
        }


# ---------------------------------------------------------------------------
# Risk assessment
# ---------------------------------------------------------------------------


class PatchRiskAssessor:
    """Assesses the risk level of a patch before it is applied."""

    def __init__(self, policy: SafetyPolicy | None = None) -> None:
        self.policy = policy or SafetyPolicy()

    def assess(
        self,
        patch: Patch,
        project_root: Path | None = None,
    ) -> PatchRiskAssessment:
        """Assess risk of applying a patch.

        Factors considered:
          - Target file is a core module (autonomous loop, self-coder, sandbox)
          - Patch modifies many lines (large diff)
          - Patch touches imports or exec/eval
          - Patch age exceeds max
        """
        risk_factors: list[str] = []
        risk_score = 0.0  # 0.0 = safe, 1.0 = very risky

        target_file = patch.target_file

        # 1) Core module check
        for pattern in self.policy.core_module_patterns:
            if pattern in target_file:
                risk_factors.append(f"core module: {pattern}")
                risk_score += 0.4
                break

        # 2) Patch size (lines changed)
        original_lines = patch.original_code.splitlines()
        new_lines = patch.new_code.splitlines()
        line_diff = abs(len(new_lines) - len(original_lines))
        if line_diff > 50:
            risk_factors.append(f"large patch: {line_diff} lines changed")
            risk_score += 0.2
        elif line_diff > 20:
            risk_factors.append(f"moderate patch: {line_diff} lines changed")
            risk_score += 0.1

        # 3) Dangerous constructs in new code
        dangerous = self._detect_dangerous_constructs(patch.new_code)
        if dangerous:
            risk_factors.extend(dangerous)
            risk_score += 0.3

        # 4) Patch age
        patch_age = time.time() - patch.created_at
        if patch_age > self.policy.max_patch_age_sec:
            risk_factors.append(f"stale patch: {patch_age:.0f}s old")
            risk_score += 0.1

        # 5) Import violations (from sandbox)
        violations = detect_import_violations(patch.new_code)
        if violations:
            risk_factors.append(f"blocked imports: {', '.join(violations)}")
            risk_score += 0.3

        risk_score = min(1.0, risk_score)

        # Determine risk level
        if risk_score >= 0.7:
            risk_level = "high"
        elif risk_score >= 0.4:
            risk_level = "medium"
        else:
            risk_level = "low"

        requires_approval = (
            risk_level == self.policy.approval_required_risk_level
            or risk_level == "high"
        )
        if (
            self.policy.require_approval_for_core_modules
            and any(p in target_file for p in self.policy.core_module_patterns)
        ):
            requires_approval = True

        confidence_score = max(0.0, 1.0 - risk_score)

        return PatchRiskAssessment(
            patch_id=patch.patch_id,
            risk_level=risk_level,
            risk_factors=risk_factors,
            requires_human_approval=requires_approval,
            confidence_score=round(confidence_score, 4),
        )

    @staticmethod
    def _detect_dangerous_constructs(code: str) -> list[str]:
        """Detect dangerous Python constructs in code."""
        factors: list[str] = []
        import ast

        try:
            tree = ast.parse(code)
        except SyntaxError:
            factors.append("syntax error in new code")
            return factors

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name):
                    if func.id in ("eval", "exec", "compile"):
                        factors.append(f"dangerous call: {func.id}()")
                elif isinstance(func, ast.Attribute):
                    if func.attr in ("system", "popen", "execl", "execv"):
                        factors.append(f"dangerous attribute call: {func.attr}()")

            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ("ctypes", "subprocess", "socket"):
                        factors.append(f"dangerous import: {alias.name}")

        return factors


# ---------------------------------------------------------------------------
# Approval gate
# ---------------------------------------------------------------------------


class ApprovalGate:
    """Human approval gate for patches requiring manual review.

    Patches that need approval are held in pending status until a human
    (or an authorized external process) approves or rejects them.
    """

    def __init__(
        self,
        audit_log_dir: Path | str | None = None,
        auto_expire_sec: float = DEFAULT_MAX_PATCH_AGE_SEC,
    ) -> None:
        self.audit_log_dir = Path(audit_log_dir or Path.cwd() / "safety_audit")
        self.audit_log_dir.mkdir(parents=True, exist_ok=True)
        self.auto_expire_sec = auto_expire_sec

        self._requests: dict[str, ApprovalRequest] = {}
        self._lock = threading.RLock()
        self._counter = [0]
        self._approval_callbacks: list[Callable[[ApprovalRequest], None]] = []

        self._load_existing_requests()

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"approval_{self._counter[0]:06d}"

    def _audit_path(self, entry_id: str) -> Path:
        return self.audit_log_dir / f"{entry_id}.json"

    def _load_existing_requests(self) -> None:
        if not self.audit_log_dir.exists():
            return
        for p in self.audit_log_dir.glob("approval_*.json"):
            try:
                req = ApprovalRequest.from_dict(json.loads(p.read_text(encoding="utf-8")))
                self._requests[req.request_id] = req
            except Exception:
                continue

    def request_approval(
        self,
        patch: Patch,
        risk_assessment: PatchRiskAssessment,
        description: str | None = None,
    ) -> ApprovalRequest:
        """Create a human approval request for a patch.

        Returns the request. The patch should NOT be applied until
        `decide()` is called with status "approved".
        """
        with self._lock:
            request_id = self._next_id()
            req = ApprovalRequest(
                request_id=request_id,
                patch_id=patch.patch_id,
                target_file=patch.target_file,
                risk_level=risk_assessment.risk_level,
                description=description or patch.description,
                status="pending",
            )
            self._requests[request_id] = req
            self._save_request(req)

            for cb in self._approval_callbacks:
                try:
                    cb(req)
                except Exception:
                    pass

            return req

    def decide(
        self,
        request_id: str,
        decision: str,  # "approved" or "rejected"
        decided_by: str = "human",
        reason: str | None = None,
    ) -> bool:
        """Human decides on a pending approval request.

        Returns True if the decision was recorded, False if request
        not found or already decided.
        """
        with self._lock:
            req = self._requests.get(request_id)
            if req is None or req.status != "pending":
                return False

            req.status = decision
            req.decided_at = time.time()
            req.decided_by = decided_by
            req.decision_reason = reason
            self._save_request(req)
            return True

    def is_approved(self, patch_id: str) -> bool:
        """Check if a patch has been approved."""
        with self._lock:
            for req in self._requests.values():
                if req.patch_id == patch_id:
                    return req.status == "approved"
            return False

    def get_pending_requests(self) -> list[ApprovalRequest]:
        """Return all pending approval requests."""
        with self._lock:
            return [r for r in self._requests.values() if r.status == "pending"]

    def get_request(self, request_id: str) -> ApprovalRequest | None:
        return self._requests.get(request_id)

    def register_approval_callback(self, callback: Callable[[ApprovalRequest], None]) -> None:
        """Register a callback invoked when a new approval request is created."""
        self._approval_callbacks.append(callback)

    def _save_request(self, req: ApprovalRequest) -> None:
        try:
            path = self._audit_path(req.request_id)
            path.write_text(
                json.dumps(req.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            total = len(self._requests)
            approved = sum(1 for r in self._requests.values() if r.status == "approved")
            rejected = sum(1 for r in self._requests.values() if r.status == "rejected")
            pending = sum(1 for r in self._requests.values() if r.status == "pending")
            return {
                "total_requests": total,
                "approved": approved,
                "rejected": rejected,
                "pending": pending,
            }


# PatchRequest serialization helper
def _approval_request_from_dict(d: dict[str, Any]) -> ApprovalRequest:
    return ApprovalRequest(
        request_id=d.get("request_id", ""),
        patch_id=d.get("patch_id", ""),
        target_file=d.get("target_file", ""),
        risk_level=d.get("risk_level", "low"),
        description=d.get("description", ""),
        status=d.get("status", "pending"),
        requested_at=d.get("requested_at", time.time()),
        decided_at=d.get("decided_at"),
        decided_by=d.get("decided_by"),
        decision_reason=d.get("decision_reason"),
    )


ApprovalRequest.from_dict = staticmethod(_approval_request_from_dict)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Rollback trigger
# ---------------------------------------------------------------------------


class RollbackTrigger:
    """Monitors performance and triggers rollback when degradation is detected.

    After a patch is applied, the trigger watches inference metrics.
    If confidence drops below threshold or error rate spikes, it signals
    a rollback.
    """

    def __init__(
        self,
        policy: SafetyPolicy | None = None,
        audit_callback: Callable[[RollbackTriggerEvent], None] | None = None,
    ) -> None:
        self.policy = policy or SafetyPolicy()
        self._audit_callback = audit_callback
        self._events: list[RollbackTriggerEvent] = []
        self._lock = threading.RLock()
        self._counter = [0]

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"rollback_{self._counter[0]:06d}"

    def check_post_deployment(
        self,
        confidence: float,
        error_rate: float,
        latency_ms: float,
        patch_id: str | None = None,
    ) -> RollbackTriggerEvent | None:
        """Check if post-deployment metrics warrant a rollback.

        Returns a RollbackTriggerEvent if rollback should be performed,
        None otherwise.
        """
        reasons: list[str] = []
        severity = "info"

        if confidence < self.policy.rollback_confidence_threshold:
            reasons.append(
                f"confidence {confidence:.3f} below threshold "
                f"{self.policy.rollback_confidence_threshold:.3f}"
            )
            severity = "critical"

        if error_rate > self.policy.rollback_error_rate_threshold:
            reasons.append(
                f"error rate {error_rate:.3f} above threshold "
                f"{self.policy.rollback_error_rate_threshold:.3f}"
            )
            severity = "critical"

        if latency_ms > self.policy.rollback_latency_threshold_ms:
            reasons.append(
                f"latency {latency_ms:.1f}ms above threshold "
                f"{self.policy.rollback_latency_threshold_ms:.1f}ms"
            )
            if severity == "info":
                severity = "warning"

        if not reasons:
            return None

        event = RollbackTriggerEvent(
            trigger_id=self._next_id(),
            patch_id=patch_id,
            reason="; ".join(reasons),
            severity=severity,
            confidence=confidence,
            error_rate=error_rate,
            latency_ms=latency_ms,
        )

        with self._lock:
            self._events.append(event)

        if self._audit_callback:
            try:
                self._audit_callback(event)
            except Exception:
                pass

        return event

    def get_events(self, limit: int = 50) -> list[RollbackTriggerEvent]:
        with self._lock:
            return self._events[-limit:]

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            total = len(self._events)
            performed = sum(1 for e in self._events if e.rollback_performed)
            success = sum(1 for e in self._events if e.rollback_success)
            critical = sum(1 for e in self._events if e.severity == "critical")
            return {
                "total_triggers": total,
                "rollbacks_performed": performed,
                "rollback_successes": success,
                "critical_severity": critical,
            }


# ---------------------------------------------------------------------------
# Safety Manager (orchestrator)
# ---------------------------------------------------------------------------


class SafetyManager:
    """Orchestrates safety for autonomous self-improvement.

    Combines risk assessment, approval gating, sandbox validation,
    and automated rollback triggers into a single safety layer.
    """

    def __init__(
        self,
        self_coder: SelfCoder,
        state_dir: Path | str | None = None,
        policy: SafetyPolicy | None = None,
        sandbox_executor: SandboxExecutor | None = None,
    ) -> None:
        self.self_coder = self_coder
        self.state_dir = Path(state_dir or Path.cwd() / "safety_state")
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.policy = policy or SafetyPolicy()
        self.risk_assessor = PatchRiskAssessor(self.policy)
        self.approval_gate = ApprovalGate(
            audit_log_dir=self.state_dir / "approvals",
            auto_expire_sec=self.policy.max_patch_age_sec,
        )
        self.rollback_trigger = RollbackTrigger(
            policy=self.policy,
            audit_callback=self._on_rollback_event,
        )
        self.sandbox = sandbox_executor or create_sandbox_executor()

        self._audit_entries: list[SafetyAuditEntry] = []
        self._lock = threading.RLock()
        self._counter = [0]
        self._audit_path = self.state_dir / "audit_log.json"

        self._load_audit_log()

    # ------------------------------------------------------------------
    # Patch application with safety checks
    # ------------------------------------------------------------------

    def apply_patch_safely(
        self,
        patch: Patch,
        require_approval: bool | None = None,
        auto_approve_low_risk: bool = True,
    ) -> dict[str, Any]:
        """Apply a patch with full safety checks.

        Steps:
          1. Assess risk
          2. If approval required and not auto-approvable, create approval request
          3. Validate in sandbox
          4. Apply via self_coder
          5. Record audit entry

        Returns a result dict with status and details.
        """
        result: dict[str, Any] = {
            "patch_id": patch.patch_id,
            "status": "rejected",
            "risk_assessment": None,
            "approval_required": False,
            "sandbox_valid": False,
            "applied": False,
            "rollback_available": False,
            "errors": [],
        }

        # 1) Risk assessment
        risk = self.risk_assessor.assess(patch)
        result["risk_assessment"] = risk.to_dict()

        # 2) Determine if approval is needed
        if require_approval is None:
            require_approval = risk.requires_human_approval

        # Skip approval if already approved by human
        already_approved = self.approval_gate.is_approved(patch.patch_id)

        if require_approval and not already_approved and not (
            auto_approve_low_risk and risk.risk_level == "low"
        ):
            result["status"] = "pending_approval"
            result["approval_required"] = True
            self.approval_gate.request_approval(patch, risk)
            self._audit(
                event_type="approval_requested",
                patch_id=patch.patch_id,
                target_file=patch.target_file,
                decision="pending_approval",
                reason=f"Risk level {risk.risk_level} requires human approval",
                severity="warning" if risk.risk_level == "high" else "info",
            )
            return result

        # 3) Sandbox validation
        sandbox_result = self.sandbox.execute(patch.new_code)
        result["sandbox_valid"] = sandbox_result.success
        if not sandbox_result.success:
            result["errors"].append(
                f"Sandbox validation failed: {sandbox_result.error_message}"
            )
            self._audit(
                event_type="sandbox_violation",
                patch_id=patch.patch_id,
                target_file=patch.target_file,
                decision="deny",
                reason=sandbox_result.error_message,
                severity="warning",
            )
            return result

        # 4) Apply via self_coder (creates snapshot first, then writes)
        applied = self.self_coder.apply_patch(patch)
        result["applied"] = applied
        result["rollback_available"] = patch.rollback_available

        if applied:
            result["status"] = "applied"
            self._audit(
                event_type="patch_assessed",
                patch_id=patch.patch_id,
                target_file=patch.target_file,
                decision="allow",
                reason="Patch applied safely",
                severity="info",
            )
        else:
            result["status"] = "rejected"
            result["errors"].append("SelfCoder.apply_patch returned False")
            self._audit(
                event_type="patch_assessed",
                patch_id=patch.patch_id,
                target_file=patch.target_file,
                decision="deny",
                reason="SelfCoder.apply_patch returned False",
                severity="warning",
            )

        return result

    def approve_patch(
        self,
        request_id: str,
        decided_by: str = "human",
        reason: str | None = None,
    ) -> bool:
        """Approve a pending patch (human gate)."""
        with self._lock:
            req = self.approval_gate.get_request(request_id)
            if req is None:
                return False
            success = self.approval_gate.decide(request_id, "approved", decided_by, reason)
            if success:
                self._audit(
                    event_type="approval_decided",
                    patch_id=req.patch_id,
                    target_file=req.target_file,
                    decision="approved",
                    reason=reason or "Human approved",
                    severity="info",
                    actor="human",
                )
            return success

    def reject_patch(
        self,
        request_id: str,
        decided_by: str = "human",
        reason: str | None = None,
    ) -> bool:
        """Reject a pending patch (human gate)."""
        with self._lock:
            req = self.approval_gate.get_request(request_id)
            if req is None:
                return False
            success = self.approval_gate.decide(request_id, "rejected", decided_by, reason)
            if success:
                self._audit(
                    event_type="approval_decided",
                    patch_id=req.patch_id,
                    target_file=req.target_file,
                    decision="deny",
                    reason=reason or "Human rejected",
                    severity="info",
                    actor="human",
                )
            return success

    # ------------------------------------------------------------------
    # Rollback integration
    # ------------------------------------------------------------------

    def check_and_rollback(
        self,
        confidence: float,
        error_rate: float,
        latency_ms: float,
        patch_id: str | None = None,
    ) -> RollbackTriggerEvent | None:
        """Check metrics and perform rollback if triggered.

        If a rollback event is created and a patch_id is given, attempts
        to rollback via self_coder.
        """
        event = self.rollback_trigger.check_post_deployment(
            confidence, error_rate, latency_ms, patch_id
        )
        if event is None:
            return None

        # Attempt rollback if patch_id is provided
        if patch_id is not None:
            rollback_ok = self.self_coder.rollback_to_patch(patch_id)
            event.rollback_performed = True
            event.rollback_success = rollback_ok

            self._audit(
                event_type="rollback_triggered",
                patch_id=patch_id,
                target_file=None,
                decision="rollback",
                reason=event.reason,
                severity=event.severity,
            )

        return event

    def get_pending_approvals(self) -> list:
        """Return pending approval requests."""
        return self.approval_gate.get_pending_requests()

    def get_stats(self) -> dict[str, Any]:
        """Return safety manager statistics."""
        with self._lock:
            return {
                "audit_entries": len(self._audit_entries),
                "risk_policy": self.policy.to_dict(),
                "approval_stats": self.approval_gate.get_stats(),
                "rollback_stats": self.rollback_trigger.get_stats(),
                "sandbox_stats": self.sandbox.get_stats() if hasattr(self.sandbox, "get_stats") else {},
            }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _on_rollback_event(self, event: RollbackTriggerEvent) -> None:
        self._audit(
            event_type="rollback_triggered",
            patch_id=event.patch_id,
            target_file=None,
            decision="rollback",
            reason=event.reason,
            severity=event.severity,
        )

    def _audit(
        self,
        event_type: str,
        patch_id: str | None,
        target_file: str | None,
        decision: str,
        reason: str,
        severity: str,
        actor: str = "system",
    ) -> None:
        with self._lock:
            self._counter[0] += 1
            entry = SafetyAuditEntry(
                entry_id=f"audit_{self._counter[0]:06d}",
                timestamp=time.time(),
                event_type=event_type,
                patch_id=patch_id,
                target_file=target_file,
                decision=decision,
                reason=reason,
                severity=severity,
                actor=actor,
            )
            self._audit_entries.append(entry)
            if len(self._audit_entries) > 1000:
                self._audit_entries = self._audit_entries[-1000:]
            self._save_audit_log()

    def _save_audit_log(self) -> None:
        try:
            data = {
                "count": len(self._audit_entries),
                "entries": [e.to_dict() for e in self._audit_entries],
            }
            self._audit_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _load_audit_log(self) -> None:
        try:
            if self._audit_path.exists():
                raw = json.loads(self._audit_path.read_text(encoding="utf-8"))
                for it in raw.get("entries", []):
                    entry = SafetyAuditEntry(
                        entry_id=it.get("entry_id", ""),
                        timestamp=it.get("timestamp", time.time()),
                        event_type=it.get("event_type", ""),
                        patch_id=it.get("patch_id"),
                        target_file=it.get("target_file"),
                        decision=it.get("decision", ""),
                        reason=it.get("reason", ""),
                        severity=it.get("severity", "info"),
                        actor=it.get("actor", "system"),
                    )
                    self._audit_entries.append(entry)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_safety_manager(
    self_coder: SelfCoder,
    state_dir: Path | str | None = None,
    auto_trigger_enabled: bool = True,
) -> SafetyManager:
    """Create a safety manager with default policy."""
    return SafetyManager(
        self_coder=self_coder,
        state_dir=state_dir,
    )


__all__ = [
    "SafetyPolicy",
    "PatchRiskAssessment",
    "ApprovalRequest",
    "RollbackTriggerEvent",
    "SafetyAuditEntry",
    "PatchRiskAssessor",
    "ApprovalGate",
    "RollbackTrigger",
    "SafetyManager",
    "create_safety_manager",
    "DEFAULT_ROLLBACK_CONFIDENCE_THRESHOLD",
    "DEFAULT_ROLLBACK_ERROR_RATE_THRESHOLD",
    "DEFAULT_ROLLBACK_LATENCY_THRESHOLD_MS",
    "DEFAULT_APPROVAL_REQUIRED_RISK_LEVEL",
]

"""Small, auditable task-lifecycle contract for the brain's core workflow.

This is state management, not a natural-language interpreter or a truth oracle.
Callers supply the goal, conditions, plan, evidence, and review decision. A result
stays unverified until reviewed; a learning proposal stays an unvalidated
candidate. See ``research/OWN_BRAIN_CORE_CHARTER.md`` for the intended boundary.
"""

from __future__ import annotations

import threading
import uuid
from copy import deepcopy
from hashlib import sha256
from typing import Any, Iterable


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _text_sequence(value: Any, label: str) -> list[str]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{label} must contain at least one item")
    result = [_required_text(item, label) for item in value]
    return result


def _sha256(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


class CognitiveCycle:
    """Record one goal → plan → delegated result → review lifecycle.

    The object deliberately does not generate or judge natural language. A
    ``review`` records caller-supplied checks; ``review_grounded`` additionally
    binds cited substrings to the recorded source and output, but still does not
    prove semantic entailment or real-world truth.
    """

    _CHECK_STATUSES = frozenset({"satisfied", "violated", "unknown"})
    _DECISIONS = frozenset({"accept", "revise", "reject"})

    def __init__(
        self,
        goal: str,
        conditions: Iterable[str],
        plan: Iterable[str],
        *,
        task_source: str | None = None,
    ) -> None:
        self._goal = _required_text(goal, "goal")
        self._conditions = _text_sequence(conditions, "condition")
        self._plan = _text_sequence(plan, "plan")
        if task_source is not None:
            task_source = _required_text(task_source, "task_source")
        self._task_source = task_source

        self._lock = threading.RLock()
        self._state = "planned"
        self._plan_revision = 0
        self._delegation: dict[str, Any] | None = None
        self._result: dict[str, Any] | None = None
        self._review: dict[str, Any] | None = None
        self._learning_candidates: list[dict[str, Any]] = []
        self._history: list[dict[str, Any]] = []

        self._bindings: dict[str, dict[str, Any]] = {}
        self._changed_binding_names: set[str] = set()
        self._steps_needing_review: list[int] = []
        self._judgment_changes: list[dict[str, Any]] = []
        self._invalidated_cycles: list[dict[str, Any]] = []
        self._reassessments: list[dict[str, Any]] = []

    @property
    def goal(self) -> str:
        return self._goal

    @property
    def conditions(self) -> list[str]:
        return list(self._conditions)

    @property
    def plan(self) -> list[str]:
        return list(self._plan)

    @property
    def task_source(self) -> str | None:
        return self._task_source

    def bind_judgment(self, name: str, judgment: Any, step_indices: Iterable[int]) -> None:
        """Link explicit plan steps to a versioned judgment snapshot.

        A later revision of that judgment invalidates the current plan/result and
        requires a caller-supplied reassessment. The binding observes revisions;
        it does not verify the source or truth of the judgment itself.
        """
        name = _required_text(name, "judgment name")
        if not callable(getattr(judgment, "snapshot", None)):
            raise ValueError("judgment must provide snapshot()")
        if not isinstance(step_indices, (list, tuple)) or not step_indices:
            raise ValueError("at least one affected plan step is required")
        indices = list(step_indices)
        if any(type(index) is not int for index in indices):
            raise ValueError("plan step indices must be integers")
        if len(set(indices)) != len(indices) or any(
            index < 0 or index >= len(self._plan) for index in indices
        ):
            raise ValueError("plan step indices must be unique and in range")

        with self._lock:
            if self._state != "planned" or self._delegation is not None:
                raise ValueError("judgments must be bound before delegation")
            if name in self._bindings:
                raise ValueError("judgment name already bound")
            current = self._read_current_judgment(judgment)
            self._bindings[name] = {
                "judgment": judgment,
                "step_indices": indices,
                "observed": current,
            }

    @staticmethod
    def _read_current_judgment(judgment: Any) -> dict[str, Any]:
        snapshot = judgment.snapshot()
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get("current"), dict):
            raise ValueError("judgment snapshot must contain a current record")
        current = snapshot["current"]
        revision = current.get("revision")
        if type(revision) is not int or revision < 0:
            raise ValueError("judgment current record needs a nonnegative revision")
        return deepcopy(current)

    def _dependency_view(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "step_indices": list(binding["step_indices"]),
                "observed": deepcopy(binding["observed"]),
            }
            for name, binding in self._bindings.items()
        }

    def _cycle_view(self) -> dict[str, Any]:
        return {
            "goal": self._goal,
            "conditions": list(self._conditions),
            "plan": list(self._plan),
            "task_source": self._task_source,
            "state": self._state,
            "plan_revision": self._plan_revision,
            "delegation": deepcopy(self._delegation),
            "result": deepcopy(self._result),
            "review": deepcopy(self._review),
            "learning_candidates": deepcopy(self._learning_candidates),
            "judgment_dependencies": self._dependency_view(),
            "steps_needing_review": list(self._steps_needing_review),
        }

    def _refresh_judgments(self) -> None:
        """Observe dependency revisions once and invalidate stale work."""
        changed: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        for name, binding in self._bindings.items():
            live = self._read_current_judgment(binding["judgment"])
            previous = binding["observed"]
            if live != previous:
                changed.append((name, deepcopy(previous), live))

        if not changed:
            return

        # Archive exactly one pre-invalidation view even when several linked
        # judgments changed in the same observation pass.
        if self._state != "needs_reassessment":
            self._invalidated_cycles.append(self._cycle_view())

        for name, previous, current in changed:
            binding = self._bindings[name]
            binding["observed"] = deepcopy(current)
            self._changed_binding_names.add(name)
            self._judgment_changes.append(
                {
                    "name": name,
                    "from": previous,
                    "to": deepcopy(current),
                    "step_indices": list(binding["step_indices"]),
                    "plan_revision": self._plan_revision,
                }
            )

        affected_steps = {
            index
            for name in self._changed_binding_names
            for index in self._bindings[name]["step_indices"]
        }
        self._steps_needing_review = sorted(affected_steps)
        self._state = "needs_reassessment"
        if self._result is not None:
            self._result["status"] = "needs_reassessment"
        if self._review is not None:
            self._review["validity"] = "needs_reassessment"
        for candidate in self._learning_candidates:
            candidate["status"] = "needs_reassessment"
        if self._delegation is not None:
            self._delegation["status"] = "invalidated"

    def delegate(self, worker: str, task: str) -> str:
        """Record a delegation and return a correlation ID (not authentication)."""
        worker = _required_text(worker, "worker")
        task = _required_text(task, "delegated task")
        with self._lock:
            self._refresh_judgments()
            if self._state != "planned":
                raise ValueError("only a current plan can be delegated")
            delegation_id = uuid.uuid4().hex
            self._delegation = {
                "delegation_id": delegation_id,
                "worker": worker,
                "task": task,
                "plan_revision": self._plan_revision,
                "judgment_revisions": {
                    name: binding["observed"]["revision"]
                    for name, binding in self._bindings.items()
                },
                "status": "pending",
            }
            self._result = None
            self._review = None
            self._state = "delegated"
            return delegation_id

    def receive(self, output: str, source: str, *, delegation_id: str | None = None) -> None:
        """Record a delegated result without treating it as a verified judgment."""
        output = _required_text(output, "result output")
        source = _required_text(source, "result source")
        with self._lock:
            self._refresh_judgments()
            if self._state != "delegated" or self._delegation is None:
                raise ValueError("a current delegation is required")
            if self._bindings and delegation_id is None:
                raise ValueError("linked cycles require a delegation ID")
            if delegation_id is not None:
                if not isinstance(delegation_id, str) or not delegation_id:
                    raise ValueError("delegation ID must be nonempty text")
                if delegation_id != self._delegation["delegation_id"]:
                    raise ValueError("delegation ID does not match the current plan")
            if self._delegation["plan_revision"] != self._plan_revision:
                raise ValueError("delegation belongs to an obsolete plan revision")
            for name, binding in self._bindings.items():
                if self._delegation["judgment_revisions"].get(name) != binding["observed"]["revision"]:
                    raise ValueError("delegation belongs to an obsolete judgment revision")

            self._result = {
                "output": output,
                "source": source,
                "delegation_id": self._delegation["delegation_id"],
                "plan_revision": self._plan_revision,
                "status": "awaiting_review",
            }
            self._delegation["status"] = "received"
            self._state = "awaiting_review"

    def _validate_decision_and_checks(self, decision: str, checks: Any) -> list[str]:
        if not isinstance(decision, str) or decision not in self._DECISIONS:
            raise ValueError("decision must be accept, revise, or reject")
        if not isinstance(checks, (list, tuple)) or len(checks) != len(self._conditions):
            raise ValueError("one explicit check is required for every condition")
        statuses = list(checks)
        if any(
            not isinstance(status, str) or status not in self._CHECK_STATUSES
            for status in statuses
        ):
            raise ValueError("each condition check must be satisfied, violated, or unknown")
        if decision == "accept" and any(status != "satisfied" for status in statuses):
            raise ValueError("accept requires every condition to be marked satisfied")
        return statuses

    @staticmethod
    def _validate_evidence(evidence: Any) -> list[str]:
        if not isinstance(evidence, (list, tuple)) or not evidence:
            raise ValueError("at least one review evidence reference is required")
        return [_required_text(item, "review evidence") for item in evidence]

    def _review_identity_unlocked(self) -> dict[str, Any]:
        if self._result is None or self._delegation is None:
            raise ValueError("a received result is required")
        return {
            "plan_revision": self._plan_revision,
            "delegation_id": self._delegation["delegation_id"],
            "result_source": self._result["source"],
            "output_sha256": _sha256(self._result["output"]),
            "task_source_sha256": _sha256(self._task_source or ""),
            "judgment_revisions": {
                name: binding["observed"]["revision"]
                for name, binding in self._bindings.items()
            },
        }

    def review_identity(self) -> dict[str, Any]:
        """Return the current result identity required for anchored review."""
        with self._lock:
            self._refresh_judgments()
            if self._state != "awaiting_review":
                raise ValueError("only an unreviewed current result can be reviewed")
            return deepcopy(self._review_identity_unlocked())

    def _record_review(
        self,
        decision: str,
        statuses: list[str],
        *,
        rationale: str,
        evidence: list[Any],
        target: dict[str, Any] | None,
        anchor_presence_verified: bool,
        condition_details: list[dict[str, Any]] | None = None,
    ) -> None:
        self._review = {
            "decision": decision,
            "condition_checks": list(statuses),
            "condition_details": deepcopy(condition_details or []),
            "evidence": deepcopy(evidence),
            "rationale": rationale,
            "target": deepcopy(target),
            "anchor_presence_verified": anchor_presence_verified,
            "semantic_entailment_verified": False,
            "world_truth_verified": False,
            "validity": "current",
            "plan_revision": self._plan_revision,
        }
        if self._result is not None:
            self._result["status"] = "reviewed"
        if self._delegation is not None:
            self._delegation["status"] = "reviewed"
        self._state = "reviewed"

    def review(
        self,
        decision: str,
        condition_checks: list[str],
        evidence: list[str],
        rationale: str,
    ) -> dict[str, Any]:
        """Record explicit caller-supplied checks for a result.

        This legacy form does not bind evidence text to source/output. When a task
        source was supplied, use ``review_grounded`` instead.
        """
        rationale = _required_text(rationale, "review rationale")
        with self._lock:
            self._refresh_judgments()
            if self._task_source is not None:
                raise ValueError("source-bound cycles require review_grounded()")
            if self._state != "awaiting_review":
                raise ValueError("an unreviewed result is required")
            statuses = self._validate_decision_and_checks(decision, condition_checks)
            checked_evidence = self._validate_evidence(evidence)
            self._refresh_judgments()
            if self._state != "awaiting_review":
                raise ValueError("judgment changed while the result was being reviewed")
            self._record_review(
                decision,
                statuses,
                rationale=rationale,
                evidence=checked_evidence,
                target=None,
                anchor_presence_verified=False,
            )
            return deepcopy(self._review)

    def review_grounded(
        self,
        identity: dict[str, Any],
        decision: str,
        condition_checks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Check exact quote presence and bind the review to the current result.

        Matching quotes prove only that the cited substrings occur in the supplied
        source and output. This method does not establish their semantic relation.
        """
        with self._lock:
            self._refresh_judgments()
            if self._task_source is None:
                raise ValueError("grounded review requires a recorded task source")
            if self._state != "awaiting_review":
                raise ValueError("an unreviewed current result is required")
            current_identity = self._review_identity_unlocked()
            if not isinstance(identity, dict) or identity != current_identity:
                raise ValueError("review identity does not match the current result")
            statuses = self._validate_decision_and_checks(
                decision,
                [
                    item.get("status") if isinstance(item, dict) else None
                    for item in condition_checks
                ]
                if isinstance(condition_checks, (list, tuple))
                else condition_checks,
            )
            expected_keys = {
                "condition_index",
                "status",
                "source_quote",
                "output_quote",
                "rationale",
            }
            details: list[dict[str, Any]] = []
            for expected_index, item in enumerate(condition_checks):
                if not isinstance(item, dict) or set(item) != expected_keys:
                    raise ValueError("each grounded check must contain the exact required fields")
                index = item["condition_index"]
                if type(index) is not int or index != expected_index:
                    raise ValueError("condition checks must be complete and in source order")
                source_quote = _required_text(item["source_quote"], "source quote")
                output_quote = _required_text(item["output_quote"], "output quote")
                rationale = _required_text(item["rationale"], "check rationale")
                if source_quote not in self._task_source:
                    raise ValueError("source quote is absent from the recorded task")
                if output_quote not in self._result["output"]:
                    raise ValueError("output quote is absent from the recorded result")
                details.append(
                    {
                        "condition_index": index,
                        "status": statuses[index],
                        "source_quote": source_quote,
                        "output_quote": output_quote,
                        "rationale": rationale,
                    }
                )

            # Re-read just before commit so a concurrently updated judgment cannot
            # silently bless a review against an obsolete plan.
            self._refresh_judgments()
            if self._state != "awaiting_review" or self._review_identity_unlocked() != current_identity:
                raise ValueError("result or judgment changed while the review was being checked")
            evidence = [
                {"source_quote": item["source_quote"], "output_quote": item["output_quote"]}
                for item in details
            ]
            rationale = "; ".join(item["rationale"] for item in details)
            self._record_review(
                decision,
                statuses,
                rationale=rationale,
                evidence=evidence,
                target=current_identity,
                anchor_presence_verified=True,
                condition_details=details,
            )
            return deepcopy(self._review)

    def revise_plan(self, plan: Iterable[str], reason: str) -> None:
        """Preserve a reviewed attempt, then start a new plan revision."""
        new_plan = _text_sequence(plan, "plan")
        reason = _required_text(reason, "revision reason")
        with self._lock:
            self._refresh_judgments()
            if self._state != "reviewed" or self._review is None or self._review["decision"] != "revise":
                raise ValueError("a revise decision is required before changing the plan")
            if self._bindings and len(new_plan) != len(self._plan):
                raise ValueError("linked plan shape must remain stable across revisions")
            if self._bindings and any(
                index >= len(new_plan)
                for binding in self._bindings.values()
                for index in binding["step_indices"]
            ):
                raise ValueError("revised plan no longer contains a linked step")

            self._history.append({"reason": reason, "cycle": self._cycle_view()})
            self._plan = new_plan
            self._plan_revision += 1
            self._delegation = None
            self._result = None
            self._review = None
            self._state = "planned"
            self._steps_needing_review = []

    def replan_after_judgment_change(self, plan: Iterable[str], reason: str) -> None:
        """Reassess a changed dependency without silently re-approving old work."""
        new_plan = _text_sequence(plan, "plan")
        reason = _required_text(reason, "reassessment reason")
        with self._lock:
            self._refresh_judgments()
            if self._state != "needs_reassessment":
                raise ValueError("a changed linked judgment must be reassessed first")
            if not self._bindings or len(new_plan) != len(self._plan):
                raise ValueError("reassessment must preserve the linked plan shape")
            if any(
                index >= len(new_plan)
                for binding in self._bindings.values()
                for index in binding["step_indices"]
            ):
                raise ValueError("reassessment plan no longer contains a linked step")

            self._reassessments.append(
                {
                    "reason": reason,
                    "reviewed_step_indices": list(self._steps_needing_review),
                    "previous_plan_revision": self._plan_revision,
                    "new_plan": list(new_plan),
                    "judgment_changes_seen": len(self._judgment_changes),
                }
            )
            self._plan = new_plan
            self._plan_revision += 1
            self._delegation = None
            self._result = None
            self._review = None
            self._state = "planned"
            self._changed_binding_names.clear()
            self._steps_needing_review = []

    def propose_learning(self, lesson: str, scope: str) -> dict[str, Any]:
        """Store a candidate from an accepted review; do not call it learning."""
        lesson = _required_text(lesson, "learning candidate")
        scope = _required_text(scope, "candidate scope")
        with self._lock:
            self._refresh_judgments()
            if (
                self._state != "reviewed"
                or self._review is None
                or self._review["decision"] != "accept"
            ):
                raise ValueError("only an accepted current review can propose a candidate")
            candidate = {
                "lesson": lesson,
                "scope": scope,
                "status": "unvalidated_candidate",
                "basis_plan_revision": self._plan_revision,
                "basis_review": deepcopy(self._review),
                "ability_improvement_proven": False,
            }
            self._learning_candidates.append(candidate)
            return deepcopy(candidate)

    def snapshot(self) -> dict[str, Any]:
        """Return an isolated snapshot and observe linked judgment revisions."""
        with self._lock:
            self._refresh_judgments()
            result = self._cycle_view()
            result.update(
                {
                    "history": deepcopy(self._history),
                    "invalidated_cycles": deepcopy(self._invalidated_cycles),
                    "reassessments": deepcopy(self._reassessments),
                    "judgment_changes": deepcopy(self._judgment_changes),
                }
            )
            return deepcopy(result)

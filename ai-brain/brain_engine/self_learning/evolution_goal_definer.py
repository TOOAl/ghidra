#!/usr/bin/env python3
"""
Phase 12: Evolution Goal Definer.

Defines measurable evolution goals for the brain's self-improvement.
Without clear goals, evolution is aimless. This module defines what
"improvement" means in concrete, measurable terms.

Goal categories:
  - Analysis quality: confidence, accuracy, completeness of RE analysis
  - Performance: latency, throughput, error rate
  - Self-modification: patch success rate, rollback rate
  - Knowledge: versions created, sync success, persistence reliability

Design principles:
  - Measurable: every goal has concrete metrics and thresholds
  - Hierarchical: goals can have sub-goals
  - Trackable: progress toward each goal is recorded
  - Adaptive: goals can be adjusted based on progress
  - Pure Python standard library
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CONFIDENCE_GOAL: float = 0.85
DEFAULT_MAX_LATENCY_MS: float = 100.0
DEFAULT_MAX_ERROR_RATE: float = 0.05
DEFAULT_MIN_PATCH_SUCCESS_RATE: float = 0.9


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class EvolutionGoal:
    """A measurable evolution goal."""

    goal_id: str
    name: str
    description: str
    category: str  # "analysis", "performance", "self_modification", "knowledge"
    target_value: float
    current_value: float
    unit: str  # e.g. "confidence", "ms", "rate", "count"
    direction: str  # "higher_is_better" or "lower_is_better"
    achieved: bool = False
    target_date: float | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    progress_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "target_value": self.target_value,
            "current_value": self.current_value,
            "unit": self.unit,
            "direction": self.direction,
            "achieved": self.achieved,
            "target_date": self.target_date,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "progress_history": list(self.progress_history),
        }

    def update_progress(self, new_value: float) -> None:
        """Update current value and check if goal is achieved."""
        self.current_value = new_value
        self.updated_at = time.time()

        self.progress_history.append(
            {"timestamp": self.updated_at, "value": new_value}
        )
        if len(self.progress_history) > 100:
            self.progress_history = self.progress_history[-100:]

        if self.direction == "higher_is_better":
            self.achieved = new_value >= self.target_value
        else:
            self.achieved = new_value <= self.target_value

    def progress_percent(self) -> float:
        """Return progress toward goal (0.0 to 100.0)."""
        if self.direction == "higher_is_better":
            if self.target_value <= 0:
                return 100.0
            return min(100.0, (self.current_value / self.target_value) * 100.0)
        else:
            if self.target_value <= 0:
                return 100.0 if self.current_value == 0 else 0.0
            return max(0.0, (1.0 - self.current_value / self.target_value) * 100.0)


@dataclass
class GoalSet:
    """A collection of evolution goals."""

    goals: dict[str, EvolutionGoal] = field(default_factory=dict)

    def add_goal(self, goal: EvolutionGoal) -> None:
        self.goals[goal.goal_id] = goal

    def get_goal(self, goal_id: str) -> EvolutionGoal | None:
        return self.goals.get(goal_id)

    def get_achieved_count(self) -> int:
        return sum(1 for g in self.goals.values() if g.achieved)

    def get_total_count(self) -> int:
        return len(self.goals)

    def get_overall_progress(self) -> float:
        """Return average progress across all goals (0.0 to 100.0)."""
        if not self.goals:
            return 0.0
        return sum(g.progress_percent() for g in self.goals.values()) / len(self.goals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_goals": self.get_total_count(),
            "achieved_goals": self.get_achieved_count(),
            "overall_progress": self.get_overall_progress(),
            "goals": {k: v.to_dict() for k, v in self.goals.items()},
        }


# ---------------------------------------------------------------------------
# Evolution Goal Definer
# ---------------------------------------------------------------------------


class EvolutionGoalDefiner:
    """Defines and tracks evolution goals for the brain."""

    def __init__(self, state_dir: Path | str) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._goal_set = GoalSet()
        self._goals_path = self.state_dir / "evolution_goals.json"

        self._initialize_default_goals()
        self._load_goals()

    def _initialize_default_goals(self) -> None:
        """Initialize default evolution goals."""
        self._goal_set.add_goal(
            EvolutionGoal(
                goal_id="analysis_confidence",
                name="Analysis Confidence",
                description="Average confidence of binary analysis results",
                category="analysis",
                target_value=DEFAULT_CONFIDENCE_GOAL,
                current_value=0.5,
                unit="confidence",
                direction="higher_is_better",
            )
        )
        self._goal_set.add_goal(
            EvolutionGoal(
                goal_id="max_latency",
                name="Maximum Analysis Latency",
                description="Maximum acceptable latency for binary analysis",
                category="performance",
                target_value=DEFAULT_MAX_LATENCY_MS,
                current_value=500.0,
                unit="ms",
                direction="lower_is_better",
            )
        )
        self._goal_set.add_goal(
            EvolutionGoal(
                goal_id="max_error_rate",
                name="Maximum Error Rate",
                description="Maximum acceptable error rate in analysis",
                category="performance",
                target_value=DEFAULT_MAX_ERROR_RATE,
                current_value=0.2,
                unit="rate",
                direction="lower_is_better",
            )
        )
        self._goal_set.add_goal(
            EvolutionGoal(
                goal_id="patch_success_rate",
                name="Patch Success Rate",
                description="Percentage of self-generated patches that are kept",
                category="self_modification",
                target_value=DEFAULT_MIN_PATCH_SUCCESS_RATE,
                current_value=0.5,
                unit="rate",
                direction="higher_is_better",
            )
        )

    def _load_goals(self) -> None:
        """Load goals from disk."""
        try:
            if self._goals_path.exists():
                data = json.loads(self._goals_path.read_text(encoding="utf-8"))
                for gid, gdata in data.get("goals", {}).items():
                    goal = EvolutionGoal(
                        goal_id=gdata.get("goal_id", gid),
                        name=gdata.get("name", ""),
                        description=gdata.get("description", ""),
                        category=gdata.get("category", "general"),
                        target_value=gdata.get("target_value", 0.0),
                        current_value=gdata.get("current_value", 0.0),
                        unit=gdata.get("unit", ""),
                        direction=gdata.get("direction", "higher_is_better"),
                        achieved=gdata.get("achieved", False),
                        target_date=gdata.get("target_date"),
                        created_at=gdata.get("created_at", time.time()),
                        updated_at=gdata.get("updated_at", time.time()),
                        progress_history=gdata.get("progress_history", []),
                    )
                    self._goal_set.add_goal(goal)
        except Exception:
            pass

    def _save_goals(self) -> None:
        """Save goals to disk."""
        try:
            data = {"goals": {k: v.to_dict() for k, v in self._goal_set.goals.items()}}
            self._goals_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Goal management
    # ------------------------------------------------------------------

    def get_goal(self, goal_id: str) -> EvolutionGoal | None:
        """Get a specific goal."""
        with self._lock:
            return self._goal_set.get_goal(goal_id)

    def get_all_goals(self) -> dict[str, EvolutionGoal]:
        """Get all goals."""
        with self._lock:
            return dict(self._goal_set.goals)

    def add_goal(self, goal: EvolutionGoal) -> None:
        """Add a new goal."""
        with self._lock:
            self._goal_set.add_goal(goal)
            self._save_goals()

    def update_goal_progress(self, goal_id: str, new_value: float) -> bool:
        """Update progress for a specific goal."""
        with self._lock:
            goal = self._goal_set.get_goal(goal_id)
            if goal is None:
                return False
            goal.update_progress(new_value)
            self._save_goals()
            return True

    def check_all_goals(self) -> dict[str, bool]:
        """Check which goals are achieved."""
        with self._lock:
            return {gid: g.achieved for gid, g in self._goal_set.goals.items()}

    def get_goal_set_dict(self) -> dict[str, Any]:
        """Get goal set as dictionary."""
        with self._lock:
            return self._goal_set.to_dict()

    def are_all_goals_achieved(self) -> bool:
        """Return True if all goals are achieved."""
        with self._lock:
            return self._goal_set.get_achieved_count() == self._goal_set.get_total_count() and self._goal_set.get_total_count() > 0

    # ------------------------------------------------------------------
    # Integration with evolution pipeline
    # ------------------------------------------------------------------

    def update_from_quality_metrics(
        self,
        avg_confidence: float,
        avg_latency_ms: float,
        avg_error_rate: float,
        patch_success_rate: float,
    ) -> None:
        """Update goals from real quality metrics."""
        with self._lock:
            self.update_goal_progress("analysis_confidence", avg_confidence)
            self.update_goal_progress("max_latency", avg_latency_ms)
            self.update_goal_progress("max_error_rate", avg_error_rate)
            self.update_goal_progress("patch_success_rate", patch_success_rate)
            self._save_goals()


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_evolution_goal_definer(
    state_dir: Path | str,
) -> EvolutionGoalDefiner:
    """Create an evolution goal definer."""
    return EvolutionGoalDefiner(state_dir=state_dir)


__all__ = [
    "EvolutionGoal",
    "GoalSet",
    "EvolutionGoalDefiner",
    "create_evolution_goal_definer",
    "DEFAULT_CONFIDENCE_GOAL",
    "DEFAULT_MAX_LATENCY_MS",
    "DEFAULT_MAX_ERROR_RATE",
    "DEFAULT_MIN_PATCH_SUCCESS_RATE",
]

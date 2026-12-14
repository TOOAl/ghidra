#!/usr/bin/env python3
"""
Phase 11: Generation Tracker.

Tracks brain versions across evolution cycles (v1.0 -> v1.1 -> v1.2 ...).
Records cumulative improvements, rollback history, and generation metadata
so the brain can understand its own evolutionary trajectory.

Design principles:
  - Semantic versioning: major.minor.patch for brain generations
  - Immutable generation records: once recorded, never modified
  - Rollback tracking: records when and why rollbacks occurred
  - Persistence: generation history saved to disk for cross-session continuity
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

DEFAULT_INITIAL_VERSION: str = "1.0.0"
MAX_GENERATION_HISTORY: int = 100


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class GenerationRecord:
    """A single generation of the brain."""

    version: str  # e.g. "1.0.0"
    timestamp: float
    description: str
    parent_version: str | None
    changes_applied: list[str] = field(default_factory=list)
    performance_before: dict[str, float] = field(default_factory=dict)
    performance_after: dict[str, float] = field(default_factory=dict)
    rollback_performed: bool = False
    rollback_reason: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)  # key -> file path

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "timestamp": self.timestamp,
            "description": self.description,
            "parent_version": self.parent_version,
            "changes_applied": list(self.changes_applied),
            "performance_before": dict(self.performance_before),
            "performance_after": dict(self.performance_after),
            "rollback_performed": self.rollback_performed,
            "rollback_reason": self.rollback_reason,
            "metrics": dict(self.metrics),
            "artifacts": dict(self.artifacts),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> GenerationRecord:
        return GenerationRecord(
            version=d.get("version", "1.0.0"),
            timestamp=d.get("timestamp", time.time()),
            description=d.get("description", ""),
            parent_version=d.get("parent_version"),
            changes_applied=d.get("changes_applied", []),
            performance_before=d.get("performance_before", {}),
            performance_after=d.get("performance_after", {}),
            rollback_performed=d.get("rollback_performed", False),
            rollback_reason=d.get("rollback_reason"),
            metrics=d.get("metrics", {}),
            artifacts=d.get("artifacts", {}),
        )


@dataclass
class EvolutionSummary:
    """Summary of overall evolutionary progress."""

    current_version: str
    total_generations: int
    successful_generations: int
    rollback_count: int
    total_improvement: float  # cumulative performance delta
    first_generation_time: float | None
    last_generation_time: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_version": self.current_version,
            "total_generations": self.total_generations,
            "successful_generations": self.successful_generations,
            "rollback_count": self.rollback_count,
            "total_improvement": self.total_improvement,
            "first_generation_time": self.first_generation_time,
            "last_generation_time": self.last_generation_time,
        }


# ---------------------------------------------------------------------------
# Version utilities
# ---------------------------------------------------------------------------


def parse_version(version_str: str) -> tuple[int, int, int]:
    """Parse a semantic version string into (major, minor, patch)."""
    parts = version_str.strip().split(".")
    major = int(parts[0]) if len(parts) > 0 else 0
    minor = int(parts[1]) if len(parts) > 1 else 0
    patch = int(parts[2]) if len(parts) > 2 else 0
    return (major, minor, patch)


def format_version(major: int, minor: int, patch: int) -> str:
    """Format version components into a string."""
    return f"{major}.{minor}.{patch}"


def bump_patch(version_str: str) -> str:
    """Bump the patch version (e.g. 1.0.0 -> 1.0.1)."""
    major, minor, patch = parse_version(version_str)
    return format_version(major, minor, patch + 1)


def bump_minor(version_str: str) -> str:
    """Bump the minor version (e.g. 1.0.0 -> 1.1.0)."""
    major, minor, patch = parse_version(version_str)
    return format_version(major, minor + 1, 0)


def bump_major(version_str: str) -> str:
    """Bump the major version (e.g. 1.0.0 -> 2.0.0)."""
    major, minor, patch = parse_version(version_str)
    return format_version(major + 1, 0, 0)


# ---------------------------------------------------------------------------
# Generation Tracker
# ---------------------------------------------------------------------------


class GenerationTracker:
    """Tracks brain generations and evolutionary progress."""

    def __init__(
        self,
        state_dir: Path | str,
        initial_version: str = DEFAULT_INITIAL_VERSION,
        max_history: int = MAX_GENERATION_HISTORY,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.initial_version = initial_version
        self.max_history = max(1, max_history)

        self._lock = threading.RLock()
        self._generations: list[GenerationRecord] = []
        self._current_version = initial_version
        self._counter = [0]

        self._generations_path = self.state_dir / "generations.json"
        self._current_version_path = self.state_dir / "current_version.txt"

        self._load_state()

    def _load_state(self) -> None:
        """Load generation history from disk."""
        try:
            if self._generations_path.exists():
                data = json.loads(self._generations_path.read_text(encoding="utf-8"))
                self._generations = [
                    GenerationRecord.from_dict(g) for g in data.get("generations", [])
                ]
                if self._generations:
                    self._current_version = self._generations[-1].version
        except Exception:
            pass

        try:
            if self._current_version_path.exists():
                saved = self._current_version_path.read_text(encoding="utf-8").strip()
                if saved:
                    self._current_version = saved
        except Exception:
            pass

    def _save_state(self) -> None:
        """Save generation history to disk."""
        try:
            data = {
                "generations": [g.to_dict() for g in self._generations],
                "current_version": self._current_version,
            }
            self._generations_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self._current_version_path.write_text(
                self._current_version, encoding="utf-8"
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Generation management
    # ------------------------------------------------------------------

    def current_version(self) -> str:
        """Return the current brain version."""
        with self._lock:
            return self._current_version

    def next_patch_version(self) -> str:
        """Return the next patch version without creating a record."""
        with self._lock:
            return bump_patch(self._current_version)

    def next_minor_version(self) -> str:
        """Return the next minor version without creating a record."""
        with self._lock:
            return bump_minor(self._current_version)

    def record_generation(
        self,
        description: str,
        changes_applied: list[str] | None = None,
        performance_before: dict[str, float] | None = None,
        performance_after: dict[str, float] | None = None,
        rollback_performed: bool = False,
        rollback_reason: str | None = None,
        metrics: dict[str, float] | None = None,
        artifacts: dict[str, str] | None = None,
        version_bump: str = "patch",  # "patch", "minor", "major"
    ) -> GenerationRecord:
        """Record a new generation.

        Args:
            description: Human-readable description of this generation
            changes_applied: List of change descriptions
            performance_before: Performance metrics before this generation
            performance_after: Performance metrics after this generation
            rollback_performed: Whether a rollback was performed
            rollback_reason: Reason for rollback, if any
            metrics: Additional metrics
            artifacts: Artifact file paths
            version_bump: Type of version bump (patch/minor/major)

        Returns:
            The created GenerationRecord
        """
        with self._lock:
            # Determine new version
            if version_bump == "major":
                new_version = bump_major(self._current_version)
            elif version_bump == "minor":
                new_version = bump_minor(self._current_version)
            else:
                new_version = bump_patch(self._current_version)

            record = GenerationRecord(
                version=new_version,
                timestamp=time.time(),
                description=description,
                parent_version=self._current_version,
                changes_applied=changes_applied or [],
                performance_before=performance_before or {},
                performance_after=performance_after or {},
                rollback_performed=rollback_performed,
                rollback_reason=rollback_reason,
                metrics=metrics or {},
                artifacts=artifacts or {},
            )

            self._generations.append(record)
            self._current_version = new_version

            # Enforce max history
            if len(self._generations) > self.max_history:
                self._generations = self._generations[-self.max_history:]

            self._save_state()
            return record

    def rollback_to_previous(self, reason: str = "") -> GenerationRecord | None:
        """Rollback to the previous generation version.

        Creates a new generation record marking the rollback.
        """
        with self._lock:
            if len(self._generations) < 2:
                return None

            previous = self._generations[-2]
            return self.record_generation(
                description=f"Rollback to {previous.version}",
                changes_applied=[f"rollback_to_{previous.version}"],
                rollback_performed=True,
                rollback_reason=reason or "Performance regression detected",
                version_bump="patch",
            )

    def get_generation(self, version: str) -> GenerationRecord | None:
        """Get a specific generation record by version."""
        with self._lock:
            for g in self._generations:
                if g.version == version:
                    return g
        return None

    def get_recent_generations(self, count: int = 10) -> list[GenerationRecord]:
        """Return recent generation records."""
        with self._lock:
            return self._generations[-count:]

    def get_evolution_summary(self) -> EvolutionSummary:
        """Return summary of evolutionary progress."""
        with self._lock:
            total = len(self._generations)
            successful = sum(
                1 for g in self._generations if not g.rollback_performed
            )
            rollbacks = sum(1 for g in self._generations if g.rollback_performed)

            # Compute total improvement from performance_after metrics
            total_improvement = 0.0
            for g in self._generations:
                if "overall_score" in g.performance_after:
                    total_improvement += g.performance_after["overall_score"]

            first_time = (
                self._generations[0].timestamp if self._generations else None
            )
            last_time = (
                self._generations[-1].timestamp if self._generations else None
            )

            return EvolutionSummary(
                current_version=self._current_version,
                total_generations=total,
                successful_generations=successful,
                rollback_count=rollbacks,
                total_improvement=round(total_improvement, 4),
                first_generation_time=first_time,
                last_generation_time=last_time,
            )

    def get_stats(self) -> dict[str, Any]:
        """Return tracker statistics."""
        summary = self.get_evolution_summary()
        return summary.to_dict()


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_generation_tracker(
    state_dir: Path | str,
    initial_version: str = DEFAULT_INITIAL_VERSION,
) -> GenerationTracker:
    """Create a generation tracker."""
    return GenerationTracker(state_dir=state_dir, initial_version=initial_version)


__all__ = [
    "GenerationRecord",
    "EvolutionSummary",
    "GenerationTracker",
    "create_generation_tracker",
    "parse_version",
    "format_version",
    "bump_patch",
    "bump_minor",
    "bump_major",
    "DEFAULT_INITIAL_VERSION",
    "MAX_GENERATION_HISTORY",
]

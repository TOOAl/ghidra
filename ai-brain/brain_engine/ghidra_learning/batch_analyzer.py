#!/usr/bin/env python3
"""
Phase 14: Batch Analyzer - Multi-File Batch Analysis.

Analyzes multiple binary files in batch mode, collecting results for
each file and providing aggregate statistics. Designed for external hard
drive deployment where users drop many specimens at once.

Design principles:
  - Sequential processing to avoid memory exhaustion on external drives
  - Progress tracking for long-running batches
  - Pure Python standard library
  - Crash-safe: continues on individual file errors
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .real_world_pipeline import (
    AnalysisResult,
    create_real_world_pipeline,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_CONCURRENT: int = 1
DEFAULT_SKIP_ERRORS: bool = True


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class BatchFileResult:
    """Result for a single file in a batch."""

    file_path: str
    file_hash: str
    status: str  # "pending", "completed", "failed", "skipped"
    results: list[AnalysisResult] = field(default_factory=list)
    error_message: str = ""
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "file_hash": self.file_hash,
            "status": self.status,
            "results": [r.to_dict() for r in self.results],
            "error_message": self.error_message,
            "latency_ms": round(self.latency_ms, 2),
        }


@dataclass
class BatchJob:
    """A batch analysis job."""

    job_id: str
    files: list[str]
    status: str = "pending"  # pending, running, completed, cancelled
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    file_results: list[BatchFileResult] = field(default_factory=list)
    overall_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "files": list(self.files),
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "file_results": [r.to_dict() for r in self.file_results],
            "overall_stats": dict(self.overall_stats),
        }

    @property
    def progress_percent(self) -> float:
        if not self.files:
            return 100.0
        completed = sum(
            1 for r in self.file_results if r.status in ("completed", "failed", "skipped")
        )
        return round((completed / len(self.files)) * 100.0, 2)


@dataclass
class BatchStats:
    """Aggregate batch statistics."""

    total_jobs: int = 0
    completed_jobs: int = 0
    failed_jobs: int = 0
    total_files: int = 0
    total_files_completed: int = 0
    total_files_failed: int = 0
    avg_confidence: float = 0.0
    avg_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_jobs": self.total_jobs,
            "completed_jobs": self.completed_jobs,
            "failed_jobs": self.failed_jobs,
            "total_files": self.total_files,
            "total_files_completed": self.total_files_completed,
            "total_files_failed": self.total_files_failed,
            "avg_confidence": round(self.avg_confidence, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
        }


# ---------------------------------------------------------------------------
# Batch Analyzer
# ---------------------------------------------------------------------------


class BatchAnalyzer:
    """Analyzes multiple binary files in batch mode."""

    def __init__(
        self,
        state_dir: Path | str,
        project_root: Path | str | None = None,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
        skip_errors: bool = DEFAULT_SKIP_ERRORS,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.project_root = Path(project_root or Path.cwd())

        self.max_concurrent = max(1, max_concurrent)
        self.skip_errors = skip_errors

        self.pipeline = create_real_world_pipeline(
            state_dir=self.state_dir,
            project_root=self.project_root,
        )

        self._lock = threading.RLock()
        self._jobs: dict[str, BatchJob] = {}
        self._counter = [0]
        self._job_callbacks: list[Callable[[BatchJob], None]] = []

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"batch_{self._counter[0]:06d}"

    # ------------------------------------------------------------------
    # Job management
    # ------------------------------------------------------------------

    def create_job(
        self,
        file_paths: list[str],
        analysis_types: list[str] | None = None,
    ) -> str:
        """Create a new batch analysis job.

        Returns the job_id.
        """
        with self._lock:
            job_id = self._next_id()
            job = BatchJob(
                job_id=job_id,
                files=list(file_paths),
            )
            self._jobs[job_id] = job

            # Start processing in background thread
            thread = threading.Thread(
                target=self._process_job,
                args=(job_id, analysis_types),
                daemon=True,
            )
            thread.start()

            return job_id

    def get_job(self, job_id: str) -> BatchJob | None:
        """Get a batch job by ID."""
        with self._lock:
            return self._jobs.get(job_id)

    def get_all_jobs(self) -> list[BatchJob]:
        """Get all batch jobs."""
        with self._lock:
            return list(self._jobs.values())

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a pending/running job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status not in ("pending", "running"):
                return False
            job.status = "cancelled"
            return True

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def _process_job(
        self,
        job_id: str,
        analysis_types: list[str] | None = None,
    ) -> None:
        """Process all files in a batch job (runs in background thread)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = "running"
            job.started_at = time.time()
            self._notify_job_callbacks(job)

        file_results: list[BatchFileResult] = []

        for file_path in job.files:
            if job.status == "cancelled":
                break

            start_time = time.time()
            result = BatchFileResult(
                file_path=file_path,
                file_hash="",
                status="pending",
            )

            try:
                path = Path(file_path)
                if not path.exists():
                    result.status = "failed"
                    result.error_message = "File not found"
                    result.latency_ms = (time.time() - start_time) * 1000.0
                    file_results.append(result)
                    with self._lock:
                        job.file_results = file_results
                        self._notify_job_callbacks(job)
                    continue

                # Compute hash
                result.file_hash = self._compute_file_hash(path)

                # Run analysis
                analyses = self.pipeline.analyze_binary(
                    file_path=path,
                    analysis_types=analysis_types,
                )

                result.results = analyses
                result.status = "completed" if analyses else "failed"
                if not analyses:
                    result.error_message = "No analysis results produced"

                # Save to knowledge persistence
                for analysis in analyses:
                    self.pipeline.save_analysis_result(analysis)

            except Exception as e:
                if self.skip_errors:
                    result.status = "failed"
                    result.error_message = str(e)
                else:
                    raise
            finally:
                result.latency_ms = (time.time() - start_time) * 1000.0
                file_results.append(result)

            with self._lock:
                job.file_results = file_results
                self._notify_job_callbacks(job)

        # Finalize job
        with self._lock:
            job.status = "completed"
            job.completed_at = time.time()
            job.file_results = file_results
            job.overall_stats = self._compute_job_stats(file_results)
            self._notify_job_callbacks(job)

    def _compute_job_stats(
        self, file_results: list[BatchFileResult]
    ) -> dict[str, Any]:
        """Compute aggregate stats for a job."""
        completed = [r for r in file_results if r.status == "completed"]
        failed = [r for r in file_results if r.status == "failed"]

        all_analyses: list[AnalysisResult] = []
        for r in completed:
            all_analyses.extend(r.results)

        if all_analyses:
            avg_conf = sum(r.confidence for r in all_analyses) / len(all_analyses)
            avg_lat = sum(r.latency_ms for r in all_analyses) / len(all_analyses)
        else:
            avg_conf = 0.0
            avg_lat = 0.0

        return {
            "total_files": len(file_results),
            "completed_files": len(completed),
            "failed_files": len(failed),
            "total_analyses": len(all_analyses),
            "avg_confidence": round(avg_conf, 4),
            "avg_latency_ms": round(avg_lat, 2),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_file_hash(file_path: Path) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    def get_stats(self) -> BatchStats:
        """Return aggregate batch statistics."""
        with self._lock:
            jobs = list(self._jobs.values())
            total_files = sum(len(j.files) for j in jobs)
            total_completed = sum(
                1 for j in jobs for r in j.file_results if r.status == "completed"
            )
            total_failed = sum(
                1 for j in jobs for r in j.file_results if r.status == "failed"
            )

            all_confs: list[float] = []
            all_lats: list[float] = []
            for j in jobs:
                for r in j.file_results:
                    for a in r.results:
                        all_confs.append(a.confidence)
                        all_lats.append(a.latency_ms)

            avg_conf = sum(all_confs) / len(all_confs) if all_confs else 0.0
            avg_lat = sum(all_lats) / len(all_lats) if all_lats else 0.0

            return BatchStats(
                total_jobs=len(jobs),
                completed_jobs=sum(1 for j in jobs if j.status == "completed"),
                failed_jobs=sum(1 for j in jobs if j.status == "failed"),
                total_files=total_files,
                total_files_completed=total_completed,
                total_files_failed=total_failed,
                avg_confidence=avg_conf,
                avg_latency_ms=avg_lat,
            )

    def register_job_callback(
        self, callback: Callable[[BatchJob], None]
    ) -> None:
        """Register a callback invoked when a job is updated."""
        self._job_callbacks.append(callback)

    def _notify_job_callbacks(self, job: BatchJob) -> None:
        for cb in self._job_callbacks:
            try:
                cb(job)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_batch_analyzer(
    state_dir: Path | str,
    project_root: Path | str | None = None,
) -> BatchAnalyzer:
    """Create a batch analyzer."""
    return BatchAnalyzer(state_dir=state_dir, project_root=project_root)


__all__ = [
    "BatchFileResult",
    "BatchJob",
    "BatchStats",
    "BatchAnalyzer",
    "create_batch_analyzer",
    "DEFAULT_MAX_CONCURRENT",
    "DEFAULT_SKIP_ERRORS",
]

#!/usr/bin/env python3
"""
Phase 12: Real World Pipeline.

Connects Ghidra reverse engineering analysis modules (dataflow_analyzer,
decompiler, type_recovery, obfuscation_detector) to the self-evaluation and
evolution loop. This creates a real-world feedback loop where the brain
analyzes actual binaries, measures its own analysis quality, and evolves
based on real results.

Pipeline:
  Binary → Disassembly → Dataflow Analysis → Type Recovery → Decompilation
    → Quality Metrics → Self-Evaluator → Evolution Pipeline
    → Improved Analysis → Better Binary Understanding

Design principles:
  - Real binary analysis: operates on actual PE/ELF files
  - Quality metrics: confidence, completeness, accuracy of analysis
  - Evolution driven by real results: better analysis → better evolution
  - Pure Python standard library
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..self_learning.closed_loop_evolution import (
    create_closed_loop_evolution,
)
from ..self_learning.external_feedback_loop import (
    ExternalFeedbackLoop,
    create_external_feedback_loop,
)
from ..self_learning.performance_feedback import create_feedback_collector
from .dataflow_analyzer import (
    analyze_dataflow,
    create_dataflow_analyzer,
)
from .decompiler import create_decompiler
from .decompiler import decompile_code as decompile
from .external_storage import KnowledgePersistenceManager
from .ghidra_connector import (
    create_ghidra_connector,
)
from .type_recovery import (
    create_type_recovery,
    recover_types_from_instructions,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_ANALYSIS_CONFIDENCE_THRESHOLD: float = 0.6
DEFAULT_QUALITY_SAMPLES: int = 20


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class AnalysisResult:
    """Result of analyzing a single binary."""

    file_path: str
    file_hash: str
    analysis_type: str  # "disassembly", "dataflow", "type_recovery", "decompile"
    confidence: float  # 0.0 to 1.0
    completeness: float  # 0.0 to 1.0
    accuracy: float  # 0.0 to 1.0
    latency_ms: float
    timestamp: float = field(default_factory=time.time)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "file_hash": self.file_hash,
            "analysis_type": self.analysis_type,
            "confidence": self.confidence,
            "completeness": self.completeness,
            "accuracy": self.accuracy,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp,
            "details": dict(self.details),
        }


@dataclass
class QualityMetrics:
    """Aggregate quality metrics across multiple analyses."""

    avg_confidence: float
    avg_completeness: float
    avg_accuracy: float
    avg_latency_ms: float
    total_analyses: int
    successful_analyses: int
    failed_analyses: int
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "avg_confidence": self.avg_confidence,
            "avg_completeness": self.avg_completeness,
            "avg_accuracy": self.avg_accuracy,
            "avg_latency_ms": self.avg_latency_ms,
            "total_analyses": self.total_analyses,
            "successful_analyses": self.successful_analyses,
            "failed_analyses": self.failed_analyses,
            "timestamp": self.timestamp,
        }

    def overall_score(self) -> float:
        """Compute overall quality score (0.0 to 1.0)."""
        return max(
            0.0,
            min(
                1.0,
                self.avg_confidence * 0.4
                + self.avg_completeness * 0.3
                + self.avg_accuracy * 0.3,
            ),
        )


# ---------------------------------------------------------------------------
# Real World Pipeline
# ---------------------------------------------------------------------------


class RealWorldPipeline:
    """Connects real binary analysis to the evolution loop.

    Analyzes actual binaries using Ghidra learning modules, measures
    analysis quality, and feeds results into the closed-loop evolution
    system for continuous improvement.
    """

    def __init__(
        self,
        state_dir: Path | str,
        project_root: Path | str | None = None,
        external_feedback_loop: ExternalFeedbackLoop | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.project_root = Path(project_root or Path.cwd())

        # Analysis modules
        self.dataflow_analyzer = create_dataflow_analyzer()
        self.decompiler = create_decompiler()
        self.type_recovery = create_type_recovery()

        # Actual Ghidra connector (falls back to pure Python if Ghidra not installed)
        self.ghidra_connector = create_ghidra_connector(
            state_dir=self.state_dir / "ghidra",
            prefer_ghidra=True,
        )

        # External feedback loop (collects quality signals from analysis)
        self.external_feedback_loop = (
            external_feedback_loop
            or create_external_feedback_loop(
                state_dir=self.state_dir / "external_feedback",
            )
        )

        # Knowledge persistence
        self.knowledge = KnowledgePersistenceManager(
            base_dir=self.state_dir / "knowledge"
        )

        # Evolution integration
        self.evolution = create_closed_loop_evolution(
            state_dir=self.state_dir / "evolution",
            project_root=self.project_root,
        )
        self.feedback = create_feedback_collector()

        # State
        self._lock = threading.RLock()
        self._analysis_history: list[AnalysisResult] = []
        self._counter = [0]

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"analysis_{self._counter[0]:06d}"

    # ------------------------------------------------------------------
    # Binary analysis
    # ------------------------------------------------------------------

    def analyze_binary(
        self,
        file_path: Path | str,
        analysis_types: list[str] | None = None,
    ) -> list[AnalysisResult]:
        """Analyze a binary file using multiple analysis modules.

        Args:
            file_path: Path to the binary file
            analysis_types: Types of analysis to run
                          ("disassembly", "dataflow", "type_recovery", "decompile")

        Returns:
            List of AnalysisResult for each analysis type
        """
        file_path = Path(file_path)
        if not file_path.exists():
            return []

        file_hash = self._compute_file_hash(file_path)
        types = analysis_types or [
            "disassembly",
            "dataflow",
            "type_recovery",
            "decompile",
        ]

        # 실제 Ghidra 사용 가능 시 우선 사용 (종합 분석)
        ghidra_result = None
        if self.ghidra_connector.is_ghidra_available():
            try:
                ghidra_result = self.ghidra_connector.analyze_binary(
                    file_path=file_path,
                    analysis_types=types,
                )
            except Exception:
                ghidra_result = None

        results: list[AnalysisResult] = []

        if (
            ghidra_result is not None
            and ghidra_result.success
            and ghidra_result.ghidra_used
        ):
            # Ghidra 결과를 AnalysisResult 리스트로 변환
            details = ghidra_result.details or {}
            funcs = details.get("functions", [])
            insts = details.get("instructions", [])

            # 디스어셈블리 결과
            results.append(
                AnalysisResult(
                    file_path=str(file_path),
                    file_hash=file_hash,
                    analysis_type="disassembly",
                    confidence=ghidra_result.confidence,
                    completeness=ghidra_result.completeness,
                    accuracy=ghidra_result.accuracy,
                    latency_ms=ghidra_result.latency_ms,
                    details={
                        "instructions": len(insts) if isinstance(insts, list) else 0,
                        "ghidra_used": True,
                        "ghidra_details": details,
                    },
                )
            )

            # 데이터플로우 결과
            dataflow = details.get("dataflow", [])
            results.append(
                AnalysisResult(
                    file_path=str(file_path),
                    file_hash=file_hash,
                    analysis_type="dataflow",
                    confidence=ghidra_result.confidence,
                    completeness=ghidra_result.completeness,
                    accuracy=ghidra_result.accuracy,
                    latency_ms=ghidra_result.latency_ms * 0.3,
                    details={
                        "nodes": len(dataflow) if isinstance(dataflow, list) else 0,
                        "edges": len(dataflow) if isinstance(dataflow, list) else 0,
                        "ghidra_used": True,
                    },
                )
            )

            # 타입 복구 결과
            results.append(
                AnalysisResult(
                    file_path=str(file_path),
                    file_hash=file_hash,
                    analysis_type="type_recovery",
                    confidence=ghidra_result.confidence,
                    completeness=ghidra_result.completeness,
                    accuracy=ghidra_result.accuracy,
                    latency_ms=ghidra_result.latency_ms * 0.2,
                    details={
                        "types_recovered": len(funcs) if isinstance(funcs, list) else 0,
                        "ghidra_used": True,
                    },
                )
            )

            # 디컴파일 결과
            results.append(
                AnalysisResult(
                    file_path=str(file_path),
                    file_hash=file_hash,
                    analysis_type="decompile",
                    confidence=ghidra_result.confidence,
                    completeness=ghidra_result.completeness,
                    accuracy=ghidra_result.accuracy,
                    latency_ms=ghidra_result.latency_ms * 0.5,
                    details={
                        "functions": len(funcs) if isinstance(funcs, list) else 0,
                        "ghidra_used": True,
                    },
                )
            )
        else:
            # Fallback: 순수 Python 구현으로 개별 분석 유형 실행
            for analysis_type in types:
                start_time = time.time()
                try:
                    result = self._run_single_analysis(
                        file_path, file_hash, analysis_type, start_time
                    )
                    results.append(result)
                except Exception as e:
                    results.append(
                        AnalysisResult(
                            file_path=str(file_path),
                            file_hash=file_hash,
                            analysis_type=analysis_type,
                            confidence=0.0,
                            completeness=0.0,
                            accuracy=0.0,
                            latency_ms=(time.time() - start_time) * 1000.0,
                            details={"error": str(e)},
                        )
                    )

        with self._lock:
            self._analysis_history.extend(results)

        # Feed quality metrics to evolution system
        self._feed_quality_to_evolution(results)

        return results

    def _run_single_analysis(
        self,
        file_path: Path,
        file_hash: str,
        analysis_type: str,
        start_time: float,
    ) -> AnalysisResult:
        """Run a single analysis type on a binary."""
        if analysis_type == "disassembly":
            return self._analyze_disassembly(file_path, file_hash, start_time)
        elif analysis_type == "dataflow":
            return self._analyze_dataflow(file_path, file_hash, start_time)
        elif analysis_type == "type_recovery":
            return self._analyze_type_recovery(file_path, file_hash, start_time)
        elif analysis_type == "decompile":
            return self._analyze_decompile(file_path, file_hash, start_time)
        else:
            raise ValueError(f"Unknown analysis type: {analysis_type}")

    def _analyze_disassembly(
        self, file_path: Path, file_hash: str, start_time: float
    ) -> AnalysisResult:
        """Run disassembly analysis."""
        from .x86_disassembler import X86Disassembler

        disassembler = X86Disassembler()
        data = file_path.read_bytes()
        result = disassembler.disassemble(data)

        latency = (time.time() - start_time) * 1000.0
        confidence = (
            result.get("avg_confidence", 0.5)
            if isinstance(result, dict)
            else 0.5
        )
        completeness = (
            result.get("coverage", 0.5)
            if isinstance(result, dict)
            else 0.5
        )

        return AnalysisResult(
            file_path=str(file_path),
            file_hash=file_hash,
            analysis_type="disassembly",
            confidence=confidence,
            completeness=completeness,
            accuracy=confidence * completeness,
            latency_ms=latency,
            details={
                "instructions": (
                    result.get("count", 0) if isinstance(result, dict) else 0
                )
            },
        )

    def _analyze_dataflow(
        self, file_path: Path, file_hash: str, start_time: float
    ) -> AnalysisResult:
        """Run data flow analysis."""
        from .x86_disassembler import Instruction, X86Disassembler

        disassembler = X86Disassembler()
        data = file_path.read_bytes()
        dis_result = disassembler.disassemble(data)

        instructions: list[Instruction] = []
        if isinstance(dis_result, dict):
            raw_instructions = dis_result.get("instructions", [])
            for raw in raw_instructions:
                if isinstance(raw, Instruction):
                    instructions.append(raw)

        # Run dataflow analysis
        df_result = analyze_dataflow(instructions)

        latency = (time.time() - start_time) * 1000.0
        confidence = (
            df_result.get("avg_confidence", 0.5)
            if isinstance(df_result, dict)
            else 0.5
        )

        return AnalysisResult(
            file_path=str(file_path),
            file_hash=file_hash,
            analysis_type="dataflow",
            confidence=confidence,
            completeness=0.7,  # Dataflow analysis completeness estimate
            accuracy=confidence * 0.7,
            latency_ms=latency,
            details={
                "nodes": (
                    len(df_result.get("nodes", []))
                    if isinstance(df_result, dict)
                    else 0
                ),
                "edges": (
                    len(df_result.get("edges", []))
                    if isinstance(df_result, dict)
                    else 0
                ),
            },
        )

    def _analyze_type_recovery(
        self, file_path: Path, file_hash: str, start_time: float
    ) -> AnalysisResult:
        """Run type recovery analysis."""
        from .x86_disassembler import X86Disassembler

        disassembler = X86Disassembler()
        data = file_path.read_bytes()
        dis_result = disassembler.disassemble(data)

        instructions = []
        if isinstance(dis_result, dict):
            for raw in dis_result.get("instructions", []):
                if hasattr(raw, "mnemonic"):
                    instructions.append(raw)

        # Run type recovery
        type_result = recover_types_from_instructions(instructions)

        latency = (time.time() - start_time) * 1000.0
        confidence = (
            type_result.get("avg_confidence", 0.5)
            if isinstance(type_result, dict)
            else 0.5
        )

        return AnalysisResult(
            file_path=str(file_path),
            file_hash=file_hash,
            analysis_type="type_recovery",
            confidence=confidence,
            completeness=0.6,
            accuracy=confidence * 0.6,
            latency_ms=latency,
            details={
                "types_recovered": len(
                    type_result.get("types", [])
                    if isinstance(type_result, dict)
                    else []
                ),
            },
        )

    def _analyze_decompile(
        self, file_path: Path, file_hash: str, start_time: float
    ) -> AnalysisResult:
        """Run decompilation analysis."""
        from .x86_disassembler import X86Disassembler

        disassembler = X86Disassembler()
        data = file_path.read_bytes()
        dis_result = disassembler.disassemble(data)

        instructions = []
        if isinstance(dis_result, dict):
            for raw in dis_result.get("instructions", []):
                if hasattr(raw, "mnemonic"):
                    instructions.append(raw)

        # Run decompiler
        decomp_result = decompile(instructions)

        latency = (time.time() - start_time) * 1000.0
        confidence = (
            decomp_result.get("avg_confidence", 0.5)
            if isinstance(decomp_result, dict)
            else 0.5
        )

        return AnalysisResult(
            file_path=str(file_path),
            file_hash=file_hash,
            analysis_type="decompile",
            confidence=confidence,
            completeness=0.5,
            accuracy=confidence * 0.5,
            latency_ms=latency,
            details={
                "functions": len(
                    decomp_result.get("functions", [])
                    if isinstance(decomp_result, dict)
                    else []
                ),
            },
        )

    # ------------------------------------------------------------------
    # Quality feedback to evolution
    # ------------------------------------------------------------------

    def _feed_quality_to_evolution(
        self, results: list[AnalysisResult]
    ) -> None:
        """Feed analysis quality metrics to the evolution pipeline."""
        if not results:
            return

        avg_conf = sum(r.confidence for r in results) / len(results)
        avg_latency = sum(r.latency_ms for r in results) / len(results)
        avg_error = sum(1.0 - r.confidence for r in results) / len(results)

        # Record in feedback collector
        self.feedback.record_measurement(
            confidence=avg_conf,
            latency_ms=avg_latency,
            error_rate=avg_error,
            throughput=len(results) / max(avg_latency / 1000.0, 0.001),
            context={"source": "real_world_analysis"},
        )

        # Record inference in evolution loop
        self.evolution.record_inference(
            confidence=avg_conf,
            latency_ms=avg_latency,
            error=avg_error > 0.5,
        )

        # Also send quality signal to external feedback loop
        if self.external_feedback_loop is not None:
            try:
                self.external_feedback_loop.add_quality_signal(
                    confidence=avg_conf,
                    latency_ms=avg_latency,
                    error_rate=avg_error,
                    throughput=len(results) / max(avg_latency / 1000.0, 0.001),
                    source="real_world_analysis",
                    context={
                        "file_count": len(results),
                        "source": "real_world_pipeline",
                    },
                )
            except Exception:
                pass  # Feedback collection failure should not break analysis

    # ------------------------------------------------------------------
    # Quality metrics
    # ------------------------------------------------------------------

    def get_quality_metrics(self) -> QualityMetrics:
        """Compute aggregate quality metrics from analysis history."""
        with self._lock:
            if not self._analysis_history:
                return QualityMetrics(
                    avg_confidence=0.0,
                    avg_completeness=0.0,
                    avg_accuracy=0.0,
                    avg_latency_ms=0.0,
                    total_analyses=0,
                    successful_analyses=0,
                    failed_analyses=0,
                )

            total = len(self._analysis_history)
            successful = sum(1 for r in self._analysis_history if r.confidence > 0.3)
            failed = total - successful

            return QualityMetrics(
                avg_confidence=(
                    sum(r.confidence for r in self._analysis_history) / total
                ),
                avg_completeness=(
                    sum(r.completeness for r in self._analysis_history) / total
                ),
                avg_accuracy=(
                    sum(r.accuracy for r in self._analysis_history) / total
                ),
                avg_latency_ms=(
                    sum(r.latency_ms for r in self._analysis_history) / total
                ),
                total_analyses=total,
                successful_analyses=successful,
                failed_analyses=failed,
            )

    def get_recent_analyses(self, count: int = 10) -> list[AnalysisResult]:
        """Return recent analysis results."""
        with self._lock:
            return self._analysis_history[-count:]

    # ------------------------------------------------------------------
    # Evolution trigger
    # ------------------------------------------------------------------

    def trigger_evolution_if_needed(self) -> None:
        """Trigger evolution cycle if quality metrics indicate degradation."""
        metrics = self.get_quality_metrics()
        if metrics.total_analyses < DEFAULT_QUALITY_SAMPLES:
            return

        # If quality is below threshold, trigger evolution
        if metrics.overall_score() < DEFAULT_ANALYSIS_CONFIDENCE_THRESHOLD:
            self.evolution.run_cycle(triggered_by="quality_degradation")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_analysis_result(self, result: AnalysisResult) -> bool:
        """Save an analysis result to knowledge persistence."""
        return self.knowledge.save_analysis_result(
            result.file_hash,
            result.to_dict(),
        )

    def load_analysis_result(self, file_hash: str) -> dict[str, Any] | None:
        """Load a previously saved analysis result."""
        return self.knowledge.load_analysis_result(file_hash)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """Return pipeline statistics."""
        metrics = self.get_quality_metrics()
        evo_status = self.evolution.get_status()
        ghidra_stats = self.ghidra_connector.get_stats()
        ghidra_info = self.ghidra_connector.get_ghidra_info()

        return {
            "quality_metrics": metrics.to_dict(),
            "overall_score": metrics.overall_score(),
            "evolution": {
                "current_version": evo_status.current_version,
                "total_cycles": evo_status.total_cycles,
                "successful_cycles": evo_status.successful_cycles,
                "changes_kept": evo_status.changes_kept,
                "changes_rolled_back": evo_status.changes_rolled_back,
            },
            "analyses_recorded": len(self._analysis_history),
            "ghidra": {
                "available": ghidra_info is not None,
                "install_info": ghidra_info,
                "connector_stats": {
                    "total_requests": ghidra_stats.total_requests,
                    "ghidra_successes": ghidra_stats.ghidra_successes,
                    "ghidra_failures": ghidra_stats.ghidra_failures,
                    "fallback_uses": ghidra_stats.fallback_uses,
                    "avg_ghidra_latency_ms": round(
                        ghidra_stats.avg_ghidra_latency_ms, 2
                    ),
                    "avg_fallback_latency_ms": round(
                        ghidra_stats.avg_fallback_latency_ms, 2
                    ),
                },
            },
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_file_hash(file_path: Path) -> str:
        """Compute SHA-256 hash of a file."""
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_real_world_pipeline(
    state_dir: Path | str,
    project_root: Path | str | None = None,
    external_feedback_loop: ExternalFeedbackLoop | None = None,
) -> RealWorldPipeline:
    """Create a real world pipeline."""
    return RealWorldPipeline(
        state_dir=state_dir,
        project_root=project_root,
        external_feedback_loop=external_feedback_loop,
    )


__all__ = [
    "AnalysisResult",
    "QualityMetrics",
    "RealWorldPipeline",
    "create_real_world_pipeline",
    "DEFAULT_ANALYSIS_CONFIDENCE_THRESHOLD",
    "DEFAULT_QUALITY_SAMPLES",
]

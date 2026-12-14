#!/usr/bin/env python3
"""
Phase 12-3: Ghidra 헤드리스 래퍼 (Ghidra Headless Wrapper).

실제 Ghidra의 헤드리스 분석 도구(analyzeHeadless)를 subprocess로 실행하여
이진 파일을 분석하고 결과를 JSON으로 파싱한다.

Ghidra가 설치되어 있지 않으면 순수 Python 구현으로 폴백한다.
순수 Python 표준 라이브러리만 사용 (subprocess, json, pathlib, threading, time).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brain_engine.ghidra_learning.ghidra_detector import (
    GhidraDetector,
)
from brain_engine.ghidra_learning.ghidra_script_generator import (
    GhidraScriptGenerator,
)

# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class GhidraAnalysisResult:
    """Ghidra 헤드리스 분석 결과."""

    file_path: str
    file_hash: str
    success: bool
    analysis_type: str  # "full" or a comma-separated subset
    confidence: float = 0.0
    completeness: float = 0.0
    accuracy: float = 0.0
    latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    ghidra_used: bool = False  # 실제 Ghidra 사용 여부 (False면 순수 Python fallback)


@dataclass
class GhidraConnectorStats:
    """Ghidra 커넥터 통계."""

    total_requests: int = 0
    ghidra_successes: int = 0
    ghidra_failures: int = 0
    fallback_uses: int = 0
    avg_ghidra_latency_ms: float = 0.0
    avg_fallback_latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Ghidra 헤드리스 래퍼
# ---------------------------------------------------------------------------


class GhidraHeadlessWrapper:
    """Ghidra analyzeHeadless를 subprocess로 실행하는 래퍼."""

    def __init__(self, ghidra_install_dir: Path | str | None = None) -> None:
        # Keep the explicit per-instance path authoritative; previously the
        # argument was accepted but discarded, making relocated installs
        # invisible unless they also changed the process environment.
        self.detector = GhidraDetector(install_dir=ghidra_install_dir)
        self.installation = self.detector.detect()
        self.install_dir: Path | None = None
        self.headless_script: Path | None = None

        if self.installation and self.installation.is_usable:
            self.install_dir = self.installation.install_dir
            self.headless_script = self.installation.headless_script

        self._script_gen = GhidraScriptGenerator()
        self._lock = threading.RLock()

        # 스크립트 디렉토리 생성
        self.script_dir = Path(tempfile.gettempdir()) / "aibrain_ghidra_scripts"
        self.script_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 공개 API
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """실제 Ghidra 헤드리스 분석을 사용할 수 있는지 반환한다."""
        return self.headless_script is not None and self.headless_script.exists()

    def get_installation_info(self) -> dict[str, Any] | None:
        """Ghidra 설치 정보를 반환한다."""
        if self.installation:
            return self.installation.to_dict()
        return None

    def analyze_binary(
        self,
        file_path: Path | str,
        analysis_types: list[str] | None = None,
        project_dir: Path | str | None = None,
        project_name: str = "aibrain_project",
        prefer_ghidra: bool = True,
    ) -> GhidraAnalysisResult:
        """
        Analyze a binary with Ghidra when preferred and available.

        Ghidra failures fall back to the pure-Python implementation.

        Args:
            file_path: 분석할 이진 파일 경로
            analysis_types: disassembly, dataflow, type recovery, decompile, or full
            project_dir: Ghidra 프로젝트 디렉토리 (None이면 temp 디렉토리)
            project_name: Ghidra 프로젝트 이름
            prefer_ghidra: Skip Ghidra and use the pure-Python fallback when false.

        Returns:
            GhidraAnalysisResult: 분석 결과
        """
        file_path = Path(file_path).expanduser().resolve()
        if not file_path.is_file():
            return GhidraAnalysisResult(
                file_path=str(file_path),
                file_hash="",
                success=False,
                analysis_type="full",
                error="File not found or not a regular file",
                ghidra_used=False,
            )

        types = analysis_types or ["full"]
        ghidra_failure: str | None = None

        if prefer_ghidra and self.is_available():
            try:
                ghidra_result = self._run_ghidra_headless(
                    file_path, types, project_dir, project_name
                )
                if ghidra_result.success:
                    return ghidra_result
                ghidra_failure = ghidra_result.error or "Ghidra analysis failed"
            except Exception as exc:
                ghidra_failure = f"{type(exc).__name__}: {exc}"

        fallback_result = self._run_fallback_analysis(file_path, types)
        if ghidra_failure is not None:
            fallback_result.details["ghidra_fallback_reason"] = ghidra_failure
        return fallback_result

    # ------------------------------------------------------------------
    # 내부: PyGhidra (Ghidra 12+) 실행
    # ------------------------------------------------------------------

    def _run_pyghidra_facts(
        self,
        file_path: Path,
        project_dir: Path | str | None,
        start_time: float,
    ) -> GhidraAnalysisResult:
        """Use the shared, receipt-validated PyGhidra analysis pipeline."""
        from brain_engine import re_analyzer

        facts = re_analyzer.analyze(
            file_path,
            backend="analyzeHeadless",
            cap=400,
            project_dir=Path(project_dir) if project_dir is not None else None,
            ghidra_install_dir=self.install_dir,
        )
        functions = facts.get("functions")
        if facts.get("backend") != "analyzeHeadless" or not isinstance(functions, list):
            raise RuntimeError("PyGhidra returned an invalid facts envelope")

        instructions: list[dict[str, str]] = []
        call_edges: list[dict[str, str]] = []
        for function in functions:
            if not isinstance(function, dict):
                raise RuntimeError("PyGhidra returned a non-object function record")
            name = str(function.get("name", ""))
            for instruction in function.get("insns", []):
                raw = str(instruction)
                address, separator, text = raw.partition("\t")
                instructions.append({
                    "function": name,
                    "address": address.rstrip(":") if separator else "",
                    "op_string": text if separator else raw,
                })
            for target in function.get("calls", []):
                call_edges.append({"from": name, "to": str(target), "kind": "call"})

        decompiled = sum(
            bool(str(function.get("decompile", "")).strip())
            for function in functions
        )
        confidence = (0.85 * decompiled / len(functions)) if functions else 0.0
        completeness = self._extract_completeness({
            "instruction_count": len(instructions),
            "functions": functions,
        })
        details = dict(facts)
        details.update({
            "instruction_count": len(instructions),
            "instructions": instructions,
            "dataflow": call_edges,
        })
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return GhidraAnalysisResult(
            file_path=str(file_path),
            file_hash=str(facts.get("source_sha256", "")),
            success=True,
            analysis_type="full",
            confidence=confidence,
            completeness=completeness,
            accuracy=confidence * completeness,
            latency_ms=elapsed_ms,
            details=details,
            ghidra_used=True,
        )

    # ------------------------------------------------------------------
    # 내부: 실제 Ghidra 헤드리스 실행
    # ------------------------------------------------------------------

    def _run_ghidra_headless(
        self,
        file_path: Path,
        analysis_types: list[str],
        project_dir: Path | str | None,
        project_name: str,
    ) -> GhidraAnalysisResult:
        """Run Ghidra and accept success only when a valid facts receipt exists."""
        # Ghidra 12 no longer embeds Jython for ``-postScript *.py``. When the
        # portable PyGhidra environment or frozen worker is present, use the
        # same in-process analysis path as re_analyzer instead of pretending the
        # legacy script route is equivalent. Older/system installs without it
        # retain the direct analyzeHeadless path below.
        from brain_engine import re_analyzer

        if re_analyzer.ghidra_runtime_available():
            return self._run_pyghidra_facts(
                file_path=file_path,
                project_dir=project_dir,
                start_time=time.perf_counter(),
            )

        start_time = time.perf_counter()
        if project_dir is not None:
            proj_dir = Path(project_dir).expanduser().resolve()
        else:
            proj_dir = Path(tempfile.mkdtemp(prefix="aibrain_ghidra_project_"))
        proj_dir.mkdir(parents=True, exist_ok=True)
        timeout_sec = 600
        input_hash = self._compute_file_hash(file_path)

        # The old fixed script/result names raced across concurrent calls and
        # allowed a stale JSON file to masquerade as this run's output. Keep
        # both artifacts in a unique scratch directory and remove them on exit.
        with tempfile.TemporaryDirectory(prefix="aibrain_ghidra_run_") as scratch:
            scratch_dir = Path(scratch)
            analyze_script = self._script_gen.generate_analyze_script(
                output_path=scratch_dir / "ghidra_analyze.py"
            )
            output_json = scratch_dir / "facts.json"
            cmd = [
                str(self.headless_script),
                str(proj_dir),
                project_name,
                "-import",
                str(file_path),
                "-postScript",
                str(analyze_script.path),
                str(output_json),
            ]
            env = __import__("os").environ.copy()
            if self.install_dir is not None:
                env["GHIDRA_INSTALL_DIR"] = str(self.install_dir)

            try:
                proc_result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    env=env,
                    cwd=str(self.install_dir) if self.install_dir else None,
                )
            except subprocess.TimeoutExpired:
                latency_ms = (time.perf_counter() - start_time) * 1000.0
                return GhidraAnalysisResult(
                    file_path=str(file_path),
                    file_hash=input_hash,
                    success=False,
                    analysis_type="full",
                    latency_ms=latency_ms,
                    details={"timeout_seconds": timeout_sec},
                    error=f"Ghidra headless timeout ({timeout_sec}s)",
                    ghidra_used=True,
                )

            latency_ms = (time.perf_counter() - start_time) * 1000.0
            output_tail = (
                (proc_result.stderr or "") + (proc_result.stdout or "")
            )[-2000:]
            stderr_tail = (proc_result.stderr or "")[-2000:]
            stdout_tail = (proc_result.stdout or "")[-2000:]
            if proc_result.returncode != 0:
                return GhidraAnalysisResult(
                    file_path=str(file_path),
                    file_hash=input_hash,
                    success=False,
                    analysis_type="full",
                    latency_ms=latency_ms,
                    details={
                        "stderr": stderr_tail,
                        "stdout": stdout_tail,
                        "returncode": proc_result.returncode,
                    },
                    error=f"Ghidra headless failed (rc={proc_result.returncode})",
                    ghidra_used=True,
                )
            if not output_json.is_file():
                return GhidraAnalysisResult(
                    file_path=str(file_path),
                    file_hash=input_hash,
                    success=False,
                    analysis_type="full",
                    latency_ms=latency_ms,
                    details={"stdout": output_tail},
                    error=(
                        "Ghidra exited successfully without writing a "
                        "facts JSON receipt"
                    ),
                    ghidra_used=True,
                )
            try:
                ghidra_data = json.loads(output_json.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                return GhidraAnalysisResult(
                    file_path=str(file_path),
                    file_hash=input_hash,
                    success=False,
                    analysis_type="full",
                    latency_ms=latency_ms,
                    details={"stdout": output_tail},
                    error=f"Ghidra facts JSON is unreadable ({type(exc).__name__})",
                    ghidra_used=True,
                )

            if (
                not isinstance(ghidra_data, dict)
                or not isinstance(ghidra_data.get("program"), dict)
                or not isinstance(ghidra_data.get("functions"), list)
                or not all(isinstance(item, dict) for item in ghidra_data["functions"])
                or not isinstance(ghidra_data.get("instructions"), list)
                or not all(
                    isinstance(item, dict) for item in ghidra_data["instructions"]
                )
                or type(ghidra_data.get("instruction_count")) is not int
                or ghidra_data["instruction_count"] < 0
            ):
                return GhidraAnalysisResult(
                    file_path=str(file_path),
                    file_hash=input_hash,
                    success=False,
                    analysis_type="full",
                    latency_ms=latency_ms,
                    details={"stdout": output_tail},
                    error="Ghidra facts JSON does not match the expected schema",
                    ghidra_used=True,
                )

            if self._compute_file_hash(file_path) != input_hash:
                return GhidraAnalysisResult(
                    file_path=str(file_path),
                    file_hash=input_hash,
                    success=False,
                    analysis_type="full",
                    latency_ms=latency_ms,
                    error="input binary changed during Ghidra analysis",
                    ghidra_used=True,
                )

            confidence = self._extract_confidence(ghidra_data)
            completeness = self._extract_completeness(ghidra_data)
            return GhidraAnalysisResult(
                file_path=str(file_path),
                file_hash=input_hash,
                success=True,
                analysis_type="full",
                confidence=confidence,
                completeness=completeness,
                accuracy=confidence * completeness,
                latency_ms=latency_ms,
                details=ghidra_data,
                ghidra_used=True,
            )

    # ------------------------------------------------------------------
    # 내부: 순수 Python fallback 분석
    # ------------------------------------------------------------------

    def _run_fallback_analysis(
        self,
        file_path: Path,
        analysis_types: list[str],
    ) -> GhidraAnalysisResult:
        """순수 Python 구현으로 분석을 수행한다 (Ghidra 미설치 시)."""

        from brain_engine.ghidra_learning.dataflow_analyzer import analyze_dataflow
        from brain_engine.ghidra_learning.decompiler import decompile_code as decompile
        from brain_engine.ghidra_learning.type_recovery import (
            recover_types_from_instructions,
        )
        from brain_engine.ghidra_learning.x86_disassembler import X86Disassembler

        start_time = time.perf_counter()

        data = file_path.read_bytes()
        disassembler = X86Disassembler()
        dis_result = disassembler.disassemble(data)

        instructions = []
        if isinstance(dis_result, dict):
            for raw in dis_result.get("instructions", []):
                if hasattr(raw, "mnemonic"):
                    instructions.append(raw)

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        # 결과 통합
        details: dict[str, Any] = {}
        confidence = 0.5
        completeness = 0.5

        if "disassembly" in analysis_types or "full" in analysis_types:
            details["disassembly"] = {
                "instruction_count": len(instructions),
                "coverage": (
                    dis_result.get("coverage", 0.5)
                    if isinstance(dis_result, dict)
                    else 0.5
                ),
            }
            confidence = (
                dis_result.get("avg_confidence", 0.5)
                if isinstance(dis_result, dict)
                else 0.5
            )
            completeness = (
                dis_result.get("coverage", 0.5)
                if isinstance(dis_result, dict)
                else 0.5
            )

        if "dataflow" in analysis_types or "full" in analysis_types:
            df_result = analyze_dataflow(instructions)
            details["dataflow"] = (
                df_result
                if isinstance(df_result, dict)
                else {"nodes": 0, "edges": 0}
            )

        if "type_recovery" in analysis_types or "full" in analysis_types:
            type_result = recover_types_from_instructions(instructions)
            details["type_recovery"] = (
                type_result if isinstance(type_result, dict) else {"types": []}
            )

        if "decompile" in analysis_types or "full" in analysis_types:
            decomp_result = decompile(instructions)
            details["decompile"] = (
                decomp_result
                if isinstance(decomp_result, dict)
                else {"functions": []}
            )

        return GhidraAnalysisResult(
            file_path=str(file_path),
            file_hash=self._compute_file_hash(file_path),
            success=True,
            analysis_type=(
                ",".join(analysis_types)
                if analysis_types != ["full"]
                else "full"
            ),
            confidence=confidence,
            completeness=completeness,
            accuracy=confidence * completeness,
            latency_ms=latency_ms,
            details=details,
            error=None,
            ghidra_used=False,
        )

    # ------------------------------------------------------------------
    # 헬퍼
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_file_hash(file_path: Path) -> str:
        import hashlib

        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _extract_confidence(data: dict[str, Any]) -> float:
        """Ghidra 출력에서 신뢰도를 추출한다."""
        if not isinstance(data, dict):
            return 0.5
        # 디컴파일 함수들의 평균 신뢰도
        funcs = data.get("functions", [])
        if funcs:
            confs = [
                f.get("decompile_confidence", 0.5)
                for f in funcs
                if isinstance(f, dict)
            ]
            if confs:
                return sum(confs) / len(confs)
        return data.get("confidence", 0.5)

    @staticmethod
    def _extract_completeness(data: dict[str, Any]) -> float:
        """Ghidra 출력에서 완성도를 추출한다."""
        if not isinstance(data, dict):
            return 0.5
        inst_count = data.get("instruction_count", 0)
        func_count = len(data.get("functions", []))
        # 간단한 휴리스틱: 명령어와 함수가 많을수록 완성도 높음
        score = min(1.0, (inst_count / 10000.0) * 0.5 + (func_count / 100.0) * 0.5)
        return max(0.1, score)


# ---------------------------------------------------------------------------
# Ghidra 커넥터 (메인 인터페이스)
# ---------------------------------------------------------------------------


class GhidraConnector:
    """
    실제 Ghidra와 순수 Python 구현을 통합하는 커넥터.

    실제 Ghidra가 설치되어 있으면 우선 사용하고,
    그렇지 않으면 순수 Python 구현으로 폴백한다.
    """

    def __init__(
        self,
        state_dir: Path | str | None = None,
        prefer_ghidra: bool = True,
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir else Path.cwd() / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.prefer_ghidra = prefer_ghidra
        self.wrapper = GhidraHeadlessWrapper()
        self.stats = GhidraConnectorStats()
        self._lock = threading.RLock()

        # 분석 이력
        self._history: list[GhidraAnalysisResult] = []

    # ------------------------------------------------------------------
    # 공개 API
    # ------------------------------------------------------------------

    def is_ghidra_available(self) -> bool:
        """실제 Ghidra를 사용할 수 있는지 반환한다."""
        return self.wrapper.is_available()

    def get_ghidra_info(self) -> dict[str, Any] | None:
        """Ghidra 설치 정보를 반환한다."""
        return self.wrapper.get_installation_info()

    def analyze_binary(
        self,
        file_path: Path | str,
        analysis_types: list[str] | None = None,
        project_dir: Path | str | None = None,
        project_name: str = "aibrain_project",
    ) -> GhidraAnalysisResult:
        """
        이진 파일을 분석한다.

        실제 Ghidra가 사용 가능하고 prefer_ghidra=True이면 Ghidra를 우선 사용,
        그렇지 않으면 순수 Python fallback을 사용한다.

        Args:
            file_path: 분석할 이진 파일 경로
            analysis_types: 분석 유형 목록
            project_dir: Ghidra 프로젝트 디렉토리
            project_name: Ghidra 프로젝트 이름

        Returns:
            GhidraAnalysisResult: 분석 결과
        """
        file_path = Path(file_path).resolve()

        result = self.wrapper.analyze_binary(
            file_path=file_path,
            analysis_types=analysis_types,
            project_dir=project_dir,
            project_name=project_name,
            prefer_ghidra=self.prefer_ghidra,
        )

        with self._lock:
            self.stats.total_requests += 1
            if result.ghidra_used:
                if result.success:
                    self.stats.ghidra_successes += 1
                else:
                    self.stats.ghidra_failures += 1
                ghidra_attempts = (
                    self.stats.ghidra_successes + self.stats.ghidra_failures
                )
                self.stats.avg_ghidra_latency_ms = (
                    (
                        self.stats.avg_ghidra_latency_ms * (ghidra_attempts - 1)
                        + result.latency_ms
                    )
                    / max(ghidra_attempts, 1)
                )
            else:
                self.stats.fallback_uses += 1
                fallback_attempts = self.stats.fallback_uses
                self.stats.avg_fallback_latency_ms = (
                    (
                        self.stats.avg_fallback_latency_ms * (fallback_attempts - 1)
                        + result.latency_ms
                    )
                    / max(fallback_attempts, 1)
                )

            self._history.append(result)

        return result

    def set_prefer_ghidra(self, value: bool) -> None:
        """Ghidra 우선 사용 여부를 설정한다."""
        self.prefer_ghidra = value

    def get_stats(self) -> GhidraConnectorStats:
        """커넥터 통계를 반환한다."""
        with self._lock:
            return GhidraConnectorStats(
                total_requests=self.stats.total_requests,
                ghidra_successes=self.stats.ghidra_successes,
                ghidra_failures=self.stats.ghidra_failures,
                fallback_uses=self.stats.fallback_uses,
                avg_ghidra_latency_ms=self.stats.avg_ghidra_latency_ms,
                avg_fallback_latency_ms=self.stats.avg_fallback_latency_ms,
            )

    def get_history(self, limit: int = 20) -> list[GhidraAnalysisResult]:
        """최근 분석 이력을 반환한다."""
        with self._lock:
            return self._history[-limit:]

    def clear_history(self) -> None:
        """분석 이력을 지운다."""
        with self._lock:
            self._history = []


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_ghidra_connector(
    state_dir: Path | str | None = None,
    prefer_ghidra: bool = True,
) -> GhidraConnector:
    """Ghidra 커넥터를 생성한다."""
    return GhidraConnector(state_dir=state_dir, prefer_ghidra=prefer_ghidra)


def analyze_with_ghidra_if_available(
    file_path: Path | str,
    state_dir: Path | str | None = None,
) -> GhidraAnalysisResult:
    """
    실제 Ghidra가 사용 가능하면 Ghidra로, 그렇지 않으면 순수 Python으로 분석한다.
    """
    connector = create_ghidra_connector(state_dir=state_dir)
    return connector.analyze_binary(file_path)


__all__ = [
    "GhidraConnector",
    "GhidraHeadlessWrapper",
    "GhidraAnalysisResult",
    "GhidraConnectorStats",
    "create_ghidra_connector",
    "analyze_with_ghidra_if_available",
]

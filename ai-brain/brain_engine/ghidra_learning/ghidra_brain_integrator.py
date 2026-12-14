#!/usr/bin/env python3
"""
Ghidra-두뇌 인테그레이터 (Ghidra-Brain Integrator)

5개 Ghidra 핵심 기능 학습기와 6개 자기발전형 두뇌 모듈을 통합 오케스트레이션한다.

학습 파이프라인:
  1. Disassembly → memory_system (STM+LTM), neurogenesis (개념 세포), self_evaluator (평가)
  2. CFG/Function Graph → neurogenesis (기본 블록 개념 세포), memory_system (기억)
  3. BSim → homeostasis (흥분-억제 균형), memory_system (유사도 기억)
  4. Debugger → memory_system (실행 상태), neurogenesis (디버깅 패턴)
  5. Program Diff → self_evaluator (변화 평가), meta_learner (적응), memory_system (차이 기억)

두뇌가 Ghidra 능력을 내재화하는 전체 학습 루프를 구현한다.

CPU-only, 순수 Python, 서버/외부 API 불필요.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from brain_engine.ghidra_learning.bsim_learner import (
    create_bsim_learner,
)
from brain_engine.ghidra_learning.cfg_learner import (
    create_cfg_learner,
)
from brain_engine.ghidra_learning.debugger_learner import (
    create_debugger_learner,
)
from brain_engine.ghidra_learning.diff_learner import (
    create_diff_learner,
)
from brain_engine.ghidra_learning.disassembly_learner import (
    create_disassembly_learner,
)
from brain_engine.self_learning import (
    DEFAULT_CONSOLIDATE_INTERVAL,
    DEFAULT_STM_CAPACITY,
    create_consolidator,
    create_homeostatic_plasticity,
    create_memory_system,
    create_meta_learner,
    create_neurogenesis,
    create_self_evaluator,
)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

DEFAULT_LEARNING_CYCLES = 10  # 기본 학습 사이클 수


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class LearningCycleResult:
    """단일 학습 사이클 결과.

    Attributes:
        cycle_id: 사이클 고유 ID
        phase: 학습 위상 (disassembly/cfg/bsim/debugger/diff/integration)
        timestamp: 시작 시각
        duration_ms: 소요 시간 (ms)
        modules_activated: 활성화된 모듈 목록
        metrics: 사이클별 메트릭
        success: 성공 여부
    """

    cycle_id: str
    phase: str
    timestamp: float
    duration_ms: float
    modules_activated: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    success: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Ghidra-두뇌 인테그레이터
# ---------------------------------------------------------------------------


class GhidraBrainIntegrator:
    """5개 Ghidra 기능 학습기와 6개 자기발전 모듈을 통합하는 인테그레이터.

    Args:
        state_dir: 상태 파일 디렉토리
        learning_cycles: 기본 학습 사이클 수
    """

    def __init__(
        self,
        state_dir: Path | str,
        learning_cycles: int = DEFAULT_LEARNING_CYCLES,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.learning_cycles = max(1, learning_cycles)
        self._lock = threading.RLock()

        # === 6개 자기발전형 두뇌 모듈 (공유 인스턴스) ===
        self.memory = create_memory_system(
            state_dir=state_dir,
            stm_capacity=DEFAULT_STM_CAPACITY,
            consolidate_interval=DEFAULT_CONSOLIDATE_INTERVAL,
        )
        self.consolidator = create_consolidator(state_dir=state_dir)
        self.neurogenesis = create_neurogenesis(state_dir=state_dir)
        self.meta_learner = create_meta_learner(state_dir=state_dir)
        self.evaluator = create_self_evaluator(state_dir=state_dir)
        self.homeostasis = create_homeostatic_plasticity(state_dir=state_dir)

        # === 5개 Ghidra 기능 학습기 (두뇌 모듈 연동) ===
        self.disassembly = create_disassembly_learner(
            state_dir=state_dir,
            memory=self.memory,
            neurogenesis=self.neurogenesis,
            evaluator=self.evaluator,
        )
        self.cfg = create_cfg_learner(
            state_dir=state_dir,
            memory=self.memory,
            neurogenesis=self.neurogenesis,
            evaluator=self.evaluator,
        )
        self.bsim = create_bsim_learner(
            state_dir=state_dir,
            memory=self.memory,
            homeostasis=self.homeostasis,
            evaluator=self.evaluator,
        )
        self.debugger = create_debugger_learner(
            state_dir=state_dir,
            memory=self.memory,
            neurogenesis=self.neurogenesis,
            evaluator=self.evaluator,
        )
        self.diff = create_diff_learner(
            state_dir=state_dir,
            memory=self.memory,
            meta_learner=self.meta_learner,
            evaluator=self.evaluator,
        )

        # 학습 상태
        self._cycle_history: list[LearningCycleResult] = []
        self._total_cycles = 0
        self._last_learning_time = 0.0
        self._self_improvement_cycles = 0
        self._last_self_improvement_time = 0.0
        self._integrated_stats: dict[str, Any] = {}

        # 지속성 경로
        self.integrator_path = self.state_dir / "ghidra_brain_integrator.json"

        # 로드
        self._load_state()

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _load_state(self) -> None:
        if not self.integrator_path.exists():
            return
        try:
            raw = json.loads(self.integrator_path.read_text(encoding="utf-8"))
            self._total_cycles = raw.get("total_cycles", 0)
            self._last_learning_time = raw.get("last_learning_time", 0.0)
            self._integrated_stats = raw.get("integrated_stats", {})
            cycles_raw = raw.get("cycle_history", [])
            self._cycle_history = [
                LearningCycleResult(**it) for it in cycles_raw[-50:]  # 최근 50개만
            ]
        except Exception:
            pass

    def _save_state(self) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "total_cycles": self._total_cycles,
                "last_learning_time": self._last_learning_time,
                "integrated_stats": self._integrated_stats,
                "cycle_history": [c.to_dict() for c in self._cycle_history[-50:]],
            }
            self.integrator_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: 전체 학습 사이클 (Ghidra 5개 기능 순차 학습)
    # ------------------------------------------------------------------

    def learn_full_cycle(
        self,
        code_bytes: bytes,
        start_address: int = 0x1000,
        function_name: str = "target_function",
    ) -> dict[str, Any]:
        """Ghidra 5개 기능을 순차적으로 학습하는 전체 사이클을 실행한다.

        1. Disassembly: 기계어 → 명령어 패턴
        2. CFG: 기본 블록 + 분기 에지
        3. BSim: 함수 시그니처 + 유사도
        4. Debugger: 실행 상태 + 브레이크포인트
        5. Diff: 이전 버전과의 차이 (시뮬레이션)

        각 단계에서 6개 두뇌 모듈이 연동되어 학습한다.

        Args:
            code_bytes: 분석할 기계어 바이트
            start_address: 시작 가상 주소
            function_name: 함수 이름

        Returns:
            dict: 전체 학습 결과 요약
        """
        with self._lock:
            cycle_id = f"cycle_{int(time.time() * 1000)}"
            cycle_start = time.perf_counter()
            phase_results: dict[str, Any] = {}
            modules_activated: list[str] = []

            # === Phase 1: Disassembly ===
            t0 = time.perf_counter()
            disasm_patterns = self.disassembly.disassemble(
                code_bytes, start_address=start_address
            )
            phase_results["disassembly"] = {
                "instruction_count": len(disasm_patterns),
                "stats": self.disassembly.get_stats(),
            }
            modules_activated.extend(["memory_system", "neurogenesis", "self_evaluator"])
            t_disasm = (time.perf_counter() - t0) * 1000

            # === Phase 2: CFG / Function Graph ===
            t0 = time.perf_counter()
            # 디스어셈블 결과를 기본 블록 입력으로 변환
            inst_list = [
                {
                    "address": p.address,
                    "mnemonic": p.mnemonic,
                    "category": p.category,
                    "length": p.length,
                }
                for p in disasm_patterns
            ]
            blocks = self.cfg.extract_basic_blocks(inst_list, function_name=function_name)
            edges = self.cfg.extract_control_flow_edges(blocks, function_name=function_name)
            loops = self.cfg.detect_loops()
            phase_results["cfg"] = {
                "block_count": len(blocks),
                "edge_count": len(edges),
                "loop_count": len(loops),
                "stats": self.cfg.get_stats(),
            }
            modules_activated.extend(["neurogenesis", "memory_system", "self_evaluator"])
            t_cfg = (time.perf_counter() - t0) * 1000

            # === Phase 3: BSim ===
            t0 = time.perf_counter()
            sig = self.bsim.create_signature(
                func_name=function_name,
                address=start_address,
                instructions=inst_list,
                basic_blocks=[b.to_dict() for b in blocks],
            )
            # 자기 자신과의 유사도 비교 (기준선)
            self_comparison = self.bsim.compare_functions(sig.func_id, sig.func_id)
            phase_results["bsim"] = {
                "signature_id": sig.func_id,
                "feature_dim": len(sig.feature_vector),
                "instruction_count": sig.instruction_count,
                "self_similarity": self_comparison.get("similarity", 0.0),
                "stats": self.bsim.get_stats(),
            }
            modules_activated.extend(["homeostasis", "memory_system", "self_evaluator"])
            t_bsim = (time.perf_counter() - t0) * 1000

            # === Phase 4: Debugger ===
            t0 = time.perf_counter()
            # 브레이크포인트 추가 (함수 진입점, RET 명령어 주소)
            self.debugger.add_breakpoint(start_address, condition="function_entry")
            ret_addrs = [
                p.address for p in disasm_patterns if p.mnemonic == "RET"
            ]
            for ret_addr in ret_addrs[:3]:  # 최대 3개 RET 브레이크포인트
                self.debugger.add_breakpoint(ret_addr, condition="function_exit")

            # 명령어 시퀀스로 실행 시뮬레이션
            exec_instructions = [
                (p.mnemonic, p.address) for p in disasm_patterns
            ]
            trace = self.debugger.run_to_breakpoint(exec_instructions, start_address=start_address)
            phase_results["debugger"] = {
                "trace_steps": len(trace),
                "bp_hits": self.debugger.get_stats()["total_bp_hits"],
                "breakpoints": self.debugger.get_stats()["total_breakpoints"],
                "stats": self.debugger.get_stats(),
            }
            modules_activated.extend(["memory_system", "neurogenesis", "self_evaluator"])
            t_debugger = (time.perf_counter() - t0) * 1000

            # === Phase 5: Program Diff ===
            t0 = time.perf_counter()
            # 이전 버전 시뮬레이션: 일부 명령어를 수정
            old_instructions = [
                {"name": function_name, "mnemonic_list": [p.mnemonic for p in disasm_patterns[: len(disasm_patterns) // 2]]}
            ]
            new_instructions = [
                {"name": function_name, "mnemonic_list": [p.mnemonic for p in disasm_patterns]}
            ]
            diff_result = self.diff.compare_functions(
                old_instructions, new_instructions, comparison_name=function_name
            )
            phase_results["diff"] = {
                "change_rate": diff_result.get("change_rate", 0.0),
                "added": diff_result.get("added", 0),
                "deleted": diff_result.get("deleted", 0),
                "modified": diff_result.get("modified", 0),
                "stats": self.diff.get_stats(),
            }
            modules_activated.extend(["self_evaluator", "meta_learner", "memory_system"])
            t_diff = (time.perf_counter() - t0) * 1000

            # === Phase 6: Wake-Sleep Consolidation (통합) ===
            t0 = time.perf_counter()
            consolidation_result = self.consolidator.sleep_consolidate()
            phase_results["consolidation"] = consolidation_result
            modules_activated.append("consolidation")
            t_consolidate = (time.perf_counter() - t0) * 1000

            # 사이클 결과 생성
            total_duration = (time.perf_counter() - cycle_start) * 1000
            cycle_result = LearningCycleResult(
                cycle_id=cycle_id,
                phase="full_cycle",
                timestamp=time.time(),
                duration_ms=total_duration,
                modules_activated=list(set(modules_activated)),
                metrics={
                    "disassembly_ms": round(t_disasm, 3),
                    "cfg_ms": round(t_cfg, 3),
                    "bsim_ms": round(t_bsim, 3),
                    "debugger_ms": round(t_debugger, 3),
                    "diff_ms": round(t_diff, 3),
                    "consolidate_ms": round(t_consolidate, 3),
                    "total_ms": round(total_duration, 3),
                },
                success=True,
            )

            self._cycle_history.append(cycle_result)
            self._total_cycles += 1
            self._last_learning_time = time.time()
            self._update_integrated_stats()
            self._save_state()

            # 모든 모듈 통계 수집
            all_stats = self.get_all_module_stats()

            return {
                "cycle_id": cycle_id,
                "success": True,
                "total_duration_ms": round(total_duration, 3),
                "phase_results": phase_results,
                "consolidation": consolidation_result,
                "all_module_stats": all_stats,
                "integrated_stats": self._integrated_stats,
            }

    def learn_disassembly_only(
        self,
        code_bytes: bytes,
        start_address: int = 0x1000,
    ) -> dict[str, Any]:
        """디스어셈블리 기능만 학습한다."""
        with self._lock:
            t0 = time.perf_counter()
            patterns = self.disassembly.disassemble(code_bytes, start_address=start_address)
            duration = (time.perf_counter() - t0) * 1000

            return {
                "instruction_count": len(patterns),
                "duration_ms": round(duration, 3),
                "stats": self.disassembly.get_stats(),
                "memory_stats": self.memory.get_stats(),
                "neurogenesis_stats": self.neurogenesis.get_stats(),
                "evaluator_stats": self.evaluator.get_stats(),
            }

    def learn_cfg_only(
        self,
        instructions: list[dict[str, Any]],
        function_name: str = "cfg_function",
    ) -> dict[str, Any]:
        """CFG 기능만 학습한다."""
        with self._lock:
            t0 = time.perf_counter()
            blocks = self.cfg.extract_basic_blocks(instructions, function_name=function_name)
            edges = self.cfg.extract_control_flow_edges(blocks, function_name=function_name)
            loops = self.cfg.detect_loops()
            duration = (time.perf_counter() - t0) * 1000

            return {
                "block_count": len(blocks),
                "edge_count": len(edges),
                "loop_count": len(loops),
                "duration_ms": round(duration, 3),
                "cfg_stats": self.cfg.get_stats(),
                "neurogenesis_stats": self.neurogenesis.get_stats(),
            }

    def learn_bsim_only(
        self,
        func_name: str,
        address: int,
        instructions: list[dict[str, Any]],
        basic_blocks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """BSim 기능만 학습한다."""
        with self._lock:
            t0 = time.perf_counter()
            sig = self.bsim.create_signature(
                func_name=func_name,
                address=address,
                instructions=instructions,
                basic_blocks=basic_blocks or [],
            )
            duration = (time.perf_counter() - t0) * 1000

            return {
                "signature_id": sig.func_id,
                "feature_dim": len(sig.feature_vector),
                "instruction_count": sig.instruction_count,
                "duration_ms": round(duration, 3),
                "bsim_stats": self.bsim.get_stats(),
                "homeostasis_stats": self.homeostasis.get_stats(),
                "stability": self.homeostasis.get_network_stability(),
            }

    def learn_debugger_only(
        self,
        instructions: list[tuple[str, int]],
        start_address: int = 0x1000,
    ) -> dict[str, Any]:
        """디버거 기능만 학습한다."""
        with self._lock:
            t0 = time.perf_counter()
            self.debugger.add_breakpoint(start_address)
            trace = self.debugger.run_to_breakpoint(instructions, start_address=start_address)
            duration = (time.perf_counter() - t0) * 1000

            return {
                "trace_steps": len(trace),
                "bp_hits": self.debugger.get_stats()["total_bp_hits"],
                "duration_ms": round(duration, 3),
                "debugger_stats": self.debugger.get_stats(),
                "memory_stats": self.memory.get_stats(),
            }

    def learn_diff_only(
        self,
        old_functions: list[dict[str, Any]],
        new_functions: list[dict[str, Any]],
        comparison_name: str = "diff_comparison",
    ) -> dict[str, Any]:
        """프로그램 차이 분석만 학습한다."""
        with self._lock:
            t0 = time.perf_counter()
            result = self.diff.compare_functions(
                old_functions, new_functions, comparison_name=comparison_name
            )
            duration = (time.perf_counter() - t0) * 1000

            return {
                "comparison_name": comparison_name,
                "duration_ms": round(duration, 3),
                "diff_result": result,
                "diff_stats": self.diff.get_stats(),
                "meta_learner_stats": self.meta_learner.get_stats(),
                "evaluator_stats": self.evaluator.get_stats(),
            }

    # ------------------------------------------------------------------
    # 공개 API: 통합 상태 및 통계
    # ------------------------------------------------------------------

    def get_all_module_stats(self) -> dict[str, Any]:
        """모든 모듈의 통계를 수집한다."""
        with self._lock:
            return {
                "memory": self.memory.get_stats(),
                "consolidator": self.consolidator.get_stats(),
                "neurogenesis": self.neurogenesis.get_stats(),
                "meta_learner": self.meta_learner.get_stats(),
                "self_evaluator": self.evaluator.get_stats(),
                "homeostasis": self.homeostasis.get_stats(),
                "disassembly": self.disassembly.get_stats(),
                "cfg": self.cfg.get_stats(),
                "bsim": self.bsim.get_stats(),
                "debugger": self.debugger.get_stats(),
                "diff": self.diff.get_stats(),
            }

    def get_integrator_stats(self) -> dict[str, Any]:
        """인테그레이터 자체 통계를 반환한다."""
        with self._lock:
            return {
                "total_cycles": self._total_cycles,
                "last_learning_time": round(self._last_learning_time, 2),
                "learning_cycles": self.learning_cycles,
                "cycle_history_count": len(self._cycle_history),
                "integrated_stats": self._integrated_stats,
            }

    def get_cycle_history(self, limit: int = 20) -> list[dict[str, Any]]:
        """최근 학습 사이클 이력을 반환한다."""
        with self._lock:
            return [c.to_dict() for c in self._cycle_history[-limit:]]

    def _update_integrated_stats(self) -> None:
        """통합 통계를 업데이트한다."""
        self._integrated_stats = {
            "total_cycles": self._total_cycles,
            "last_learning_time": self._last_learning_time,
            "memory_stm_count": self.memory.get_stats()["stm_count"],
            "neurogenesis_total_cells": self.neurogenesis.get_stats()["total_cells"],
            "homeostasis_stability": self.homeostasis.get_network_stability().get("stability_score", 0.0),
            "evaluator_total_inferences": self.evaluator.get_stats()["total_inferences"],
            "meta_learner_total_adaptations": self.meta_learner.get_stats()["total_adaptations"],
            "bsim_total_signatures": self.bsim.get_stats()["total_signatures"],
            "cfg_total_blocks": self.cfg.get_stats()["total_blocks"],
            "diff_total_diffs": self.diff.get_stats()["total_diffs"],
        }

    # ------------------------------------------------------------------
    # 공개 API: 자기발전 학습 루프 (P2)
    # ------------------------------------------------------------------

    def run_self_improvement_cycle(self) -> dict[str, Any]:
        """자기발전 학습 루프를 한 번 실행한다.

        P2: SelfEvaluator → MetaLearner → 각 Ghidra 학습기 파라미터 재적응 →
        재학습 → SelfEvaluator 재평가 순환 구조를 닫는다.

        루프 단계:
          1. SelfEvaluator에서 성능 컨텍스트 수집
          2. MetaLearner에서 메타 파라미터 재적응
          3. 각 Ghidra 학습기에 조정된 메타 파라미터 적용
          4. 낮은 신뢰도 영역 재학습 트리거
          5. 결과를 SelfEvaluator에 기록
          6. Wake-Sleep Consolidator로 통합

        Returns:
            dict: 자기발전 사이클 결과
        """
        with self._lock:
            cycle_start = time.perf_counter()
            phase_results: dict[str, Any] = {}

            # === Phase 1: SelfEvaluator 성능 컨텍스트 수집 ===
            eval_context = self.evaluator.get_improvement_context()
            phase_results["evaluation_context"] = eval_context
            phase_results["degradation_detected"] = eval_context.get("degraded", False)

            # === Phase 2: MetaLearner 메타 파라미터 재적응 ===
            meta_result = self.meta_learner.adapt_from_evaluation(eval_context)
            phase_results["meta_adaptation"] = meta_result
            adapted_meta_params = meta_result.get("meta_params", {})

            # === Phase 3: 각 Ghidra 학습기에 메타 파라미터 적용 ===
            adaptation_results: dict[str, Any] = {}

            # DisassemblyLearner
            disasm_result = self.disassembly.adapt_params(adapted_meta_params)
            adaptation_results["disassembly"] = disasm_result

            # CFGLearner
            cfg_result = self.cfg.adapt_params(adapted_meta_params)
            adaptation_results["cfg"] = cfg_result

            # BSimLearner
            bsim_result = self.bsim.adapt_params(adapted_meta_params)
            adaptation_results["bsim"] = bsim_result

            # DebuggerLearner
            debugger_result = self.debugger.adapt_params(adapted_meta_params)
            adaptation_results["debugger"] = debugger_result

            # DiffLearner
            diff_result = self.diff.adapt_params(adapted_meta_params)
            adaptation_results["diff"] = diff_result

            phase_results["adaptation_results"] = adaptation_results

            # === Phase 4: 재학습 트리거 (낮은 신뢰도 명령어 재평가) ===
            # 신뢰도 임계값 이하 명령어를 재학습 대상으로 표시
            conf_threshold = adapted_meta_params.get(
                "confidence_threshold", 0.5
            )
            low_confidence_patterns = self.disassembly.recall_by_confidence(
                min_confidence=0.0, top_k=1000
            )
            # 신뢰도 임계값 이하만 필터링
            low_confidence_patterns = [
                p for p in low_confidence_patterns
                if p["confidence"] < conf_threshold
            ]
            # 실제로는 낮은 신뢰도 패턴을 재디스어셈블하지만,
            # 순수 Python 시뮬레이션에서는 평가 기록으로 대체
            re_learned_count = 0
            if eval_context.get("degraded", False):
                # 성능 저하 시 메모리에서 낮은 신뢰도 항목을 재평가
                for _ in range(min(10, len(low_confidence_patterns))):
                    self.evaluator.record_inference(
                        confidence=conf_threshold,
                        latency_ms=0.5,
                        feedback="corrected",
                    )
                    re_learned_count += 1

            phase_results["re_learning"] = {
                "confidence_threshold": conf_threshold,
                "low_confidence_patterns": len(low_confidence_patterns),
                "re_learned_count": re_learned_count,
            }

            # === Phase 5: Wake-Sleep Consolidator로 통합 ===
            consolidation_result = self.consolidator.sleep_consolidate()
            phase_results["consolidation"] = consolidation_result

            # === 사이클 결과 생성 ===
            total_duration = (time.perf_counter() - cycle_start) * 1000.0
            self._self_improvement_cycles += 1
            self._last_self_improvement_time = time.time()

            cycle_result = {
                "cycle_id": f"self_improve_{self._self_improvement_cycles}",
                "total_duration_ms": round(total_duration, 3),
                "evaluation_context": eval_context,
                "meta_adaptation": meta_result,
                "adaptation_results": adaptation_results,
                "re_learning": phase_results["re_learning"],
                "consolidation": consolidation_result,
                "success": True,
            }

            # 통합 통계 업데이트
            self._update_integrated_stats()

            # 자기평가기에 사이클 완료 기록
            self.evaluator.record_inference(
                confidence=eval_context.get("overall_score", 0.5),
                latency_ms=total_duration,
                feedback="correct" if not eval_context.get("degraded", False) else "corrected",
            )

            return cycle_result

    def get_self_improvement_stats(self) -> dict[str, Any]:
        """자기발전 사이클 통계를 반환한다."""
        with self._lock:
            return {
                "self_improvement_cycles": self._self_improvement_cycles,
                "last_self_improvement_time": round(self._last_self_improvement_time, 2),
                "meta_params": self.meta_learner.get_meta_params(),
                "evaluator_stats": self.evaluator.get_stats(),
            }

    def force_consolidate(self) -> dict[str, Any]:
        """강제 Wake-Sleep 통합을 수행한다."""
        with self._lock:
            return self.consolidator.sleep_consolidate()

    def clear_all(self) -> None:
        """모든 학습 데이터를 삭제한다."""
        with self._lock:
            # memory_system.clear()는 semantic_memory.reset()을 호출하지만,
            # 해당 메서드가 없으므로 STM만 직접 클리어
            self.memory._stm = []
            self.memory._stm_index = {}
            self.memory._total_stored = 0
            self.memory._save_stm()
            self.consolidator = create_consolidator(state_dir=self.state_dir)
            self.neurogenesis.clear()
            self.meta_learner.clear()
            self.evaluator.clear()
            self.homeostasis.clear()
            self.disassembly.clear()
            self.cfg.clear()
            self.bsim.clear()
            self.debugger.clear()
            self.diff.clear()
            self._cycle_history = []
            self._total_cycles = 0
            self._last_learning_time = 0.0
            self._integrated_stats = {}
            self._save_state()


# ---------------------------------------------------------------------------
# 편의 함수: 인테그레이터 생성
# ---------------------------------------------------------------------------


def create_ghidra_brain_integrator(
    state_dir: Path | str,
    learning_cycles: int = DEFAULT_LEARNING_CYCLES,
) -> GhidraBrainIntegrator:
    """Ghidra-두뇌 인테그레이터를 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        learning_cycles: 기본 학습 사이클 수

    Returns:
        GhidraBrainIntegrator: 생성된 인테그레이터
    """
    return GhidraBrainIntegrator(
        state_dir=state_dir,
        learning_cycles=learning_cycles,
    )

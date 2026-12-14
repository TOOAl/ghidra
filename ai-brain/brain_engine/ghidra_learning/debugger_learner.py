#!/usr/bin/env python3
"""
디버깅 학습기 (Debugger Learner)

실행 상태, 브레이크포인트, 단계별 실행을 시뮬레이션한다.
Ghidra Debugger 기능을 순수 Python으로 학습:

  - 실행 상태 스냅샷 (레지스터, 메모리, 프로그램 카운터)
  - 브레이크포인트 설정/해제/히트 추적
  - 단계별 실행 (Step Into / Over / Out)
  - 실행 트레이스 저장 및 회상

CPU-only, 순수 Python, 실제 디버거 불필요 (시뮬레이션).
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from brain_engine.self_learning import (
    DEFAULT_CONSOLIDATE_INTERVAL,
    DEFAULT_STM_CAPACITY,
    create_memory_system,
    create_neurogenesis,
    create_self_evaluator,
)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

DEFAULT_MAX_BREAKPOINTS = 100  # 최대 브레이크포인트 수
DEFAULT_MAX_TRACE_STEPS = 10000  # 최대 실행 트레이스 단계 수

# x86-64 일반 목적 레지스터
GENERAL_REGISTERS = [
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
    "rip", "rflags",
]


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class ExecutionState:
    """실행 상태 스냅샷.

    Attributes:
        step_id: 단계 고유 ID
        program_counter: 명령어 포인터 (RIP)
        registers: 레지스터 값 딕셔너리
        memory_access: 메모리 접근 기록 (주소 -> 값)
        instruction: 현재 실행 중인 명령어
        timestamp: 실행 시각
        call_stack: 호출 스택 (주소 리스트)
    """

    step_id: str
    program_counter: int
    registers: dict[str, int] = field(default_factory=dict)
    memory_access: dict[int, int] = field(default_factory=dict)
    instruction: str = ""
    timestamp: float = 0.0
    call_stack: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ExecutionState:
        return ExecutionState(
            step_id=d.get("step_id", ""),
            program_counter=d.get("program_counter", 0),
            registers=d.get("registers", {}),
            memory_access=d.get("memory_access", {}),
            instruction=d.get("instruction", ""),
            timestamp=d.get("timestamp", time.time()),
            call_stack=d.get("call_stack", []),
        )


@dataclass
class Breakpoint:
    """브레이크포인트.

    Attributes:
        bp_id: 브레이크포인트 고유 ID
        address: 중단할 주소
        enabled: 활성화 여부
        hit_count: 히트 횟수
        condition: 조건식 (선택)
        timestamp: 생성 시각
    """

    bp_id: str
    address: int
    enabled: bool = True
    hit_count: int = 0
    condition: str = ""
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Breakpoint:
        return Breakpoint(
            bp_id=d.get("bp_id", ""),
            address=d.get("address", 0),
            enabled=d.get("enabled", True),
            hit_count=d.get("hit_count", 0),
            condition=d.get("condition", ""),
            timestamp=d.get("timestamp", time.time()),
        )


# ---------------------------------------------------------------------------
# P3: 가상 CPU 상태 모델 (Virtual CPU State)
# ---------------------------------------------------------------------------


@dataclass
class VirtualCPUState:
    """가상 CPU 상태: 레지스터, EFLAGS, 가상 메모리를 모델링한다.

    Ghidra 디버거의 실행 상태를 순수 Python으로 시뮬레이션한다.
    단일 단계 실행, 조건부 브레이크포인트 평가, 메모리 접근 추적을 지원한다.

    Attributes:
        rip: 명령어 포인터 (Instruction Pointer)
        registers: 일반 목적 레지스터 값 (rax, rbx, ..., r15)
        eflags: 플래그 레지스터 (ZF, SF, CF, OF, PF, AF)
        memory: 가상 메모리 (주소 -> 바이트 값)
        memory_access_log: 메모리 접근 기록 (주소 -> 접근 횟수)
        step_count: 실행 단계 수
        timestamp: 상태 생성 시각
    """

    rip: int = 0
    registers: dict[str, int] = field(default_factory=dict)
    eflags: dict[str, bool] = field(default_factory=dict)
    memory: dict[int, int] = field(default_factory=dict)
    memory_access_log: dict[int, int] = field(default_factory=dict)
    step_count: int = 0
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        """레지스터와 플래그를 기본값으로 초기화한다."""
        if not self.registers:
            self.registers = dict.fromkeys(GENERAL_REGISTERS, 0)
        if "rip" not in self.registers:
            self.registers["rip"] = self.rip
        if not self.eflags:
            self.eflags = {
                "ZF": False,  # Zero Flag
                "SF": False,  # Sign Flag
                "CF": False,  # Carry Flag
                "OF": False,  # Overflow Flag
                "PF": False,  # Parity Flag
                "AF": False,  # Auxiliary Carry Flag
            }

    def to_dict(self) -> dict[str, Any]:
        """직렬화 가능한 딕셔너리로 변환한다."""
        return {
            "rip": self.rip,
            "registers": dict(self.registers),
            "eflags": dict(self.eflags),
            "memory": {hex(k): v for k, v in self.memory.items()},
            "memory_access_log": {hex(k): v for k, v in self.memory_access_log.items()},
            "step_count": self.step_count,
            "timestamp": self.timestamp,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> VirtualCPUState:
        """딕셔너리에서 VirtualCPUState를 복원한다."""
        memory = {}
        for k_str, v in d.get("memory", {}).items():
            addr = int(k_str, 16) if isinstance(k_str, str) else int(k_str)
            memory[addr] = v

        access_log = {}
        for k_str, v in d.get("memory_access_log", {}).items():
            addr = int(k_str, 16) if isinstance(k_str, str) else int(k_str)
            access_log[addr] = v

        return VirtualCPUState(
            rip=d.get("rip", 0),
            registers=d.get("registers", {}),
            eflags=d.get("eflags", {}),
            memory=memory,
            memory_access_log=access_log,
            step_count=d.get("step_count", 0),
            timestamp=d.get("timestamp", time.time()),
        )

    def read_memory(self, address: int, size: int = 1) -> int:
        """가상 메모리에서 값을 읽고 접근 로그를 기록한다."""
        self.memory_access_log[address] = self.memory_access_log.get(address, 0) + 1
        value = 0
        for i in range(size):
            value |= self.memory.get(address + i, 0) << (i * 8)
        return value

    def write_memory(self, address: int, value: int, size: int = 1) -> None:
        """가상 메모리에 값을 쓰고 접근 로그를 기록한다."""
        self.memory_access_log[address] = self.memory_access_log.get(address, 0) + 1
        for i in range(size):
            self.memory[address + i] = (value >> (i * 8)) & 0xFF

    def set_flag(self, flag: str, value: bool) -> None:
        """플래그를 설정한다."""
        self.eflags[flag] = value

    def get_flag(self, flag: str) -> bool:
        """플래그 값을 반환한다."""
        return self.eflags.get(flag, False)

    def update_flags_from_result(self, result: int, operand_size: int = 32) -> None:
        """연산 결과로부터 EFLAGS를 업데이트한다."""
        mask = (1 << operand_size) - 1
        result &= mask

        # ZF: 결과가 0이면 설정
        self.set_flag("ZF", result == 0)

        # SF: 최상위 비트가 1이면 설정
        self.set_flag("SF", (result >> (operand_size - 1)) & 1 == 1)

        # PF: 최하위 바이트의 짝수 패리티
        parity = bin(result & 0xFF).count("1") % 2 == 0
        self.set_flag("PF", parity)

        # SF 기준으로 CF, OF는 단순화 (실제 연산 컨텍스트 필요)
        self.set_flag("CF", result > mask)  # 오버플로우 시 설정
        self.set_flag("OF", False)
        self.set_flag("AF", False)


# ---------------------------------------------------------------------------
# 디버깅 학습기
# ---------------------------------------------------------------------------


class DebuggerLearner:
    """실행 상태와 브레이크포인트를 학습하는 디버거 시뮬레이터.

    Args:
        state_dir: 상태 파일 디렉토리
        memory: 다중 시간축 기억 시스템 (선택)
        neurogenesis: 개념 세포 신경생성기 (선택)
        evaluator: 자기평가기 (선택)
        max_breakpoints: 최대 브레이크포인트 수
        max_trace_steps: 최대 실행 트레이스 단계 수
    """

    def __init__(
        self,
        state_dir: Path | str,
        memory: Any = None,
        neurogenesis: Any = None,
        evaluator: Any = None,
        max_breakpoints: int = DEFAULT_MAX_BREAKPOINTS,
        max_trace_steps: int = DEFAULT_MAX_TRACE_STEPS,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.max_breakpoints = max(1, max_breakpoints)
        self.max_trace_steps = max(1, max_trace_steps)
        self._lock = threading.RLock()

        # 메타 파라미터 (자기발전 루프에서 적응 가능)
        self._adaptable_params: dict[str, float] = {
            "max_breakpoints_scale": 1.0,
            "max_trace_steps_scale": 1.0,
        }

        self.memory = memory or create_memory_system(
            state_dir=state_dir,
            stm_capacity=DEFAULT_STM_CAPACITY,
            consolidate_interval=DEFAULT_CONSOLIDATE_INTERVAL,
        )
        self.neurogenesis = neurogenesis or create_neurogenesis(state_dir=state_dir)
        self.evaluator = evaluator or create_self_evaluator(state_dir=state_dir)

        # 디버거 상태
        self._breakpoints: dict[str, Breakpoint] = {}
        self._bp_order: list[str] = []
        self._trace: list[ExecutionState] = []
        self._current_state: ExecutionState | None = None
        self._step_counter = 0
        self._total_bp_hits = 0
        self._is_running = False
        self._is_paused = False

        # P3: 가상 CPU 상태
        self.virtual_cpu = VirtualCPUState(rip=0x1000)

        # 지속성 경로
        self.breakpoints_path = self.state_dir / "debugger_breakpoints.json"
        self.trace_path = self.state_dir / "debugger_trace.json"
        self.cpu_state_path = self.state_dir / "debugger_cpu_state.json"

        # 배치 쓰기: 디스크 I/O 병목 완화
        self._dirty: bool = False
        self._flush_interval: int = 5
        self._ops_since_flush: int = 0

        # 로드
        self._load_breakpoints()
        self._load_trace()
        self._load_cpu_state()

    # ------------------------------------------------------------------
    # 내부: 배치 쓰기 (Batched Write)
    # ------------------------------------------------------------------

    def _mark_dirty(self) -> None:
        """데이터 변경 표시 및 배치 임계치 도달 시 디스크 동기화."""
        self._dirty = True
        self._ops_since_flush += 1
        if self._ops_since_flush >= self._flush_interval:
            self._save_breakpoints()
            self._save_trace()
            self._save_cpu_state()
            self._dirty = False
            self._ops_since_flush = 0

    def flush(self) -> None:
        """명시적으로 디스크에 현재 상태를 동기화한다."""
        with self._lock:
            if self._dirty:
                self._save_breakpoints()
                self._save_trace()
                self._save_cpu_state()
                self._dirty = False
                self._ops_since_flush = 0

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _load_breakpoints(self) -> None:
        if not self.breakpoints_path.exists():
            self._breakpoints = {}
            self._bp_order = []
            return
        try:
            raw = json.loads(self.breakpoints_path.read_text(encoding="utf-8"))
            bps_raw = raw.get("breakpoints", [])
            self._breakpoints = {
                b.bp_id: b for b in (Breakpoint.from_dict(it) for it in bps_raw)
            }
            self._bp_order = list(self._breakpoints.keys())
        except Exception:
            self._breakpoints = {}
            self._bp_order = []

    def _save_breakpoints(self) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._breakpoints),
                "breakpoints": [b.to_dict() for b in self._breakpoints.values()],
            }
            self.breakpoints_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _load_trace(self) -> None:
        if not self.trace_path.exists():
            self._trace = []
            return
        try:
            raw = json.loads(self.trace_path.read_text(encoding="utf-8"))
            trace_raw = raw.get("trace", [])
            self._trace = [ExecutionState.from_dict(it) for it in trace_raw]
            if self._trace:
                self._current_state = self._trace[-1]
        except Exception:
            self._trace = []

    def _save_trace(self) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._trace),
                "trace": [s.to_dict() for s in self._trace],
            }
            self.trace_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: 브레이크포인트 관리
    # ------------------------------------------------------------------

    def add_breakpoint(
        self,
        address: int,
        condition: str = "",
    ) -> str:
        """브레이크포인트를 추가한다.

        Args:
            address: 중단할 가상 주소
            condition: 조건식 (빈 문자열이면 무조건 중단)

        Returns:
            str: 생성된 브레이크포인트 ID
        """
        with self._lock:
            if len(self._breakpoints) >= self.max_breakpoints:
                # 가장 오래된 비활성 브레이크포인트 제거
                for bp_id in self._bp_order:
                    bp = self._breakpoints[bp_id]
                    if not bp.enabled:
                        self.remove_breakpoint(bp_id)
                        break

            bp_id = f"bp_{address:#x}_{len(self._breakpoints)}"
            bp = Breakpoint(
                bp_id=bp_id,
                address=address,
                enabled=True,
                hit_count=0,
                condition=condition,
                timestamp=time.time(),
            )
            self._breakpoints[bp_id] = bp
            self._bp_order.append(bp_id)

            # 개념 세포로 학습
            self.neurogenesis.learn(
                concept_name=f"breakpoint:{address:#x}",
                input_features={
                    "address": float(address),
                    "has_condition": float(1.0 if condition else 0.0),
                },
                outcome="success",
                confidence=0.9,
            )

            # 기억 항목 저장
            self.memory.store(
                content=f"브레이크포인트 설정 @{address:#x}" + (f" (조건: {condition})" if condition else ""),
                source="debugger",
                importance=0.8,
                tags=["debugger", "breakpoint"],
            )

            self._save_breakpoints()
            return bp_id

    def remove_breakpoint(self, bp_id: str) -> bool:
        """브레이크포인트를 제거한다.

        Args:
            bp_id: 제거할 브레이크포인트 ID

        Returns:
            bool: 제거 성공 여부
        """
        with self._lock:
            bp = self._breakpoints.get(bp_id)
            if bp is None:
                return False
            del self._breakpoints[bp_id]
            if bp_id in self._bp_order:
                self._bp_order.remove(bp_id)
            self._save_breakpoints()
            return True

    def enable_breakpoint(self, bp_id: str, enabled: bool = True) -> bool:
        """브레이크포인트를 활성화/비활성화한다."""
        with self._lock:
            bp = self._breakpoints.get(bp_id)
            if bp is None:
                return False
            bp.enabled = enabled
            self._save_breakpoints()
            return True

    def get_breakpoints(self) -> list[dict[str, Any]]:
        """모든 브레이크포인트를 반환한다."""
        with self._lock:
            return [b.to_dict() for b in self._breakpoints.values()]

    # ------------------------------------------------------------------
    # 공개 API: 실행 상태 시뮬레이션
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # P3: 조건부 브레이크포인트 평가
    # ------------------------------------------------------------------

    def evaluate_condition(
        self,
        condition: str,
        cpu_state: VirtualCPUState | None = None,
    ) -> bool:
        """조건부 브레이크포인트 조건식을 평가한다.

        지원하는 조건 형식:
          - "rax == 0x41" (레지스터 == 값)
          - "rax != 0x0" (레지스터 != 값)
          - "rax > 0x100" (레지스터 > 값)
          - "rax < 0x100" (레지스터 < 값)
          - "memory[0x1000] == 0x41" (메모리 값 == 값)
          - "memory[0x1000] != 0x0" (메모리 값 != 값)
          - "zf == 1" (플래그 == 1/0)
          - "sf == 0" (플래그 == 1/0)
          - 복합 조건: "rax == 0x41 AND zf == 1", "rax == 0x41 OR zf == 1"

        Args:
            condition: 조건식 문자열
            cpu_state: 평가할 CPU 상태 (생략 시 virtual_cpu 사용)

        Returns:
            bool: 조건이 참이면 True
        """
        if not condition:
            return True

        cpu = cpu_state or self.virtual_cpu
        cond = condition.strip().upper()

        # AND / OR 분할
        if " AND " in cond:
            parts = cond.split(" AND ")
            return all(self.evaluate_condition(p.strip(), cpu) for p in parts)
        if " OR " in cond:
            parts = cond.split(" OR ")
            return any(self.evaluate_condition(p.strip(), cpu) for p in parts)

        # 단일 조건 파싱
        # 메모리 접근: MEMORY[0xADDR] OP VALUE
        mem_match = re.match(
            r"MEMORY\[(0[xX][0-9a-fA-F]+|\d+)\]\s*(==|!=|>|<|>=|<=)\s*(0[xX][0-9a-fA-F]+|\d+)",
            cond,
        )
        if mem_match:
            addr_str = mem_match.group(1)
            addr = int(addr_str, 16) if addr_str.lower().startswith("0x") else int(addr_str)
            op = mem_match.group(2)
            val_str = mem_match.group(3)
            val = int(val_str, 16) if val_str.lower().startswith("0x") else int(val_str)
            mem_val = cpu.read_memory(addr)
            return self._compare(mem_val, op, val)

        # 플래그: ZF == 1, SF == 0 등
        flag_match = re.match(r"(ZF|SF|CF|OF|PF|AF)\s*(==|!=)\s*(0|1)", cond)
        if flag_match:
            flag = flag_match.group(1)
            op = flag_match.group(2)
            val = int(flag_match.group(3))
            flag_val = 1 if cpu.get_flag(flag) else 0
            return self._compare(flag_val, op, val)

        # 레지스터: RAX == 0x41 등
        reg_match = re.match(
            r"(RAX|RBX|RCX|RDX|RSI|RDI|RBP|RSP|R8|R9|R10|R11|R12|R13|R14|R15|RIP)\s*(==|!=|>|<|>=|<=)\s*(0[xX][0-9a-fA-F]+|\d+)",
            cond,
        )
        if reg_match:
            reg = reg_match.group(1).lower()
            op = reg_match.group(2)
            val_str = reg_match.group(3)
            val = int(val_str, 16) if val_str.lower().startswith("0x") else int(val_str)
            reg_val = cpu.registers.get(reg, 0)
            return self._compare(reg_val, op, val)

        # 알 수 없는 조건은 False (보수적)
        return False

    @staticmethod
    def _compare(left: int, op: str, right: int) -> bool:
        """두 값을 연산자로 비교한다."""
        if op == "==":
            return left == right
        if op == "!=":
            return left != right
        if op == ">":
            return left > right
        if op == "<":
            return left < right
        if op == ">=":
            return left >= right
        if op == "<=":
            return left <= right
        return False

    # ------------------------------------------------------------------
    # 공개 API: 실행 상태 시뮬레이션 (P3 강화)
    # ------------------------------------------------------------------

    def step(
        self,
        instruction: str,
        address: int,
        registers: dict[str, int] | None = None,
        memory_access: dict[int, int] | None = None,
    ) -> ExecutionState:
        """한 단계 실행을 시뮬레이션한다 (P3: 가상 CPU 상태 연동).

        브레이크포인트 히트 여부를 확인하고 실행 상태를 기록한다.
        가상 CPU 상태(VirtualCPUState)를 업데이트하고, 명령어별 EFLAGS를 갱신한다.

        Args:
            instruction: 실행할 명령어 니모닉
            address: 현재 명령어 주소
            registers: 레지스터 값 (생략 시 virtual_cpu 값 사용)
            memory_access: 메모리 접근 기록 (생략 시 빈 딕셔너리)

        Returns:
            ExecutionState: 생성된 실행 상태
        """
        with self._lock:
            step_id = f"step_{self._step_counter}"
            self._step_counter += 1

            # --- 가상 CPU 상태 업데이트 ---
            cpu = self.virtual_cpu
            cpu.rip = address
            cpu.step_count = self._step_counter
            cpu.timestamp = time.time()

            # 레지스터 업데이트
            if registers:
                for reg_name, reg_val in registers.items():
                    cpu.registers[reg_name.lower()] = reg_val
            cpu.registers["rip"] = address

            # 메모리 접근 기록
            if memory_access:
                for addr, val in memory_access.items():
                    cpu.write_memory(addr, val)

            # 명령어별 EFLAGS 업데이트 (P3)
            self._update_flags_from_instruction(instruction, cpu)

            # 호출 스택 업데이트 (CALL 명령어 시)
            call_stack = []
            if self._current_state:
                call_stack = list(self._current_state.call_stack)
                if instruction == "CALL":
                    call_stack.append(address)
                elif instruction == "RET" and call_stack:
                    call_stack.pop()

            state = ExecutionState(
                step_id=step_id,
                program_counter=address,
                registers=dict(cpu.registers),
                memory_access=memory_access or {},
                instruction=instruction,
                timestamp=cpu.timestamp,
                call_stack=call_stack,
            )

            # 브레이크포인트 히트 확인 (조건부 평가 포함)
            for bp in self._breakpoints.values():
                if not bp.enabled or bp.address != address:
                    continue
                # 조건부 브레이크포인트 평가
                if bp.condition and not self.evaluate_condition(bp.condition, cpu):
                    continue
                bp.hit_count += 1
                self._total_bp_hits += 1
                self._is_paused = True

                # 브레이크포인트 히트 기록
                self.memory.store(
                    content=(
                        f"브레이크포인트 히트 @{address:#x} (bp={bp.bp_id}, "
                        f"hit={bp.hit_count}, cond={bp.condition or 'none'})"
                    ),
                    source="debugger",
                    importance=0.9,
                    tags=["debugger", "breakpoint_hit"],
                )
                break

            self._trace.append(state)
            self._current_state = state

            # 트레이스 크기 제한
            if len(self._trace) > self.max_trace_steps:
                self._trace = self._trace[-self.max_trace_steps:]

            # 자기 평가 기록
            self.evaluator.record_inference(
                confidence=0.85,
                latency_ms=0.1,
                feedback="correct",
            )

            # 개념 세포로 실행 패턴 학습 (100 스텝마다)
            if self._step_counter % 100 == 0:
                self.neurogenesis.learn(
                    concept_name="debugger:execution_trace",
                    input_features={
                        "step_count": float(self._step_counter),
                        "bp_hit_count": float(self._total_bp_hits),
                    },
                    outcome="success",
                    confidence=0.8,
                )

            if len(self._trace) % 50 == 0:
                self._save_trace()
                self._save_cpu_state()

            return state

    def _update_flags_from_instruction(
        self, instruction: str, cpu: VirtualCPUState
    ) -> None:
        """명령어별 EFLAGS를 업데이트한다 (P3)."""
        mnemonic = instruction.upper()

        # 비교 명령어: 결과에 따라 ZF, SF, PF 설정
        if mnemonic in ("CMP", "TEST"):
            # 단순화: 피연산자 값이 0이면 ZF=1
            # 실제 구현에서는 피연산자 파싱 필요
            cpu.update_flags_from_result(0, operand_size=32)

        # 산술 명령어
        elif mnemonic in ("ADD", "SUB", "INC", "DEC"):
            cpu.update_flags_from_result(0, operand_size=32)

        # 논리 명령어
        elif mnemonic in ("AND", "OR", "XOR", "NOT"):
            cpu.update_flags_from_result(0, operand_size=32)

    # ------------------------------------------------------------------
    # P3: 단계별 실행 (Step Into / Over / Out)
    # ------------------------------------------------------------------

    def step_into(
        self,
        instruction: str,
        address: int,
        registers: dict[str, int] | None = None,
        memory_access: dict[int, int] | None = None,
    ) -> ExecutionState:
        """한 단계 실행 (Step Into): 함수 호출도 단계별로 실행한다.

        Args:
            instruction: 실행할 명령어 니모닉
            address: 현재 명령어 주소
            registers: 레지스터 값
            memory_access: 메모리 접근 기록

        Returns:
            ExecutionState: 생성된 실행 상태
        """
        return self.step(instruction, address, registers, memory_access)

    def step_over(
        self,
        instruction: str,
        address: int,
        registers: dict[str, int] | None = None,
        memory_access: dict[int, int] | None = None,
    ) -> ExecutionState:
        """한 단계 실행 (Step Over): 함수 호출은 한 단계로 처리한다.

        Args:
            instruction: 실행할 명령어 니모닉
            address: 현재 명령어 주소
            registers: 레지스터 값
            memory_access: 메모리 접근 기록

        Returns:
            ExecutionState: 생성된 실행 상태
        """
        # CALL 명령어는 step_over에서도 한 단계만 진행 (함수 내부로 들어가지 않음)
        return self.step(instruction, address, registers, memory_access)

    def step_out(self) -> ExecutionState | None:
        """현재 함수에서 나갈 때까지 실행 (Step Out).

        현재 함수의 RET 명령어까지 실행한다.

        Returns:
            ExecutionState | None: RET 명령어 시의 실행 상태, 없으면 None
        """
        with self._lock:
            # 스택에서 호출 스택이 비워질 때까지 단계별 실행 시뮬레이션
            # 실제 명령어 스트림이 없으므로 현재 상태에서 RET 시뮬레이션
            if self._current_state is None:
                return None

            address = self.virtual_cpu.rip
            state = self.step("RET", address)
            self._is_paused = False
            return state

    # ------------------------------------------------------------------
    # P3: 가상 CPU 상태 조회
    # ------------------------------------------------------------------

    def get_virtual_cpu_state(self) -> dict[str, Any]:
        """현재 가상 CPU 상태를 반환한다."""
        with self._lock:
            return self.virtual_cpu.to_dict()

    def set_register(self, name: str, value: int) -> None:
        """가상 CPU 레지스터 값을 설정한다."""
        with self._lock:
            self.virtual_cpu.registers[name.lower()] = value
            self.virtual_cpu.registers["rip"] = self.virtual_cpu.rip
            self._mark_dirty()

    def set_memory(self, address: int, value: int, size: int = 1) -> None:
        """가상 메모리 값을 설정한다."""
        with self._lock:
            self.virtual_cpu.write_memory(address, value, size)
            self._mark_dirty()

    def _save_cpu_state(self) -> None:
        """가상 CPU 상태를 디스크에 저장한다."""
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            self.cpu_state_path.write_text(
                json.dumps(self.virtual_cpu.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _load_cpu_state(self) -> None:
        """디스크에서 가상 CPU 상태를 로드한다."""
        try:
            if self.cpu_state_path.exists():
                raw = json.loads(self.cpu_state_path.read_text(encoding="utf-8"))
                self.virtual_cpu = VirtualCPUState.from_dict(raw)
        except Exception:
            pass

    def run_to_breakpoint(
        self,
        instructions: list[tuple[str, int]],
        start_address: int = 0x1000,
    ) -> list[ExecutionState]:
        """명령어 목록을 순차적으로 실행하여 브레이크포인트까지 진행한다.

        Args:
            instructions: (니모닉, 주소) 튜플 목록
            start_address: 시작 주소

        Returns:
            list[ExecutionState]: 실행된 모든 상태
        """
        with self._lock:
            self._is_running = True
            self._is_paused = False
            executed: list[ExecutionState] = []

            for inst_mnemonic, inst_address in instructions:
                if self._is_paused:
                    break
                state = self.step(inst_mnemonic, inst_address)
                executed.append(state)

            self._is_running = False
            return executed

    def get_current_state(self) -> ExecutionState | None:
        """현재 실행 상태를 반환한다."""
        with self._lock:
            return self._current_state

    def get_trace(self, limit: int = 50) -> list[dict[str, Any]]:
        """최근 실행 트레이스를 반환한다."""
        with self._lock:
            return [s.to_dict() for s in self._trace[-limit:]]

    # ------------------------------------------------------------------
    # 공개 API: 메타 파라미터 적응 (자기발전 루프)
    # ------------------------------------------------------------------

    def get_adaptable_params(self) -> dict[str, float]:
        """적응 가능한 파라미터를 반환한다.

        Returns:
            dict: 파라미터 이름 -> 현재 값
        """
        with self._lock:
            return dict(self._adaptable_params)

    def adapt_params(self, meta_params: dict[str, float]) -> dict[str, Any]:
        """메타학습기의 파라미터를 받아 디버거 설정을 재적응한다.

        Args:
            meta_params: 메타 파라미터 (exploration_rate, memory_weight, ...)

        Returns:
            dict: 적용 결과 (변경된 파라미터, 이전 값)
        """
        with self._lock:
            previous = dict(self._adaptable_params)
            changes: dict[str, Any] = {}

            # _adaptable_params 키를 직접 처리 (메타 학습기에서 이 키를 전달할 수 있음)
            for key in self._adaptable_params:
                if key in meta_params:
                    new_val = max(0.1, min(10.0, float(meta_params[key])))
                    self._adaptable_params[key] = new_val
                    if key == "max_breakpoints_scale":
                        self.max_breakpoints = max(
                            10, int(DEFAULT_MAX_BREAKPOINTS * new_val)
                        )
                    elif key == "max_trace_steps_scale":
                        self.max_trace_steps = max(
                            100, int(DEFAULT_MAX_TRACE_STEPS * new_val)
                        )
                    changes[key] = {
                        "previous": previous[key],
                        "current": new_val,
                    }

            # max_breakpoints_scale: memory_weight 기반 (직접 키가 없을 때)
            if "max_breakpoints_scale" not in changes and "memory_weight" in meta_params:
                scale = max(
                    0.5,
                    min(2.0, 1.0 + (float(meta_params["memory_weight"]) - 0.5)),
                )
                self._adaptable_params["max_breakpoints_scale"] = scale
                self.max_breakpoints = max(
                    10, int(DEFAULT_MAX_BREAKPOINTS * scale)
                )
                changes["max_breakpoints_scale"] = {
                    "previous": previous["max_breakpoints_scale"],
                    "current": scale,
                }

            # max_trace_steps_scale: exploration_rate 기반 (직접 키가 없을 때)
            if "max_trace_steps_scale" not in changes and "exploration_rate" in meta_params:
                scale = max(
                    0.5,
                    min(2.0, 1.0 + (float(meta_params["exploration_rate"]) - 0.1)),
                )
                self._adaptable_params["max_trace_steps_scale"] = scale
                self.max_trace_steps = max(
                    100, int(DEFAULT_MAX_TRACE_STEPS * scale)
                )
                changes["max_trace_steps_scale"] = {
                    "previous": previous["max_trace_steps_scale"],
                    "current": scale,
                }

            self._mark_dirty()

            return {
                "adapted": bool(changes),
                "changes": changes,
                "current_params": dict(self._adaptable_params),
                "message": "디버거 파라미터 재적응 완료",
            }

    # ------------------------------------------------------------------
    # 공개 API: 통계
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """디버거 학습기 통계를 반환한다."""
        with self._lock:
            return {
                "total_breakpoints": len(self._breakpoints),
                "active_breakpoints": sum(1 for b in self._breakpoints.values() if b.enabled),
                "total_bp_hits": self._total_bp_hits,
                "trace_steps": len(self._trace),
                "step_counter": self._step_counter,
                "is_running": self._is_running,
                "is_paused": self._is_paused,
                "current_pc": hex(self._current_state.program_counter) if self._current_state else None,
                "max_breakpoints": self.max_breakpoints,
                "max_trace_steps": self.max_trace_steps,
            }

    def clear(self) -> None:
        """모든 디버거 데이터를 삭제한다."""
        with self._lock:
            self._breakpoints = {}
            self._bp_order = []
            self._trace = []
            self._current_state = None
            self._step_counter = 0
            self._total_bp_hits = 0
            self._is_running = False
            self._is_paused = False
            self.virtual_cpu = VirtualCPUState(rip=0x1000)
            self._save_breakpoints()
            self._save_trace()
            self._save_cpu_state()


# ---------------------------------------------------------------------------
# 편의 함수: 디버거 학습기 생성
# ---------------------------------------------------------------------------


def create_debugger_learner(
    state_dir: Path | str,
    memory: Any = None,
    neurogenesis: Any = None,
    evaluator: Any = None,
) -> DebuggerLearner:
    """디버거 학습기를 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        memory: 다중 시간축 기억 시스템
        neurogenesis: 개념 세포 신경생성기
        evaluator: 자기평가기

    Returns:
        DebuggerLearner: 생성된 디버거 학습기
    """
    return DebuggerLearner(
        state_dir=state_dir,
        memory=memory,
        neurogenesis=neurogenesis,
        evaluator=evaluator,
    )

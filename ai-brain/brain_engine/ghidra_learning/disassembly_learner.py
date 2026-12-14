#!/usr/bin/env python3
"""
디스어셈블리 학습기 (Disassembly Learner) - P0 강화版

기계어 바이트 스트림을 x86/x64 명령어로 디코딩하고,
명령어 시퀀스를 다중 시간축 기억 시스템(STM+LTM)에 저장한다.

Ghidra 디스어셈블러의 핵심 능력을 순수 Python으로 학습:
  - PE/ELF 이진 파일 로드 (binary_loader 연동)
  - x86/x64 가변 길이 명령어 디코딩 (x86_disassembler 연동)
  - ModR/M, SIB, 변위, 즉시값 파싱
  - 명령어 신뢰도(confidence) 모델링
  - 함수 프롤로그/에필로그 기반 함수 경계 탐지
  - opcode 패턴 → memory_system(STM+LTM), neurogenesis, self_evaluator

제약: CPU-only, 순수 Python, 외부 디스어셈블러 라이브러리 불필요
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from brain_engine.ghidra_learning.binary_loader import (
    BinaryInfo,
    load_binary,
)
from brain_engine.ghidra_learning.x86_disassembler import (
    MAX_INSTRUCTION_LENGTH,
    REG32_NAMES,
    REG64_NAMES,
    DecodeError,
    Instruction,
    X86Disassembler,
)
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

DEFAULT_OPCODE_WINDOW = 16  # 명령어 시퀀스 윈도우 크기
DEFAULT_MAX_INSTRUCTIONS = 10000  # 최대 디스어셈블 명령어 수

# 함수 프롤로그 패턴 (x86/x64 공통)
# push rbp / push ebp; mov rbp, rsp / mov ebp, esp
FUNCTION_PROLOGUE_PATTERNS = [
    (b"\x55\x48\x89\xe5", "push rbp; mov rbp, rsp"),  # x64
    (b"\x55\x89\xe5", "push ebp; mov ebp, esp"),       # x86
    (b"\x48\x89\xe5", "mov rbp, rsp"),                 # x64 (omit push)
    (b"\x89\xe5", "mov ebp, esp"),                     # x86 (omit push)
]

# 함수 에필로그 패턴
FUNCTION_EPILOGUE_PATTERNS = [
    b"\x5d\xc3",           # pop rbp/ebp; ret
    b"\xc9\xc3",           # leave; ret
    b"\x48\x89\xec\x5d\xc3",  # mov rsp, rbp; pop rbp; ret (x64)
    b"\x89\xec\x5d\xc3",   # mov esp, ebp; pop ebp; ret (x86)
]

# opcode 바이트 → 니모닉 매핑 (하위 호용 및 간단 분석용, x86_disassembler가 우선)
OPCODE_MAP: dict[int, str] = {
    0x00: "ADD", 0x01: "ADD", 0x02: "ADD", 0x03: "ADD",
    0x08: "OR", 0x09: "OR", 0x0A: "OR", 0x0B: "OR",
    0x10: "ADC", 0x11: "ADC", 0x12: "ADC", 0x13: "ADC",
    0x18: "SBB", 0x19: "SBB", 0x1A: "SBB", 0x1B: "SBB",
    0x20: "AND", 0x21: "AND", 0x22: "AND", 0x23: "AND",
    0x28: "SUB", 0x29: "SUB", 0x2A: "SUB", 0x2B: "SUB",
    0x30: "XOR", 0x31: "XOR", 0x32: "XOR", 0x33: "XOR",
    0x38: "CMP", 0x39: "CMP", 0x3A: "CMP", 0x3B: "CMP",
    0x50: "PUSH", 0x51: "PUSH", 0x52: "PUSH", 0x53: "PUSH",
    0x54: "PUSH", 0x55: "PUSH", 0x56: "PUSH", 0x57: "PUSH",
    0x58: "POP", 0x59: "POP", 0x5A: "POP", 0x5B: "POP",
    0x5C: "POP", 0x5D: "POP", 0x5E: "POP", 0x5F: "POP",
    0x74: "JE", 0x75: "JNE", 0x76: "JBE", 0x77: "JA",
    0x78: "JS", 0x79: "JNS", 0x7A: "JP", 0x7B: "JNP",
    0x7C: "JL", 0x7D: "JGE", 0x7E: "JLE", 0x7F: "JG",
    0xE9: "JMP", 0xEB: "JMP", 0xE8: "CALL", 0xC3: "RET",
    0xC2: "RET", 0x90: "NOP", 0xCC: "INT3", 0xF4: "HLT",
    0x8B: "MOV", 0x89: "MOV", 0x88: "MOV", 0x8A: "MOV",
    0xB0: "MOV", 0xB1: "MOV", 0xB2: "MOV", 0xB3: "MOV",
    0xB4: "MOV", 0xB5: "MOV", 0xB6: "MOV", 0xB7: "MOV",
    0xB8: "MOV", 0xB9: "MOV", 0xBA: "MOV", 0xBB: "MOV",
    0xBC: "MOV", 0xBD: "MOV", 0xBE: "MOV", 0xBF: "MOV",
    0xFF: "CALL/INC/DEC",
}

# 명령어 카테고리 (개념 세포 개념 매핑)
INSTRUCTION_CATEGORIES: dict[str, str] = {
    "ADD": "arithmetic", "SUB": "arithmetic", "MUL": "arithmetic",
    "DIV": "arithmetic", "IMUL": "arithmetic", "IDIV": "arithmetic",
    "INC": "arithmetic", "DEC": "arithmetic", "NEG": "arithmetic",
    "AND": "logical", "OR": "logical", "XOR": "logical", "NOT": "logical",
    "SHL": "logical", "SHR": "logical", "SAL": "logical", "SAR": "logical",
    "CMP": "comparison", "TEST": "comparison",
    "JE": "control_flow", "JNE": "control_flow", "JZ": "control_flow",
    "JNZ": "control_flow", "JMP": "control_flow", "CALL": "control_flow",
    "RET": "control_flow", "JA": "control_flow",
    "JB": "control_flow", "JG": "control_flow", "JL": "control_flow",
    "PUSH": "stack", "POP": "stack",
    "MOV": "data_transfer", "MOVSX": "data_transfer", "MOVZX": "data_transfer",
    "LEA": "data_transfer", "XCHG": "data_transfer",
    "NOP": "other", "INT3": "other", "HLT": "other",
}


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class InstructionPattern:
    """디스어셈블된 명령어 패턴."""

    address: int
    opcode_bytes: str
    mnemonic: str
    category: str
    length: int
    operands: str = ""
    confidence: float = 1.0
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> InstructionPattern:
        return InstructionPattern(
            address=d.get("address", 0),
            opcode_bytes=d.get("opcode_bytes", ""),
            mnemonic=d.get("mnemonic", "UNKNOWN"),
            category=d.get("category", "other"),
            length=d.get("length", 1),
            operands=d.get("operands", ""),
            confidence=d.get("confidence", 1.0),
            timestamp=d.get("timestamp", time.time()),
        )


@dataclass
class FunctionBoundary:
    """탐지된 함수 경계 정보."""

    address: int
    name: str | None
    confidence: float  # 0.0 ~ 1.0
    evidence: list[str]  # "prologue", "call_target", "export_symbol", "alignment"
    size_hint: int = 0  # 바이트 단위 추정 크기

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DisassemblySession:
    """디스어셈블 세션 요약."""

    file_path: str
    file_format: str  # "PE" or "ELF"
    architecture: str
    entry_point: int
    image_base: int
    total_instructions: int
    total_functions: int
    total_failed_offsets: int
    avg_confidence: float
    duration_ms: float
    functions: list[FunctionBoundary] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 디스어셈블리 학습기
# ---------------------------------------------------------------------------


class DisassemblyLearner:
    """기계어 바이트를 opcode 패턴으로 학습하는 디스어셈블러.

    Args:
        state_dir: 상태 파일 디렉토리
        memory: 다중 시간축 기억 시스템 (선택)
        neurogenesis: 개념 세포 신경생성기 (선택)
        evaluator: 자기평가기 (선택)
        opcode_window: 명령어 시퀀스 윈도우 크기
        max_instructions: 최대 디스어셈블 명령어 수
        is_64bit: x64 모드 여부 (자동 판별 기본값 True)
    """

    def __init__(
        self,
        state_dir: Path | str,
        memory: Any = None,
        neurogenesis: Any = None,
        evaluator: Any = None,
        opcode_window: int = DEFAULT_OPCODE_WINDOW,
        max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
        is_64bit: bool = True,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.opcode_window = max(1, opcode_window)
        self.max_instructions = max(1, max_instructions)
        self.is_64bit = is_64bit
        self._lock = threading.RLock()

        # 의존성 주입 (없으면 새로 생성)
        self.memory = memory or create_memory_system(
            state_dir=state_dir,
            stm_capacity=DEFAULT_STM_CAPACITY,
            consolidate_interval=DEFAULT_CONSOLIDATE_INTERVAL,
        )
        self.neurogenesis = neurogenesis or create_neurogenesis(state_dir=state_dir)
        self.evaluator = evaluator or create_self_evaluator(state_dir=state_dir)

        # x86 디스어셈블러 인스턴스
        self.disassembler = X86Disassembler(is_64bit=is_64bit)

        # 디스어셈블 상태
        self._disassembled: list[InstructionPattern] = []
        self._address_map: dict[int, int] = {}  # address -> index in _disassembled
        self._total_disassembled = 0
        self._last_address = 0
        self._sessions: list[DisassemblySession] = []

        # 함수 경계 캐시
        self._function_boundaries: list[FunctionBoundary] = []

        # 메타 파라미터 (자기발전 루프에서 적응 가능)
        self._adaptable_params: dict[str, float] = {
            "confidence_threshold": 0.5,
            "max_instructions_scale": 1.0,
        }

        # 배치 쓰기: 디스크 I/O 병목 완화
        self._dirty: bool = False
        self._flush_interval: int = 10  # 10회 연산마다 디스크 동기화
        self._ops_since_flush: int = 0

        # 지속성 경로
        self.disasm_path = self.state_dir / "disassembly_patterns.json"
        self.session_path = self.state_dir / "disassembly_sessions.json"
        self.function_path = self.state_dir / "function_boundaries.json"

        # 로드
        self._load_disassembly()

    # ------------------------------------------------------------------
    # 내부: 배치 쓰기 (Batched Write)
    # ------------------------------------------------------------------

    def _mark_dirty(self) -> None:
        """데이터 변경 표시 및 배치 임계치 도달 시 디스크 동기화."""
        self._dirty = True
        self._ops_since_flush += 1
        if self._ops_since_flush >= self._flush_interval:
            self._save_disassembly()
            self._save_sessions()
            self._save_function_boundaries()
            self._dirty = False
            self._ops_since_flush = 0

    def flush(self) -> None:
        """명시적으로 디스크에 현재 상태를 동기화한다."""
        with self._lock:
            if self._dirty:
                self._save_disassembly()
                self._save_sessions()
                self._save_function_boundaries()
                self._dirty = False
                self._ops_since_flush = 0

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _load_disassembly(self) -> None:
        """디스크에서 디스어셈블 패턴을 로드한다."""
        if not self.disasm_path.exists():
            self._disassembled = []
            self._address_map = {}
            return
        try:
            raw = json.loads(self.disasm_path.read_text(encoding="utf-8"))
            patterns_raw = raw.get("patterns", [])
            self._disassembled = [
                InstructionPattern.from_dict(it) for it in patterns_raw
            ]
            self._address_map = {
                p.address: i for i, p in enumerate(self._disassembled)
            }
            self._total_disassembled = len(self._disassembled)
        except Exception:
            self._disassembled = []
            self._address_map = {}

    def _save_disassembly(self) -> None:
        """디스어셈블 패턴을 디스크에 저장한다."""
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._disassembled),
                "patterns": [p.to_dict() for p in self._disassembled],
            }
            self.disasm_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _save_sessions(self) -> None:
        """디스어셈블 세션을 디스크에 저장한다."""
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._sessions),
                "sessions": [s.to_dict() for s in self._sessions[-100:]],
            }
            self.session_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _save_function_boundaries(self) -> None:
        """함수 경계를 디스크에 저장한다."""
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._function_boundaries),
                "boundaries": [b.to_dict() for b in self._function_boundaries],
            }
            self.function_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: 이진 파일 디스어셈블 (P0 신규)
    # ------------------------------------------------------------------

    def disassemble_file(
        self,
        file_path: Path | str,
        max_instructions: int | None = None,
    ) -> DisassemblySession:
        """PE/ELF 이진 파일을 로드하고 실행 가능 섹션을 디스어셈블한다.

        Args:
            file_path: PE 또는 ELF 파일 경로
            max_instructions: 최대 디스어셈블 명령어 수

        Returns:
            DisassemblySession: 디스어셈블 세션 결과
        """
        start_time = time.perf_counter()

        # 1. 이진 파일 로드 (PE/ELF 파싱)
        binary_info = load_binary(file_path)

        # 아키텍처 자동 판별 (x86/x64만 지원, 기타는 기본값)
        arch = binary_info.architecture
        if arch in ("x86", "x64"):
            self.is_64bit = arch == "x64"
            self.disassembler = X86Disassembler(is_64bit=self.is_64bit)
            self.disassembler.reg_names = (
                REG64_NAMES if self.is_64bit else REG32_NAMES
            )

        # 2. 실행 가능 섹션별로 디스어셈블
        all_instructions: list[Instruction] = []
        failed_offsets_global: list[int] = []
        total_bytes = 0

        path = Path(file_path)
        raw_data = path.read_bytes()

        for section in binary_info.get_code_sections():
            # 섹션 바이트 읽기
            section_bytes = raw_data[section.raw_offset : section.raw_offset + section.raw_size]
            if not section_bytes:
                continue

            # 섹션 시작 가상 주소부터 디스어셈블
            result = self.disassembler.disassemble(
                section_bytes,
                start_address=section.virtual_address,
                max_instructions=self.max_instructions,
            )

            all_instructions.extend(result.instructions)
            failed_offsets_global.extend(result.failed_offsets)
            total_bytes += result.total_bytes

        # 3. 명령어 패턴으로 변환 및 두뇌 모듈 연동
        patterns: list[InstructionPattern] = []
        with self._lock:
            limit = max_instructions if max_instructions is not None else self.max_instructions
            count = 0

            for instr in all_instructions:
                if count >= limit:
                    break

                pattern = InstructionPattern(
                    address=instr.address,
                    opcode_bytes=instr.bytes,
                    mnemonic=instr.mnemonic,
                    category=instr.category,
                    length=instr.length,
                    operands=instr.operands,
                    confidence=instr.confidence,
                    timestamp=instr.timestamp,
                )

                patterns.append(pattern)
                self._disassembled.append(pattern)
                self._address_map[instr.address] = len(self._disassembled) - 1
                self._total_disassembled += 1
                self._last_address = instr.address + instr.length

                # 개념 세포로 학습 (neurogenesis 연동)
                self.neurogenesis.learn(
                    concept_name=f"opcode:{instr.mnemonic}",
                    input_features={
                        "opcode": float(int(instr.opcode_hex, 16)) if instr.opcode_hex else 0.0,
                        "length": float(instr.length),
                        "category_hash": float(hash(instr.category) % 1000) / 1000.0,
                        "confidence": instr.confidence,
                    },
                    outcome="success",
                    confidence=instr.confidence,
                )

                # 기억 항목 저장 (memory_system 연동)
                self.memory.store(
                    content=f"{instr.mnemonic} {instr.operands} @{instr.address:#x}",
                    source="disassembly",
                    importance=0.7,
                    tags=[instr.category, instr.mnemonic],
                )

                # 자기 평가 기록 (self_evaluator 연동)
                self.evaluator.record_inference(
                    confidence=instr.confidence,
                    latency_ms=0.1,
                    feedback="correct" if instr.confidence > 0.5 else "incorrect",
                )

                count += 1
                self._mark_dirty()

            # 4. 함수 경계 탐지
            functions = self._detect_function_boundaries(
                raw_data, binary_info, all_instructions
            )
            self._function_boundaries.extend(functions)

            # 5. 세션 기록
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            avg_conf = (
                sum(p.confidence for p in patterns) / len(patterns) if patterns else 0.0
            )

            session = DisassemblySession(
                file_path=str(file_path),
                file_format=binary_info.file_format,
                architecture=binary_info.architecture,
                entry_point=binary_info.entry_point,
                image_base=binary_info.image_base,
                total_instructions=len(patterns),
                total_functions=len(functions),
                total_failed_offsets=len(failed_offsets_global),
                avg_confidence=round(avg_conf, 4),
                duration_ms=round(duration_ms, 3),
                functions=functions,
            )
            self._sessions.append(session)

        # 배치 flush
        self.flush()

        return session

    def disassemble(
        self,
        code_bytes: bytes,
        start_address: int = 0x1000,
        max_instructions: int | None = None,
    ) -> list[InstructionPattern]:
        """기계어 바이트를 디스어셈블하여 명령어 패턴 목록을 반환한다.

        순수 Python x86/x64 디스어셈블러를 사용한다.
        기존 API와 하위 호환을 유지하며, X86Disassembler를 백엔드로 사용한다.

        Args:
            code_bytes: 기계어 바이트
            start_address: 시작 가상 주소
            max_instructions: 최대 디스어셈블 명령어 수 (생략 시 기본값)

        Returns:
            list[InstructionPattern]: 디스어셈블된 명령어 패턴 목록
        """
        start_time = time.perf_counter()

        with self._lock:
            limit = (
                max_instructions
                if max_instructions is not None
                else self.max_instructions
            )

            # X86Disassembler로 실제 디코딩
            result = self.disassembler.disassemble(
                code_bytes,
                start_address=start_address,
                max_instructions=limit,
            )

            patterns: list[InstructionPattern] = []
            count = 0

            for instr in result.instructions:
                if count >= limit:
                    break

                pattern = InstructionPattern(
                    address=instr.address,
                    opcode_bytes=instr.bytes,
                    mnemonic=instr.mnemonic,
                    category=instr.category,
                    length=instr.length,
                    operands=instr.operands,
                    confidence=instr.confidence,
                    timestamp=instr.timestamp,
                )

                patterns.append(pattern)
                self._disassembled.append(pattern)
                self._address_map[instr.address] = len(self._disassembled) - 1
                self._total_disassembled += 1
                self._last_address = instr.address + instr.length

                # 개념 세포로 학습 (neurogenesis 연동)
                self.neurogenesis.learn(
                    concept_name=f"opcode:{instr.mnemonic}",
                    input_features={
                        "opcode": float(int(instr.opcode_hex, 16)) if instr.opcode_hex else 0.0,
                        "length": float(instr.length),
                        "category_hash": float(hash(instr.category) % 1000) / 1000.0,
                        "confidence": instr.confidence,
                    },
                    outcome="success",
                    confidence=instr.confidence,
                )

                # 기억 항목 저장 (memory_system 연동)
                self.memory.store(
                    content=f"{instr.mnemonic} {instr.operands} @{instr.address:#x}",
                    source="disassembly",
                    importance=0.7,
                    tags=[instr.category, instr.mnemonic],
                )

                # 자기 평가 기록 (self_evaluator 연동)
                self.evaluator.record_inference(
                    confidence=instr.confidence,
                    latency_ms=0.1,
                    feedback="correct" if instr.confidence > 0.5 else "incorrect",
                )

                count += 1
                self._mark_dirty()

            # 배치 flush
            self.flush()

            duration_ms = (time.perf_counter() - start_time) * 1000.0
            # 세션 기록 (메모리 내)
            session = DisassemblySession(
                file_path="<memory>",
                file_format="RAW",
                architecture="x64" if self.is_64bit else "x86",
                entry_point=start_address,
                image_base=0,
                total_instructions=len(patterns),
                total_functions=0,
                total_failed_offsets=len(result.failed_offsets),
                avg_confidence=round(result.avg_confidence, 4),
                duration_ms=round(duration_ms, 3),
                functions=[],
            )
            self._sessions.append(session)

            return patterns

    # ------------------------------------------------------------------
    # 공개 API: 함수 경계 탐지
    # ------------------------------------------------------------------

    def _detect_function_boundaries(
        self,
        raw_data: bytes,
        binary_info: BinaryInfo,
        instructions: list[Instruction],
    ) -> list[FunctionBoundary]:
        """명령어 목록과 이진 정보에서 함수 경계를 탐지한다.

        탐지 신호:
          1. 함수 프롤로그 패턴 (push rbp; mov rbp, rsp 등)
          2. 이진 파일 내보내기(export) 심볼
          3. 진입점(entry point)
          4. CALL 명령어의 타겟 주소
        """
        boundaries: list[FunctionBoundary] = []
        seen_addresses: set[int] = set()

        def add_boundary(addr: int, name: str | None, conf: float, evidence: list[str]) -> None:
            if addr in seen_addresses:
                return
            seen_addresses.add(addr)
            boundaries.append(
                FunctionBoundary(
                    address=addr,
                    name=name,
                    confidence=conf,
                    evidence=evidence,
                )
            )

        # 1. 진입점
        add_boundary(
            binary_info.entry_point,
            "entry",
            0.95,
            ["entry_point"],
        )

        # 2. Export 심볼
        for exp in binary_info.exports:
            add_boundary(
                exp.address,
                exp.function_name,
                0.90,
                ["export_symbol"],
            )

        # 3. 프롤로그 패턴 스캔
        for instr in instructions:
            if instr.mnemonic in ("PUSH",) and instr.address + MAX_INSTRUCTION_LENGTH < len(raw_data):
                # 다음 명령어가 mov rbp, rsp 형태인지 확인 (주소 기반 조회)
                next_addr = instr.address + instr.length
                next_instr = self._find_instruction_at(instructions, next_addr)
                if next_instr and next_instr.mnemonic == "MOV" and "rbp" in instr.operands.lower():
                    add_boundary(
                        instr.address,
                        None,
                        0.85,
                        ["prologue"],
                    )

        # 4. 단순 패턴 바이트 스캔 (프롤로그 바이트 시퀀스)
        for pattern_bytes, _pattern_desc in FUNCTION_PROLOGUE_PATTERNS:
            search_from = 0
            while True:
                idx = raw_data.find(pattern_bytes, search_from)
                if idx == -1:
                    break
                # 섹션 내 가상 주소로 변환 (간단화: 파일 오프셋을 주소로 사용)
                vaddr = idx  # 실제로는 섹션 매핑 필요
                add_boundary(vaddr, None, 0.75, ["prologue_bytes"])
                search_from = idx + 1

        # 신뢰도 순 정렬
        boundaries.sort(key=lambda b: b.confidence, reverse=True)
        return boundaries

    def _find_instruction_at(
        self, instructions: list[Instruction], address: int
    ) -> Instruction | None:
        """주소에 해당하는 명령어를 반환한다."""
        for instr in instructions:
            if instr.address == address:
                return instr
        return None

    def detect_functions(self) -> list[FunctionBoundary]:
        """탐지된 함수 경계를 반환한다."""
        with self._lock:
            return list(self._function_boundaries)

    # ------------------------------------------------------------------
    # 공개 API: 명령어 시퀀스 회상
    # ------------------------------------------------------------------

    def recall_sequence(
        self,
        query_mnemonic: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """특정 니모닉의 명령어 패턴을 기억에서 회상한다.

        Args:
            query_mnemonic: 검색할 명령어 니모닉
            top_k: 반환할 최대 개수

        Returns:
            list[dict]: 회상된 명령어 패턴
        """
        with self._lock:
            results: list[dict[str, Any]] = []
            for pattern in self._disassembled:
                if pattern.mnemonic == query_mnemonic:
                    results.append(
                        {
                            "address": pattern.address,
                            "mnemonic": pattern.mnemonic,
                            "category": pattern.category,
                            "length": pattern.length,
                            "confidence": pattern.confidence,
                            "timestamp": pattern.timestamp,
                        }
                    )
                    if len(results) >= top_k:
                        break

            results.sort(key=lambda x: x["confidence"], reverse=True)
            return results[:top_k]

    def recall_by_category(
        self,
        category: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """특정 카테고리의 명령어 패턴을 회상한다.

        Args:
            category: 명령어 카테고리 (arithmetic, control_flow 등)
            top_k: 반환할 최대 개수

        Returns:
            list[dict]: 회상된 명령어 패턴
        """
        with self._lock:
            results: list[dict[str, Any]] = []
            for pattern in self._disassembled:
                if pattern.category == category:
                    results.append(
                        {
                            "address": pattern.address,
                            "mnemonic": pattern.mnemonic,
                            "category": pattern.category,
                            "confidence": pattern.confidence,
                        }
                    )
                    if len(results) >= top_k:
                        break
            results.sort(key=lambda x: x["confidence"], reverse=True)
            return results[:top_k]

    def recall_by_confidence(
        self,
        min_confidence: float = 0.8,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """최소 신뢰도 이상의 명령어 패턴을 회상한다.

        Args:
            min_confidence: 최소 신뢰도 (0.0 ~ 1.0)
            top_k: 반환할 최대 개수

        Returns:
            list[dict]: 회상된 명령어 패턴
        """
        with self._lock:
            results: list[dict[str, Any]] = []
            for pattern in self._disassembled:
                if pattern.confidence >= min_confidence:
                    results.append(
                        {
                            "address": pattern.address,
                            "mnemonic": pattern.mnemonic,
                            "category": pattern.category,
                            "confidence": pattern.confidence,
                            "operands": pattern.operands,
                        }
                    )
                    if len(results) >= top_k:
                        break
            results.sort(key=lambda x: x["confidence"], reverse=True)
            return results[:top_k]

    # ------------------------------------------------------------------
    # 공개 API: 통계
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """디스어셈블러 통계를 반환한다."""
        with self._lock:
            category_counts: dict[str, int] = {}
            mnemonic_counts: dict[str, int] = {}
            confidence_sum = 0.0

            for p in self._disassembled:
                category_counts[p.category] = category_counts.get(p.category, 0) + 1
                mnemonic_counts[p.mnemonic] = mnemonic_counts.get(p.mnemonic, 0) + 1
                confidence_sum += p.confidence

            avg_confidence = (
                confidence_sum / len(self._disassembled)
                if self._disassembled
                else 0.0
            )

            return {
                "total_disassembled": self._total_disassembled,
                "stored_count": len(self._disassembled),
                "last_address": hex(self._last_address),
                "avg_confidence": round(avg_confidence, 4),
                "category_distribution": category_counts,
                "top_mnemonics": dict(
                    sorted(mnemonic_counts.items(), key=lambda x: x[1], reverse=True)[:10]
                ),
                "opcode_window": self.opcode_window,
                "max_instructions": self.max_instructions,
                "is_64bit": self.is_64bit,
                "function_boundaries": len(self._function_boundaries),
                "sessions": len(self._sessions),
                "dirty": self._dirty,
                "ops_since_flush": self._ops_since_flush,
            }

    def get_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """최근 디스어셈블 세션 목록을 반환한다."""
        with self._lock:
            return [s.to_dict() for s in self._sessions[-limit:]]

    def get_function_boundaries(self) -> list[dict[str, Any]]:
        """탐지된 함수 경계를 반환한다."""
        with self._lock:
            return [b.to_dict() for b in self._function_boundaries]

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
        """메타학습기의 파라미터를 받아 디스어셈블러 설정을 재적응한다.

        Args:
            meta_params: 메타 파라미터 (learning_rate, confidence_threshold, adaptation_rate, ...)

        Returns:
            dict: 적용 결과 (변경된 파라미터, 이전 값)
        """
        with self._lock:
            previous = dict(self._adaptable_params)
            changes: dict[str, Any] = {}

            # confidence_threshold: 메타 파라미터의 confidence_threshold 또는 학습률 기반
            if "confidence_threshold" in meta_params:
                new_val = max(0.1, min(0.9, float(meta_params["confidence_threshold"])))
                self._adaptable_params["confidence_threshold"] = new_val
                changes["confidence_threshold"] = {
                    "previous": previous["confidence_threshold"],
                    "current": new_val,
                }

            # max_instructions_scale: exploration_rate 기반으로 명령어 수 상한 조정
            if "exploration_rate" in meta_params:
                scale = max(0.5, min(2.0, 1.0 + float(meta_params["exploration_rate"]) - 0.1))
                self._adaptable_params["max_instructions_scale"] = scale
                changes["max_instructions_scale"] = {
                    "previous": previous["max_instructions_scale"],
                    "current": scale,
                }
                # 실제 max_instructions에 반영
                self.max_instructions = max(
                    100, int(DEFAULT_MAX_INSTRUCTIONS * scale)
                )

            self._mark_dirty()

            return {
                "adapted": bool(changes),
                "changes": changes,
                "current_params": dict(self._adaptable_params),
                "message": "디스어셈블러 파라미터 재적응 완료",
            }

    def clear(self) -> None:
        """모든 디스어셈블 결과를 삭제한다."""
        with self._lock:
            self._disassembled = []
            self._address_map = {}
            self._total_disassembled = 0
            self._last_address = 0
            self._function_boundaries = []
            self._sessions = []
            self._dirty = False
            self._ops_since_flush = 0
            self._save_disassembly()
            self._save_sessions()
            self._save_function_boundaries()


# ---------------------------------------------------------------------------
# 편의 함수: 디스어셈블러 생성
# ---------------------------------------------------------------------------


def create_disassembly_learner(
    state_dir: Path | str,
    memory: Any = None,
    neurogenesis: Any = None,
    evaluator: Any = None,
) -> DisassemblyLearner:
    """디스어셈블리 학습기를 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        memory: 다중 시간축 기억 시스템
        neurogenesis: 개념 세포 신경생성기
        evaluator: 자기평가기

    Returns:
        DisassemblyLearner: 생성된 디스어셈블리 학습기
    """
    return DisassemblyLearner(
        state_dir=state_dir,
        memory=memory,
        neurogenesis=neurogenesis,
        evaluator=evaluator,
    )


__all__ = [
    "DisassemblyLearner",
    "InstructionPattern",
    "FunctionBoundary",
    "DisassemblySession",
    "X86Disassembler",
    "DecodeError",
    "create_disassembly_learner",
    "DEFAULT_OPCODE_WINDOW",
    "DEFAULT_MAX_INSTRUCTIONS",
    "OPCODE_MAP",
    "INSTRUCTION_CATEGORIES",
]

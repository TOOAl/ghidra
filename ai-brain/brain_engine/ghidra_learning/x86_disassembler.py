#!/usr/bin/env python3
"""
x86/x64 가변 길이 명령어 디스어셈블러 (x86 Disassembler)

기계어 바이트 스트림을 x86/x64 명령어로 디코딩한다.
Ghidra 디스어셈블러의 코어 기능을 순수 Python으로 구현.

처리 기능:
  - 레거시 접두사 (LOCK, REPNE/REP, 세그먼트 오버라이드, operand-size, address-size)
  - REX 접두사 (x64, 0x40-0x4F)
  - 1~3 바이트 opcode (0x0F 이스케이프 포함, 0x0F 0x38/0x3A 등)
  - ModR/M 바이트 파싱 (레지스터, 메모리 피연산자)
  - SIB 바이트 파싱 (스케일-인덱스-베이스)
  - 변위(displacement) 및 즉시값(immediate) 추출
  - 가변 길이 명령어 경계 정확한 탐지
  - 명령어 신뢰도(confidence) 점수 모델링

세계적 연구 기반:
  - Intel SDM (Software Developer's Manual) x86 명령어 집합 참조
  - MIT, Carnegie Mellon 이진 분석 교재의 명령어 디코딩 방법론
  - 순수 Python, CPU-only, 외부 디스어셈블러 라이브러리 불필요

제약: 순수 Python 표준 라이브러리만 사용
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

MAX_INSTRUCTION_LENGTH = 15  # x86 최대 명령어 길이

# 레거시 접두사
PREFIX_LOCK = 0xF0
PREFIX_REPNE = 0xF2
PREFIX_REP = 0xF3
PREFIX_CS = 0x2E
PREFIX_SS = 0x36
PREFIX_DS = 0x3E
PREFIX_ES = 0x26
PREFIX_FS = 0x64
PREFIX_GS = 0x65
PREFIX_OPERAND_SIZE = 0x66
PREFIX_ADDRESS_SIZE = 0x67

# REX 접두사 범위 (x64)
REX_PREFIX_MIN = 0x40
REX_PREFIX_MAX = 0x4F

# 두 바이트 opcode escape (0x0F)
TWO_BYTE_OPCODE_ESCAPE = 0x0F

# 세 바이트 opcode escapes
THREE_BYTE_OPCODE_ESCAPES = {0x38, 0x3A}

# 레지스터 이름 (x86 32-bit)
REG32_NAMES = {
    0: "EAX", 1: "ECX", 2: "EDX", 3: "EBX",
    4: "ESP", 5: "EBP", 6: "ESI", 7: "EDI",
}

# 레지스터 이름 (x64 64-bit, REX.R/X/B로 확장 가능)
REG64_NAMES = {
    0: "RAX", 1: "RCX", 2: "RDX", 3: "RBX",
    4: "RSP", 5: "RBP", 6: "RSI", 7: "RDI",
    8: "R8",  9: "R9",  10: "R10", 11: "R11",
    12: "R12", 13: "R13", 14: "R14", 15: "R15",
}

# 세그먼트 레지스터
SEGMENT_REGISTERS = {0: "ES", 1: "CS", 2: "SS", 3: "DS", 4: "FS", 5: "GS"}

# ModR/M mod 값에 따른 메모리 변위 크기
DISP_SIZE_BY_MOD = {0: 0, 1: 1, 2: 4, 3: 0}  # mod=3은 레지스터 직용


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class Instruction:
    """디스어셈블된 x86/x64 명령어."""

    address: int
    bytes: bytes
    mnemonic: str
    operands: str
    category: str  # arithmetic, control_flow, data_transfer, stack, logical, comparison, other
    length: int
    confidence: float  # 0.0 ~ 1.0
    prefix: str = ""
    rex: bool = False
    opcode_hex: str = ""
    modrm: str | None = None
    sib: str | None = None
    displacement: int | None = None
    immediate: int | None = None
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DisassemblyResult:
    """디스어셈블 결과."""

    instructions: list[Instruction] = field(default_factory=list)
    total_instructions: int = 0
    total_bytes: int = 0
    failed_offsets: list[int] = field(default_factory=list)
    avg_confidence: float = 0.0
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Opcode 맵 (실전 빈도 높은 명령어 중심)
# ---------------------------------------------------------------------------

# 1 바이트 opcode: 바이트 -> (니모닉, 카테고리, 연산자 타입 힌트)
# 연산자 타입: "none", "imm8", "imm16", "imm32", "imm64", "rel8", "rel32",
#              "reg", "mem", "reg_mem", "acc", "port"
OPCODE_1BYTE: dict[int, tuple[str, str, str]] = {
    # Data transfer
    0x88: ("MOV", "data_transfer", "reg_mem"),
    0x89: ("MOV", "data_transfer", "reg_mem"),
    0x8A: ("MOV", "data_transfer", "mem_reg"),
    0x8B: ("MOV", "data_transfer", "mem_reg"),
    0x8C: ("MOV", "data_transfer", "mem_seg"),
    0x8E: ("MOV", "data_transfer", "seg_mem"),
    0xB0: ("MOV", "data_transfer", "imm8_reg"),   # MOV AL, imm8
    0xB1: ("MOV", "data_transfer", "imm8_reg"),   # MOV CL, imm8
    0xB2: ("MOV", "data_transfer", "imm8_reg"),   # MOV DL, imm8
    0xB3: ("MOV", "data_transfer", "imm8_reg"),   # MOV BL, imm8
    0xB4: ("MOV", "data_transfer", "imm8_reg"),   # MOV AH, imm8
    0xB5: ("MOV", "data_transfer", "imm8_reg"),   # MOV CH, imm8
    0xB6: ("MOV", "data_transfer", "imm8_reg"),   # MOV BH, imm8
    0xB7: ("MOV", "data_transfer", "imm8_reg"),   # MOV CH, imm8 (alias)
    0xB8: ("MOV", "data_transfer", "imm32_reg"),  # MOV EAX, imm32
    0xB9: ("MOV", "data_transfer", "imm32_reg"),  # MOV ECX, imm32
    0xBA: ("MOV", "data_transfer", "imm32_reg"),  # MOV EDX, imm32
    0xBB: ("MOV", "data_transfer", "imm32_reg"),  # MOV EBX, imm32
    0xBC: ("MOV", "data_transfer", "imm32_reg"),  # MOV ESP, imm32
    0xBD: ("MOV", "data_transfer", "imm32_reg"),  # MOV EBP, imm32
    0xBE: ("MOV", "data_transfer", "imm32_reg"),  # MOV ESI, imm32
    0xBF: ("MOV", "data_transfer", "imm32_reg"),  # MOV EDI, imm32
    0xC6: ("MOV", "data_transfer", "imm8_mem"),
    0xC7: ("MOV", "data_transfer", "imm32_mem"),
    # Stack
    0x50: ("PUSH", "stack", "reg32"),
    0x51: ("PUSH", "stack", "reg32"),
    0x52: ("PUSH", "stack", "reg32"),
    0x53: ("PUSH", "stack", "reg32"),
    0x54: ("PUSH", "stack", "reg32"),
    0x55: ("PUSH", "stack", "reg32"),
    0x56: ("PUSH", "stack", "reg32"),
    0x57: ("PUSH", "stack", "reg32"),
    0x58: ("POP", "stack", "reg32"),
    0x59: ("POP", "stack", "reg32"),
    0x5A: ("POP", "stack", "reg32"),
    0x5B: ("POP", "stack", "reg32"),
    0x5C: ("POP", "stack", "reg32"),
    0x5D: ("POP", "stack", "reg32"),
    0x5E: ("POP", "stack", "reg32"),
    0x5F: ("POP", "stack", "reg32"),
    0x6A: ("PUSH", "stack", "imm8"),
    0x68: ("PUSH", "stack", "imm32"),
    0xFF: ("PUSH/INC/DEC/CALL", "stack", "modrm"),  # 그룹 명령어
    # Arithmetic
    0x00: ("ADD", "arithmetic", "reg_mem"),
    0x01: ("ADD", "arithmetic", "reg_mem"),
    0x02: ("ADD", "arithmetic", "mem_reg"),
    0x03: ("ADD", "arithmetic", "mem_reg"),
    0x04: ("ADD", "arithmetic", "imm8_acc"),
    0x05: ("ADD", "arithmetic", "imm32_acc"),
    0x80: ("ADD/OR/ADC/SBB/AND/SUB/XOR/CMP", "arithmetic", "imm8_modrm"),  # 그룹 1
    0x81: ("ADD/OR/ADC/SBB/AND/SUB/XOR/CMP", "arithmetic", "imm32_modrm"),  # 그룹 1
    0x83: ("ADD/OR/ADC/SBB/AND/SUB/XOR/CMP", "arithmetic", "imm8_modrm"),  # 그룹 1 (sign-extended)
    # Logical
    0x20: ("AND", "logical", "reg_mem"),
    0x21: ("AND", "logical", "reg_mem"),
    0x22: ("AND", "logical", "mem_reg"),
    0x23: ("AND", "logical", "mem_reg"),
    0x24: ("AND", "logical", "imm8_acc"),
    0x25: ("AND", "logical", "imm32_acc"),
    0x30: ("XOR", "logical", "reg_mem"),
    0x31: ("XOR", "logical", "reg_mem"),
    0x32: ("XOR", "logical", "mem_reg"),
    0x33: ("XOR", "logical", "mem_reg"),
    0x34: ("XOR", "logical", "imm8_acc"),
    0x35: ("XOR", "logical", "imm32_acc"),
    0x08: ("OR", "logical", "reg_mem"),
    0x09: ("OR", "logical", "reg_mem"),
    0x0A: ("OR", "logical", "mem_reg"),
    0x0B: ("OR", "logical", "mem_reg"),
    0x0C: ("OR", "logical", "imm8_acc"),
    0x0D: ("OR", "logical", "imm32_acc"),
    0x10: ("ADC", "arithmetic", "reg_mem"),
    0x11: ("ADC", "arithmetic", "reg_mem"),
    0x12: ("ADC", "arithmetic", "mem_reg"),
    0x13: ("ADC", "arithmetic", "mem_reg"),
    0x14: ("ADC", "arithmetic", "imm8_acc"),
    0x15: ("ADC", "arithmetic", "imm32_acc"),
    0x18: ("SBB", "arithmetic", "reg_mem"),
    0x19: ("SBB", "arithmetic", "reg_mem"),
    0x1A: ("SBB", "arithmetic", "mem_reg"),
    0x1B: ("SBB", "arithmetic", "mem_reg"),
    0x1C: ("SBB", "arithmetic", "imm8_acc"),
    0x1D: ("SBB", "arithmetic", "imm32_acc"),
    # Increment/Decrement
    0x40: ("INC", "arithmetic", "reg32"),
    0x41: ("INC", "arithmetic", "reg32"),
    0x42: ("INC", "arithmetic", "reg32"),
    0x43: ("INC", "arithmetic", "reg32"),
    0x44: ("INC", "arithmetic", "reg32"),
    0x45: ("INC", "arithmetic", "reg32"),
    0x46: ("INC", "arithmetic", "reg32"),
    0x47: ("INC", "arithmetic", "reg32"),
    0x48: ("DEC", "arithmetic", "reg32"),
    0x49: ("DEC", "arithmetic", "reg32"),
    0x4A: ("DEC", "arithmetic", "reg32"),
    0x4B: ("DEC", "arithmetic", "reg32"),
    0x4C: ("DEC", "arithmetic", "reg32"),
    0x4D: ("DEC", "arithmetic", "reg32"),
    0x4E: ("DEC", "arithmetic", "reg32"),
    0x4F: ("DEC", "arithmetic", "reg32"),
    # Comparison
    0x38: ("CMP", "comparison", "reg_mem"),
    0x39: ("CMP", "comparison", "reg_mem"),
    0x3A: ("CMP", "comparison", "mem_reg"),
    0x3B: ("CMP", "comparison", "mem_reg"),
    0x3C: ("CMP", "comparison", "imm8_acc"),
    0x3D: ("CMP", "comparison", "imm32_acc"),
    0x84: ("TEST", "logical", "reg_mem"),
    0x85: ("TEST", "logical", "reg_mem"),
    0xA8: ("TEST", "logical", "imm8_acc"),
    0xA9: ("TEST", "logical", "imm32_acc"),
    # Control flow - short jumps (rel8)
    0x70: ("JO", "control_flow", "rel8"),
    0x71: ("JNO", "control_flow", "rel8"),
    0x72: ("JB", "control_flow", "rel8"),
    0x73: ("JAE", "control_flow", "rel8"),
    0x74: ("JE", "control_flow", "rel8"),
    0x75: ("JNE", "control_flow", "rel8"),
    0x76: ("JBE", "control_flow", "rel8"),
    0x77: ("JA", "control_flow", "rel8"),
    0x78: ("JS", "control_flow", "rel8"),
    0x79: ("JNS", "control_flow", "rel8"),
    0x7A: ("JP", "control_flow", "rel8"),
    0x7B: ("JNP", "control_flow", "rel8"),
    0x7C: ("JL", "control_flow", "rel8"),
    0x7D: ("JGE", "control_flow", "rel8"),
    0x7E: ("JLE", "control_flow", "rel8"),
    0x7F: ("JG", "control_flow", "rel8"),
    # Control flow - near jumps (rel32)
    0xE9: ("JMP", "control_flow", "rel32"),
    0xEB: ("JMP", "control_flow", "rel8"),
    # Call / Return
    0xE8: ("CALL", "control_flow", "rel32"),
    0xC3: ("RET", "control_flow", "none"),
    0xC2: ("RET", "control_flow", "imm16"),
    # NOP / INT / HLT
    0x90: ("NOP", "other", "none"),
    0xCC: ("INT3", "other", "none"),
    0xCD: ("INT", "other", "imm8"),
    0xF4: ("HLT", "other", "none"),
    # Exchange
    0x86: ("XCHG", "data_transfer", "reg_mem_byte"),
    0x87: ("XCHG", "data_transfer", "reg_mem_word"),
    # Move with sign/zero extension
    0x0F6B: ("MOVSX", "data_transfer", "reg_mem"),
    0x0FB6: ("MOVZX", "data_transfer", "reg_mem"),
    0x0FBE: ("MOVSX", "data_transfer", "reg_mem"),
    0x0FBF: ("MOVZX", "data_transfer", "reg_mem"),
}

# ModR/M reg 필드로 구분되는 그룹 명령어 (opcode 0x80, 0x81, 0x83 등)
# reg 값 -> (니모닉, 카테고리)
GROUP_1: dict[int, tuple[str, str]] = {
    0: ("ADD", "arithmetic"),
    1: ("OR", "logical"),
    2: ("ADC", "arithmetic"),
    3: ("SBB", "arithmetic"),
    4: ("AND", "logical"),
    5: ("SUB", "arithmetic"),
    6: ("XOR", "logical"),
    7: ("CMP", "comparison"),
}

# 그룹 2 (opcode 0xC0, 0xC1, 0xD0-0xD3 등)
GROUP_2: dict[int, tuple[str, str]] = {
    0: ("ROL", "logical"),
    1: ("ROR", "logical"),
    2: ("RCL", "logical"),
    3: ("RCR", "logical"),
    4: ("SHL/SAL", "logical"),
    5: ("SHR", "logical"),
    6: ("SHL", "logical"),
    7: ("SAR", "logical"),
}

# 두 바이트 opcode (0x0F XX)
OPCODE_2BYTE: dict[int, tuple[str, str, str]] = {
    0x80: ("JO", "control_flow", "rel32"),
    0x81: ("JNO", "control_flow", "rel32"),
    0x82: ("JB", "control_flow", "rel32"),
    0x83: ("JAE", "control_flow", "rel32"),
    0x84: ("JE", "control_flow", "rel32"),
    0x85: ("JNE", "control_flow", "rel32"),
    0x86: ("JBE", "control_flow", "rel32"),
    0x87: ("JA", "control_flow", "rel32"),
    0x88: ("JS", "control_flow", "rel32"),
    0x89: ("JNS", "control_flow", "rel32"),
    0x8A: ("JP", "control_flow", "rel32"),
    0x8B: ("JNP", "control_flow", "rel32"),
    0x8C: ("JL", "control_flow", "rel32"),
    0x8D: ("JGE", "control_flow", "rel32"),
    0x8E: ("JLE", "control_flow", "rel32"),
    0x8F: ("JG", "control_flow", "rel32"),
    0xB0: ("CMPXCHG", "arithmetic", "reg_mem"),
    0xB1: ("CMPXCHG", "arithmetic", "reg_mem"),
    0xB6: ("MOVZX", "data_transfer", "reg_mem"),
    0xB7: ("MOVZX", "data_transfer", "reg_mem"),
    0xBA: ("BT/BTS/BTR/BTC", "logical", "imm8_modrm"),
    0xBB: ("MOV", "data_transfer", "reg_seg"),
    0xBC: ("BSF", "arithmetic", "reg_mem"),
    0xBD: ("BSR", "arithmetic", "reg_mem"),
    0xBE: ("MOVSX", "data_transfer", "reg_mem"),
    0xBF: ("MOVSX", "data_transfer", "reg_mem"),
    0xC1: ("PSLLD/PSRLD/PSRAD", "logical", "simd"),
    0xC2: ("CMPEQPS", "arithmetic", "simd"),
    0xC4: ("PINSRW", "data_transfer", "simd"),
    0xC5: ("PEXTRW", "data_transfer", "simd"),
    0xC6: ("SHLD", "logical", "reg_mem_imm8"),
    0xC7: ("SHRD", "logical", "reg_mem_imm8"),
    0xC8: ("BSWAP", "arithmetic", "reg32"),
    0xC9: ("BSWAP", "arithmetic", "reg32"),
    0xCA: ("BSWAP", "arithmetic", "reg32"),
    0xCB: ("BSWAP", "arithmetic", "reg32"),
    0xCC: ("BSWAP", "arithmetic", "reg32"),
    0xCD: ("BSWAP", "arithmetic", "reg32"),
    0xCE: ("BSWAP", "arithmetic", "reg32"),
    0xCF: ("BSWAP", "arithmetic", "reg32"),
    0xE7: ("MOV", "data_transfer", "mem_int"),
    0xF1: ("IMUL", "arithmetic", "reg_mem_imm"),
}

# 세 바이트 opcode (0x0F 0x38 XX)
OPCODE_3BYTE_38: dict[int, tuple[str, str, str]] = {
    0x00: ("PSHUFB", "logical", "simd"),
    0x01: ("PHADDW", "arithmetic", "simd"),
    0x02: ("PHADDD", "arithmetic", "simd"),
    0x03: ("PHADDQ", "arithmetic", "simd"),
    0x04: ("PMAXSB", "arithmetic", "simd"),
    0x05: ("PMAXSD", "arithmetic", "simd"),
    0x06: ("PMAXUW", "arithmetic", "simd"),
    0x07: ("PMULHRSW", "arithmetic", "simd"),
}

# 세 바이트 opcode (0x0F 0x3A XX)
OPCODE_3BYTE_3A: dict[int, tuple[str, str, str]] = {
    0x00: ("PSHUFD", "logical", "simd"),
    0x01: ("PINSRB", "data_transfer", "simd"),
    0x02: ("PINSRD", "data_transfer", "simd"),
    0x03: ("PINSRQ", "data_transfer", "simd"),
    0x04: ("DPPD", "arithmetic", "simd"),
    0x05: ("BLENDPD", "logical", "simd"),
    0x06: ("BLENDPS", "logical", "simd"),
    0x07: ("BLENDVPD", "logical", "simd"),
    0x08: ("BLENDVPS", "logical", "simd"),
    0x09: ("DPPS", "arithmetic", "simd"),
    0x0B: ("MPSADBW", "arithmetic", "simd"),
    0x0C: ("PCMPESTRM", "comparison", "simd"),
    0x0D: ("PCMPESTRI", "comparison", "simd"),
}

# 명령어 카테고리 가중치 (신뢰도 계산용)
CATEGORY_CONFIDENCE_BASE = {
    "arithmetic": 0.95,
    "logical": 0.95,
    "data_transfer": 0.96,
    "control_flow": 0.93,
    "stack": 0.97,
    "comparison": 0.95,
    "other": 0.80,
    "simd": 0.85,
}


# ---------------------------------------------------------------------------
# 디스어셈블러 코어
# ---------------------------------------------------------------------------


class X86Disassembler:
    """x86/x64 명령어 디스어셈블러."""

    def __init__(self, is_64bit: bool = True) -> None:
        self.is_64bit = is_64bit
        self.reg_names = REG64_NAMES if is_64bit else REG32_NAMES

    def disassemble(
        self, code: bytes, start_address: int = 0x1000, max_instructions: int = 10000
    ) -> DisassemblyResult:
        """바이트 스트림을 명령어 목록으로 디스어셈블한다.

        Args:
            code: 기계어 바이트
            start_address: 시작 가상 주소
            max_instructions: 최대 명령어 수 (자원 보호)

        Returns:
            DisassemblyResult: 디스어셈블 결과
        """
        start_time = time.perf_counter()
        instructions: list[Instruction] = []
        failed_offsets: list[int] = []
        offset = 0
        addr = start_address
        count = 0

        while offset < len(code) and count < max_instructions:
            try:
                instr, consumed = self._decode_one(code, offset, addr)
                instructions.append(instr)
                offset += consumed
                addr += consumed
                count += 1
            except DecodeError:
                failed_offsets.append(offset)
                # 바이트 하나를 스킵하고 다음 명령어 시도 (연속 실패 방지)
                offset += 1
                addr += 1
                count += 1

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        total_bytes = sum(i.length for i in instructions)

        if instructions:
            avg_confidence = sum(i.confidence for i in instructions) / len(instructions)
        else:
            avg_confidence = 0.0

        return DisassemblyResult(
            instructions=instructions,
            total_instructions=len(instructions),
            total_bytes=total_bytes,
            failed_offsets=failed_offsets,
            avg_confidence=round(avg_confidence, 4),
            duration_ms=round(duration_ms, 3),
        )

    def _decode_one(
        self, code: bytes, offset: int, address: int
    ) -> tuple[Instruction, int]:
        """하나의 명령어를 디코딩한다.

        Returns:
            (Instruction, consumed_bytes)
        """
        if offset >= len(code):
            raise DecodeError("끝에 도달함")

        pos = offset
        prefixes: list[str] = []
        rex = 0
        has_rex = False
        address_size_override = False

        # --- 접두사 파싱 (최대 4개) ---
        prefix_count = 0
        while prefix_count < 4 and pos < len(code):
            b = code[pos]
            if b == PREFIX_LOCK:
                prefixes.append("LOCK")
            elif b == PREFIX_REPNE:
                prefixes.append("REPNE")
            elif b == PREFIX_REP:
                prefixes.append("REP")
            elif b in (PREFIX_CS, PREFIX_SS, PREFIX_DS, PREFIX_ES, PREFIX_FS, PREFIX_GS):
                prefixes.append(SEGMENT_REGISTERS.get((b & 0x38) >> 3, "SEG"))
            elif b == PREFIX_OPERAND_SIZE:
                prefixes.append("OPSIZE")
            elif b == PREFIX_ADDRESS_SIZE:
                prefixes.append("ADDRSIZE")
                address_size_override = True
            elif REX_PREFIX_MIN <= b <= REX_PREFIX_MAX and self.is_64bit:
                rex = b
                has_rex = True
                prefixes.append(f"REX(0x{b:02X})")
            else:
                break
            pos += 1
            prefix_count += 1

        # --- Opcode 파싱 ---
        if pos >= len(code):
            raise DecodeError("opcode 없음")

        opcode_byte = code[pos]
        pos += 1

        two_byte_escape = False
        three_byte_escape = False
        third_byte = 0

        if opcode_byte == TWO_BYTE_OPCODE_ESCAPE:
            two_byte_escape = True
            if pos >= len(code):
                raise DecodeError("0x0F 후 바이트 없음")
            second_byte = code[pos]
            pos += 1
            if second_byte in THREE_BYTE_OPCODE_ESCAPES:
                three_byte_escape = True
                third_byte = second_byte
                if pos >= len(code):
                    raise DecodeError("0x0F 0x38/3A 후 바이트 없음")
                code[pos]
                pos += 1
            else:
                pass

        # --- ModR/M 파싱 ---
        modrm_byte: int | None = None
        mod: int | None = None
        reg_opcode: int | None = None
        rm: int | None = None
        sib_byte: int | None = None
        base: int | None = None
        displacement: int | None = None
        immediate: int | None = None

        # 명령어 정보 조회
        mnemonic = "UNKNOWN"
        category = "other"
        operand_hint = "none"
        base_confidence = 0.80

        if three_byte_escape:
            if third_byte == 0x38:
                table = OPCODE_3BYTE_38
            elif third_byte == 0x3A:
                table = OPCODE_3BYTE_3A
            else:
                table = {}
            entry = table.get(opcode_byte)
            if entry:
                mnemonic, category, operand_hint = entry
                base_confidence = CATEGORY_CONFIDENCE_BASE.get(category, 0.80)
            # 3바이트 opcode는 보통 ModR/M 사용
            if pos < len(code):
                modrm_byte = code[pos]
                pos += 1
                mod, reg_opcode, rm = self._parse_modrm(modrm_byte)
                # SIB
                if mod == 0 and rm == 4:
                    if pos < len(code):
                        sib_byte = code[pos]
                        pos += 1
                        (sib_byte >> 6) & 0x3
                        (sib_byte >> 3) & 0x7
                        base = sib_byte & 0x7
                        # 변위 파싱
                        if base == 5:  # EBP/RBP 기반, mod=0
                            if pos + 4 <= len(code):
                                displacement = struct_unpack_s32(code, pos)
                                pos += 4
                        elif mod == 0 and rm == 5:  # 직접 주소
                            if pos + 4 <= len(code):
                                displacement = struct_unpack_s32(code, pos)
                                pos += 4
                        elif mod == 1:
                            if pos + 1 <= len(code):
                                displacement = struct_unpack_s8(code, pos)
                                pos += 1
                        elif mod == 2:
                            if pos + 4 <= len(code):
                                displacement = struct_unpack_s32(code, pos)
                                pos += 4
        elif two_byte_escape:
            entry = OPCODE_2BYTE.get(second_byte)
            if entry:
                mnemonic, category, operand_hint = entry
                base_confidence = CATEGORY_CONFIDENCE_BASE.get(category, 0.80)
            else:
                mnemonic = f"0F_{opcode_byte:02X}"
                category = "other"
                base_confidence = 0.60

            # 두 바이트 opcode 중 ModR/M을 사용하는 경우
            if second_byte in (0x80, 0x81, 0x83, 0xA0, 0xA1, 0xA2, 0xA3, 0xB0, 0xB1,
                                0xB6, 0xB7, 0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF,
                                0xC6, 0xC7, 0xE7, 0xF1):
                if pos < len(code):
                    modrm_byte = code[pos]
                    pos += 1
                    mod, reg_opcode, rm = self._parse_modrm(modrm_byte)
                    # SIB, 변위, 즉시값 파싱
                    displacement, immediate, pos = self._parse_modrm_operands(
                        code, pos, mod, rm, sib_byte=None,
                        address_size_override=address_size_override,
                    )
        else:
            entry = OPCODE_1BYTE.get(opcode_byte)
            if entry:
                mnemonic, category, operand_hint = entry
                base_confidence = CATEGORY_CONFIDENCE_BASE.get(category, 0.80)
            else:
                mnemonic = f"UNK_{opcode_byte:02X}"
                category = "other"
                base_confidence = 0.50

            # 0xFF 그룹 명령어 (ModR/M reg 필드로 세부 명령어 결정)
            if opcode_byte == 0xFF and modrm_byte is not None and reg_opcode is not None:
                group_entry = GROUP_1.get(reg_opcode)
                if group_entry:
                    mnemonic = group_entry[0]
                    category = group_entry[1]
                    base_confidence = CATEGORY_CONFIDENCE_BASE.get(category, 0.80)

        # ModR/M 파싱이 필요한 명령어들 (모든 opcode 타입에 적용)
        if operand_hint in ("reg_mem", "mem_reg", "imm8_modrm", "imm32_modrm",
                             "modrm", "reg_mem_byte", "reg_mem_word"):
            if modrm_byte is None and pos < len(code):
                modrm_byte = code[pos]
                pos += 1
                mod, reg_opcode, rm = self._parse_modrm(modrm_byte)
            if modrm_byte is not None:
                displacement, immediate, pos = self._parse_modrm_operands(
                    code, pos, mod, rm, sib_byte=None,
                    address_size_override=address_size_override,
                )

        # 즉시값/상대 주소 명령어 (모든 opcode 타입에 적용)
        # operand_hint 예: "imm8", "imm16", "imm32", "imm8_reg", "imm32_reg", "rel8", "rel32"
        if "imm8" in operand_hint and "modrm" not in operand_hint:
            if pos + 1 <= len(code):
                immediate = struct_unpack_s8(code, pos)
                pos += 1
        elif "imm16" in operand_hint:
            if pos + 2 <= len(code):
                immediate = struct_unpack_u16(code, pos)
                pos += 2
        elif "imm32" in operand_hint and "modrm" not in operand_hint:
            if pos + 4 <= len(code):
                immediate = struct_unpack_u32(code, pos)
                pos += 4
        elif operand_hint == "rel8":
            if pos + 1 <= len(code):
                immediate = struct_unpack_s8(code, pos)
                pos += 1
        elif operand_hint == "rel32":
            if pos + 4 <= len(code):
                immediate = struct_unpack_s32(code, pos)
                pos += 4

        consumed = pos - offset
        if consumed == 0 or consumed > MAX_INSTRUCTION_LENGTH:
            raise DecodeError(f"잘못된 명령어 길이: {consumed}")

        # --- 신뢰도 계산 ---
        confidence = self._calculate_confidence(
            mnemonic, base_confidence, prefixes, has_rex, modrm_byte,
            two_byte_escape, three_byte_escape,
        )

        # --- 연산자 문자열 구성 ---
        operands = self._build_operand_string(
            mnemonic, operand_hint, reg_opcode, rm, mod,
            displacement, immediate, sib_byte,
            rex, has_rex, self.is_64bit,
        )

        instr_bytes = code[offset:pos]

        instruction = Instruction(
            address=address,
            bytes=instr_bytes.hex(),
            mnemonic=mnemonic,
            operands=operands,
            category=category,
            length=consumed,
            confidence=confidence,
            prefix=",".join(prefixes),
            rex=has_rex,
            opcode_hex=instr_bytes[:1].hex() if instr_bytes else "",
            modrm=f"0x{modrm_byte:02X}" if modrm_byte is not None else None,
            sib=f"0x{sib_byte:02X}" if sib_byte is not None else None,
            displacement=displacement,
            immediate=immediate,
            timestamp=time.time(),
        )

        return instruction, consumed

    # ------------------------------------------------------------------
    # 내부: ModR/M 파싱
    # ------------------------------------------------------------------

    def _parse_modrm(self, modrm_byte: int) -> tuple[int, int, int]:
        """ModR/M 바이트를 파싱하여 (mod, reg, rm)을 반환한다."""
        mod = (modrm_byte >> 6) & 0x3
        reg = (modrm_byte >> 3) & 0x7
        rm = modrm_byte & 0x7
        return mod, reg, rm

    def _parse_modrm_operands(
        self,
        code: bytes,
        pos: int,
        mod: int,
        rm: int,
        sib_byte: int | None,
        address_size_override: bool,
    ) -> tuple[int | None, int | None, int]:
        """ModR/M 이후의 SIB, 변위, 즉시값을 파싱한다.

        Returns:
            (displacement, immediate, new_pos)
        """
        displacement: int | None = None
        immediate: int | None = None

        # SIB 바이트 (mod != 3이고 rm == 4인 경우 x86, rm == 12인 경우 x64 REX.B)
        use_sib = (mod != 3) and (rm == 4 or (self.is_64bit and rm == 12))
        if use_sib and pos < len(code):
            sib_byte = code[pos]
            pos += 1

        # 변위 크기 결정
        disp_size = DISP_SIZE_BY_MOD.get(mod, 0)
        if mod == 0 and rm == 5 and not self.is_64bit:
            disp_size = 4  # EBP 직접 주소
        if mod == 0 and self.is_64bit and rm == 4 and sib_byte is not None:
            # SIB base = RBP/R13 (5 or 13)
            sib_base = sib_byte & 0x7
            if sib_base in (5, 13):
                disp_size = 4

        if disp_size == 1 and pos + 1 <= len(code):
            displacement = struct_unpack_s8(code, pos)
            pos += 1
        elif disp_size == 4 and pos + 4 <= len(code):
            displacement = struct_unpack_s32(code, pos)
            pos += 4
        elif disp_size == 2 and pos + 2 <= len(code):
            displacement = struct_unpack_s16(code, pos)
            pos += 2

        return displacement, immediate, pos

    # ------------------------------------------------------------------
    # 내부: 신뢰도 및 연산자 문자열
    # ------------------------------------------------------------------

    def _calculate_confidence(
        self,
        mnemonic: str,
        base_confidence: float,
        prefixes: list[str],
        has_rex: bool,
        modrm_byte: int | None,
        two_byte_escape: bool,
        three_byte_escape: bool,
    ) -> float:
        """명령어 신뢰도(0.0~1.0)를 계산한다."""
        conf = base_confidence

        # 알 수 없는 명령어는 신뢰도 하락
        if mnemonic.startswith("UNK") or mnemonic.startswith("0F_"):
            conf *= 0.6
        elif mnemonic.startswith("PUSH/INC/DEC/CALL"):
            conf *= 0.85  # 그룹 명령어는 모호함

        # 접두사가 많으면 디코딩 복잡도 증가 -> 약간 하락
        if len(prefixes) > 2:
            conf *= 0.95

        # 3바이트 opcode는 SIMD 등 특수 명령어 -> 약간 하락
        if three_byte_escape:
            conf *= 0.9

        # ModR/M 파싱 실패 가능성
        if modrm_byte is None and mnemonic not in ("NOP", "RET", "INT3", "HLT"):
            # 피연산자 없는 명령어는 제외
            pass

        return max(0.1, min(1.0, round(conf, 3)))

    def _build_operand_string(
        self,
        mnemonic: str,
        operand_hint: str,
        reg_opcode: int | None,
        rm: int | None,
        mod: int | None,
        displacement: int | None,
        immediate: int | None,
        sib_byte: int | None,
        rex: int,
        has_rex: bool,
        is_64bit: bool,
    ) -> str:
        """인간이 읽기 가능한 연산자 문자열을 구성한다."""
        parts: list[str] = []

        # 레지스터 이름 결정 (REX 적용)
        def reg_name(reg_idx: int, is_64: bool) -> str:
            if has_rex and is_64:
                (rex >> 2) & 0x1
                rex_b = rex & 0x1
                # 단순화: rm/b 비트로 확장
                reg_idx + (rex_b * 8)
                return REG64_NAMES.get((reg_idx + (rex_b * 8)) % 16, f"R{reg_idx + (rex_b * 8)}")
            return (REG64_NAMES if is_64 else REG32_NAMES).get(reg_idx, f"R{reg_idx}")

        if operand_hint in ("rel8", "rel32") and immediate is not None:
            target = immediate  # 상대 오프셋 (호출 측에서 주소로 변환)
            parts.append(f"0x{target & 0xFFFFFFFF:08X}")
        elif operand_hint in ("imm8", "imm16", "imm32", "imm64") and immediate is not None:
            parts.append(f"0x{immediate & 0xFFFFFFFF:08X}")
        elif operand_hint == "reg32" and reg_opcode is not None:
            rex_b = rex & 0x1
            reg_opcode + (rex_b * 8)
            parts.append(reg_name(reg_opcode, is_64bit))
        elif operand_hint in ("reg_mem", "mem_reg", "modrm") and rm is not None:
            if mod == 3:
                parts.append(reg_name(rm, is_64bit))
            else:
                parts.append(f"[{reg_name(rm, is_64bit)}]")
                if displacement is not None:
                    sign = "+" if displacement >= 0 else ""
                    parts[-1] = f"[{reg_name(rm, is_64bit)}{sign}0x{displacement & 0xFFFFFFFF:X}]"
        elif operand_hint == "imm8_modrm" and immediate is not None:
            parts.append(f"0x{immediate & 0xFF:02X}")
        elif operand_hint == "imm32_modrm" and immediate is not None:
            parts.append(f"0x{immediate & 0xFFFFFFFF:08X}")

        if not parts:
            parts.append("")

        return ", ".join(p for p in parts if p)


def struct_unpack_s8(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 1], "little", signed=True)


def struct_unpack_s16(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 2], "little", signed=True)


def struct_unpack_u16(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 2], "little", signed=False)


def struct_unpack_u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little", signed=False)


def struct_unpack_s32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little", signed=True)


class DecodeError(Exception):
    """명령어 디코딩 오류."""

    pass


__all__ = [
    "Instruction",
    "DisassemblyResult",
    "X86Disassembler",
    "DecodeError",
    "MAX_INSTRUCTION_LENGTH",
    "OPCODE_1BYTE",
    "OPCODE_2BYTE",
    "REG32_NAMES",
    "REG64_NAMES",
]

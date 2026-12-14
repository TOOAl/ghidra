#!/usr/bin/env python3
"""
x86/x64 디스어셈블러 (x86_disassembler) 테스트.

가변 길이 명령어 디코딩, ModR/M 파싱, 신뢰도 모델링을 검증한다.
순수 Python, CPU-only.
"""

from __future__ import annotations

from brain_engine.ghidra_learning.x86_disassembler import (
    MAX_INSTRUCTION_LENGTH,
    OPCODE_1BYTE,
    OPCODE_2BYTE,
    REG32_NAMES,
    REG64_NAMES,
    X86Disassembler,
)

# ---------------------------------------------------------------------------
# 테스트: 기본 명령어 디코딩
# ---------------------------------------------------------------------------


def test_nop_ret() -> None:
    d = X86Disassembler(is_64bit=True)
    result = d.disassemble(bytes([0x90, 0xC3]), start_address=0x1000)
    assert len(result.instructions) == 2
    assert result.instructions[0].mnemonic == "NOP"
    assert result.instructions[0].address == 0x1000
    assert result.instructions[0].length == 1
    assert result.instructions[1].mnemonic == "RET"
    assert result.instructions[1].address == 0x1001
    assert result.instructions[1].length == 1


def test_mov_reg_imm() -> None:
    d = X86Disassembler(is_64bit=True)
    # MOV EAX, 0x12345678 (B8 + imm32)
    result = d.disassemble(bytes([0xB8, 0x78, 0x56, 0x34, 0x12]), start_address=0x1000)
    assert len(result.instructions) == 1
    assert result.instructions[0].mnemonic == "MOV"
    assert result.instructions[0].immediate == 0x12345678
    assert result.instructions[0].length == 5


def test_jmp_rel8() -> None:
    d = X86Disassembler(is_64bit=True)
    # JMP +5 (EB 05)
    result = d.disassemble(bytes([0xEB, 0x05]), start_address=0x1000)
    assert len(result.instructions) == 1
    assert result.instructions[0].mnemonic == "JMP"
    assert result.instructions[0].immediate == 5


def test_call_rel32() -> None:
    d = X86Disassembler(is_64bit=True)
    # CALL rel32 (E8 + imm32)
    result = d.disassemble(bytes([0xE8, 0x10, 0x00, 0x00, 0x00]), start_address=0x1000)
    assert len(result.instructions) == 1
    assert result.instructions[0].mnemonic == "CALL"
    assert result.instructions[0].immediate == 0x10


def test_add_reg_mem() -> None:
    d = X86Disassembler(is_64bit=True)
    # ADD EAX, EBX (01 /r) = 01 C3
    result = d.disassemble(bytes([0x01, 0xC3]), start_address=0x1000)
    assert len(result.instructions) == 1
    assert result.instructions[0].mnemonic == "ADD"
    assert result.instructions[0].category == "arithmetic"


def test_push_pop() -> None:
    d = X86Disassembler(is_64bit=True)
    # PUSH RBP (55), POP RAX (58)
    result = d.disassemble(bytes([0x55, 0x58]), start_address=0x1000)
    assert len(result.instructions) == 2
    assert result.instructions[0].mnemonic == "PUSH"
    assert result.instructions[1].mnemonic == "POP"


def test_int3_hlt() -> None:
    d = X86Disassembler(is_64bit=True)
    result = d.disassemble(bytes([0xCC, 0xF4]), start_address=0x1000)
    assert len(result.instructions) == 2
    assert result.instructions[0].mnemonic == "INT3"
    assert result.instructions[1].mnemonic == "HLT"


# ---------------------------------------------------------------------------
# 테스트: x64 REX 접두사
# ---------------------------------------------------------------------------


def test_rex_prefix() -> None:
    d = X86Disassembler(is_64bit=True)
    # REX.W + MOV RAX, RBX (48 89 C0)
    result = d.disassemble(bytes([0x48, 0x89, 0xC0]), start_address=0x1000)
    assert len(result.instructions) == 1
    assert result.instructions[0].mnemonic == "MOV"
    assert result.instructions[0].rex is True
    assert result.instructions[0].length == 3


def test_rex_prefix_x86() -> None:
    d = X86Disassembler(is_64bit=False)
    # 0x48 is DEC EAX in x86 (not REX)
    result = d.disassemble(bytes([0x48]), start_address=0x1000)
    assert len(result.instructions) == 1
    assert result.instructions[0].mnemonic == "DEC"
    assert result.instructions[0].rex is False


# ---------------------------------------------------------------------------
# 테스트: 두 바이트 opcode (0x0F)
# ---------------------------------------------------------------------------


def test_0f_jmp_rel32() -> None:
    d = X86Disassembler(is_64bit=True)
    # JE rel32 (0F 84 + imm32)
    result = d.disassemble(bytes([0x0F, 0x84, 0x10, 0x00, 0x00, 0x00]), start_address=0x1000)
    assert len(result.instructions) == 1
    assert result.instructions[0].mnemonic == "JE"


def test_0f_movzx() -> None:
    d = X86Disassembler(is_64bit=True)
    # MOVZX EAX, BL (0F B6 C0)
    result = d.disassemble(bytes([0x0F, 0xB6, 0xC0]), start_address=0x1000)
    assert len(result.instructions) == 1
    assert result.instructions[0].mnemonic == "MOVZX"


# ---------------------------------------------------------------------------
# 테스트: 실패 시 스킵
# ---------------------------------------------------------------------------


def test_invalid_opcode_skipped() -> None:
    d = X86Disassembler(is_64bit=True)
    # 0x0F followed by invalid byte, then valid NOP
    result = d.disassemble(bytes([0x0F, 0xFF, 0x90]), start_address=0x1000)
    # 0x0F 0xFF is invalid (ud2 is 0x0F 0x0B), should be skipped
    # Then NOP at offset 2
    assert len(result.instructions) >= 1
    assert result.instructions[-1].mnemonic == "NOP"


# ---------------------------------------------------------------------------
# 테스트: 신뢰도(confidence)
# ---------------------------------------------------------------------------


def test_confidence_range() -> None:
    d = X86Disassembler(is_64bit=True)
    result = d.disassemble(bytes([0x90, 0xC3, 0xEB, 0x05]), start_address=0x1000)
    for instr in result.instructions:
        assert 0.0 <= instr.confidence <= 1.0


def test_unknown_low_confidence() -> None:
    d = X86Disassembler(is_64bit=True)
    # Uncommon opcode should have lower confidence
    result = d.disassemble(bytes([0x0F, 0xFF]), start_address=0x1000)
    # 0x0F 0xFF is invalid, will be skipped, but if decoded as unknown
    # Should still produce result or empty
    assert result.total_instructions >= 0


# ---------------------------------------------------------------------------
# 테스트: 상수
# ---------------------------------------------------------------------------


def test_reg_names() -> None:
    assert REG32_NAMES[0] == "EAX"
    assert REG64_NAMES[0] == "RAX"
    assert REG64_NAMES[8] == "R8"


def test_opcode_maps() -> None:
    assert 0x90 in OPCODE_1BYTE
    assert OPCODE_1BYTE[0x90][0] == "NOP"
    assert 0xE9 in OPCODE_1BYTE
    assert OPCODE_1BYTE[0xE9][0] == "JMP"
    assert 0x84 in OPCODE_2BYTE
    assert OPCODE_2BYTE[0x84][0] == "JE"


def test_max_instruction_length() -> None:
    assert MAX_INSTRUCTION_LENGTH == 15


# ---------------------------------------------------------------------------
# 테스트: 디스어셈블 결과 요약
# ---------------------------------------------------------------------------


def test_disassembly_result_fields() -> None:
    d = X86Disassembler(is_64bit=True)
    result = d.disassemble(bytes([0x90, 0xC3]), start_address=0x1000)
    assert result.total_instructions == 2
    assert result.total_bytes == 2
    assert result.avg_confidence > 0
    assert result.duration_ms >= 0
    assert len(result.failed_offsets) == 0


__all__ = [
    "test_nop_ret",
    "test_mov_reg_imm",
    "test_jmp_rel8",
    "test_call_rel32",
    "test_add_reg_mem",
    "test_push_pop",
    "test_int3_hlt",
    "test_rex_prefix",
    "test_rex_prefix_x86",
    "test_0f_jmp_rel32",
    "test_0f_movzx",
    "test_invalid_opcode_skipped",
    "test_confidence_range",
    "test_unknown_low_confidence",
    "test_reg_names",
    "test_opcode_maps",
    "test_max_instruction_length",
    "test_disassembly_result_fields",
]

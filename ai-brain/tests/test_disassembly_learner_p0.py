#!/usr/bin/env python3
"""
디스어셈블리 학습기 P0 강화 기능 테스트.

이진 파일 기반 디스어셈블, 함수 경계 탐지, 배치 쓰기, 신뢰도 모델링을 검증한다.
순수 Python, CPU-only.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from brain_engine.ghidra_learning.disassembly_learner import (
    create_disassembly_learner,
)

# ---------------------------------------------------------------------------
# 픽스처: 최소 ELF 파일 생성
# ---------------------------------------------------------------------------


def _make_minimal_elf64(tmp_path: Path) -> Path:
    """최소한의 유효한 ELF64 (x86-64) 파일을 생성한다."""
    import struct

    elf_path = tmp_path / "test_minimal.elf"
    header = bytearray(128)
    header[0:4] = b"\x7fELF"
    header[4] = 2  # ELFCLASS64
    header[5] = 1  # LSB
    header[6] = 1  # EV_CURRENT
    struct.pack_into("<H", header, 16, 2)  # ET_EXEC
    struct.pack_into("<H", header, 18, 62)  # EM_X86_64
    struct.pack_into("<I", header, 20, 1)  # EV_CURRENT
    struct.pack_into("<Q", header, 24, 0x400000)  # e_entry
    struct.pack_into("<Q", header, 32, 64)  # e_phoff
    struct.pack_into("<Q", header, 40, 0)  # e_shoff
    struct.pack_into("<I", header, 48, 0)  # e_flags
    struct.pack_into("<H", header, 52, 64)  # e_ehsize
    struct.pack_into("<H", header, 54, 56)  # e_phentsize
    struct.pack_into("<H", header, 56, 1)  # e_phnum
    struct.pack_into("<H", header, 58, 0)
    struct.pack_into("<H", header, 60, 0)
    struct.pack_into("<H", header, 62, 0)

    # Program Header at offset 64
    struct.pack_into("<I", header, 64, 1)  # PT_LOAD
    struct.pack_into("<I", header, 68, 5)  # PF_R | PF_X
    struct.pack_into("<Q", header, 72, 0)  # p_offset
    struct.pack_into("<Q", header, 80, 0x400000)  # p_vaddr
    struct.pack_into("<Q", header, 88, 0x400000)  # p_paddr
    struct.pack_into("<Q", header, 96, 0x1000)  # p_filesz
    struct.pack_into("<Q", header, 104, 0x1000)  # p_memsz
    struct.pack_into("<Q", header, 112, 0x1000)  # p_align

    code = bytes([0x90, 0x90, 0x48, 0x89, 0xE5, 0xC3])  # NOP NOP MOV RBP,RSP RET
    padded = bytearray(0x1000 + len(code))
    padded[0:64] = header
    padded[0x1000:0x1000 + len(code)] = code

    elf_path.write_bytes(bytes(padded))
    return elf_path


# ---------------------------------------------------------------------------
# 테스트: 기본 디스어셈블 (기존 API 하위 호환)
# ---------------------------------------------------------------------------


def test_disassemble_basic() -> None:
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        patterns = learner.disassemble(bytes([0x90, 0x55, 0x48, 0x89, 0xE5, 0xC3]), start_address=0x1000)
        assert len(patterns) == 4  # NOP, PUSH, MOV, RET
        mnemonics = [p.mnemonic for p in patterns]
        assert "NOP" in mnemonics
        assert "RET" in mnemonics
        for p in patterns:
            assert 0.0 <= p.confidence <= 1.0
            assert p.length > 0


def test_disassemble_confidence() -> None:
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        patterns = learner.disassemble(bytes([0x90]), start_address=0x1000)
        assert len(patterns) == 1
        assert patterns[0].confidence > 0.5


# ---------------------------------------------------------------------------
# 테스트: 이진 파일 디스어셈블 (P0 신규)
# ---------------------------------------------------------------------------


def test_disassemble_file_elf(tmp_path: Path) -> None:
    elf_path = _make_minimal_elf64(tmp_path)
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        session = learner.disassemble_file(elf_path, max_instructions=50)
        assert session.file_format == "ELF"
        assert session.architecture == "x64"
        assert session.entry_point == 0x400000
        assert session.total_instructions > 0
        assert session.avg_confidence > 0
        assert session.duration_ms > 0


def test_disassemble_file_unknown_format(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.bin"
    bad_path.write_bytes(b"\x00\x01\x02")
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        with pytest.raises(ValueError, match="지원하지 않는"):
            learner.disassemble_file(bad_path)


# ---------------------------------------------------------------------------
# 테스트: 함수 경계 탐지
# ---------------------------------------------------------------------------


def test_function_boundary_detection(tmp_path: Path) -> None:
    elf_path = _make_minimal_elf64(tmp_path)
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        session = learner.disassemble_file(elf_path, max_instructions=50)
        # 진입점이 함수 경계로 탐지되어야 함
        assert session.total_functions >= 1
        entry_found = any(f.address == session.entry_point for f in session.functions)
        assert entry_found, f"진입점 {session.entry_point:#x}가 함수 경계에 없음"


def test_detect_functions_api(tmp_path: Path) -> None:
    elf_path = _make_minimal_elf64(tmp_path)
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        learner.disassemble_file(elf_path, max_instructions=50)
        boundaries = learner.detect_functions()
        assert len(boundaries) >= 1
        for b in boundaries:
            d = b.to_dict()
            assert "address" in d
            assert "confidence" in d
            assert "evidence" in d
            assert 0.0 <= d["confidence"] <= 1.0


# ---------------------------------------------------------------------------
# 테스트: 배치 쓰기 (Batched Write)
# ---------------------------------------------------------------------------


def test_batch_write_flush(tmp_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        # 여러 번 디스어셈블하여 더티 플래그 설정
        learner.disassemble(bytes([0x90, 0xC3]), start_address=0x1000)
        learner.disassemble(bytes([0xEB, 0x05]), start_address=0x2000)
        # flush 호출
        learner.flush()
        # 디스크 파일이 생성되어야 함
        assert learner.disasm_path.exists()
        assert learner.session_path.exists()


def test_dirty_flag(tmp_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        assert learner._dirty is False
        # _mark_dirty 직접 호출로 더티 플래그 설정 확인
        learner._mark_dirty()
        assert learner._dirty is True
        learner.flush()
        assert learner._dirty is False
        # disassemble 후에도 flush로 인해 _dirty는 False가 됨 (정상 동작)
        learner.disassemble(bytes([0x90]), start_address=0x1000)
        assert learner._dirty is False  # disassemble 내부에서 flush 호출


# ---------------------------------------------------------------------------
# 테스트: 통계 및 세션
# ---------------------------------------------------------------------------


def test_get_stats(tmp_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        learner.disassemble(bytes([0x90, 0xC3, 0xEB, 0x05]), start_address=0x1000)
        stats = learner.get_stats()
        assert stats["total_disassembled"] == 3  # NOP, RET, JMP rel8 = 3 commands
        assert stats["stored_count"] == 3
        assert "avg_confidence" in stats
        assert "category_distribution" in stats
        assert "top_mnemonics" in stats
        assert stats["is_64bit"] is True


def test_get_sessions(tmp_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        learner.disassemble(bytes([0x90]), start_address=0x1000)
        sessions = learner.get_sessions()
        assert len(sessions) >= 1
        assert sessions[-1]["total_instructions"] == 1


def test_recall_by_category(tmp_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        learner.disassemble(bytes([0x90, 0xC3]), start_address=0x1000)
        results = learner.recall_by_category("other", top_k=5)
        assert len(results) >= 1
        assert results[0]["category"] == "other"


def test_recall_by_confidence(tmp_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        learner.disassemble(bytes([0x90, 0xC3]), start_address=0x1000)
        results = learner.recall_by_confidence(min_confidence=0.5, top_k=5)
        assert len(results) >= 1
        for r in results:
            assert r["confidence"] >= 0.5


# ---------------------------------------------------------------------------
# 테스트: clear
# ---------------------------------------------------------------------------


def test_clear(tmp_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        learner = create_disassembly_learner(td)
        learner.disassemble(bytes([0x90, 0xC3]), start_address=0x1000)
        assert learner.get_stats()["total_disassembled"] == 2
        learner.clear()
        assert learner.get_stats()["total_disassembled"] == 0
        assert learner._dirty is False


__all__ = [
    "test_disassemble_basic",
    "test_disassemble_confidence",
    "test_disassemble_file_elf",
    "test_disassemble_file_unknown_format",
    "test_function_boundary_detection",
    "test_detect_functions_api",
    "test_batch_write_flush",
    "test_dirty_flag",
    "test_get_stats",
    "test_get_sessions",
    "test_recall_by_category",
    "test_recall_by_confidence",
    "test_clear",
]

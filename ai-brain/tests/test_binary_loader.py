#!/usr/bin/env python3
"""
이진 파일 로더 (binary_loader) 테스트.

PE 및 ELF 포맷 파싱 기능을 검증한다.
순수 Python, CPU-only, 서버/외부 API 불필요.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from brain_engine.ghidra_learning.binary_loader import (
    BinaryInfo,
    ElfParser,
    ExportInfo,
    ImportInfo,
    PeParser,
    SectionInfo,
    SymbolInfo,
    load_binary,
)

# ---------------------------------------------------------------------------
# 픽스처: 최소 PE 파일 생성
# ---------------------------------------------------------------------------


def _make_minimal_pe(tmp_path: Path) -> Path:
    """최소한의 유효한 PE32+ (x64) 파일을 생성한다."""
    pe_path = tmp_path / "test_minimal.exe"

    # DOS Header (64 bytes)
    dos_header = bytearray(64)
    dos_header[0:2] = b"MZ"
    # e_lfanew at offset 0x3C
    dos_header[0x3C:0x40] = struct.pack("<I", 0x80)  # PE header at offset 0x80

    # PE header at offset 0x80
    # Need space for: DOS(0x80) + PE sig(4) + COFF(20) + Optional(0xF0) + Section(40) + code
    pe_header = bytearray(0x300)
    # DOS Header: MZ at offset 0
    pe_header[0:2] = b"MZ"
    # e_lfanew at offset 0x3C: PE header offset
    struct.pack_into("<I", pe_header, 0x3C, 0x80)

    # PE Signature at offset 0x80
    pe_header[0x80:0x84] = b"PE\x00\x00"

    # COFF File Header at offset 0x84
    coff_offset = 0x84
    # Machine = 0x8664 (x64), NumberOfSections = 1, SizeOfOptionalHeader = 0xF0 (PE32+)
    struct.pack_into("<HHIIIHH", pe_header, coff_offset,
                      0x8664, 1, 0, 0, 0, 0xF0, 0x0002)

    # Optional Header (PE32+) at offset 0x94 (coff_offset + 20)
    opt_offset = coff_offset + 20
    # Magic = 0x20B (PE32+)
    struct.pack_into("<H", pe_header, opt_offset, 0x20B)
    # AddressOfEntryPoint at opt_offset + 16
    struct.pack_into("<I", pe_header, opt_offset + 16, 0x1000)
    # ImageBase at opt_offset + 24 (PE32+)
    struct.pack_into("<Q", pe_header, opt_offset + 24, 0x140000000)

    # Section Table at opt_offset + SizeOfOptionalHeader = 0x94 + 0xF0 = 0x184
    sec_offset = opt_offset + 0xF0
    # Section name ".text"
    pe_header[sec_offset:sec_offset + 8] = b".text\x00\x00\x00"
    # VirtualSize at +8
    struct.pack_into("<I", pe_header, sec_offset + 8, 0x1000)
    # VirtualAddress at +12
    struct.pack_into("<I", pe_header, sec_offset + 12, 0x1000)
    # SizeOfRawData at +16
    struct.pack_into("<I", pe_header, sec_offset + 16, 0x200)
    # PointerToRawData at +20
    struct.pack_into("<I", pe_header, sec_offset + 20, 0x200)
    # Characteristics at +36 (MEM_EXECUTE | MEM_READ | CNT_CODE)
    struct.pack_into("<I", pe_header, sec_offset + 36,
                      0x60000020 | 0x20000000 | 0x40000000)

    # Add some code bytes at raw offset 0x200
    code = bytes([0x90, 0x90, 0x48, 0x89, 0xE5, 0xC3])  # NOP NOP MOV RBP,RSP RET
    pe_header[0x200:0x200 + len(code)] = code

    pe_path.write_bytes(bytes(pe_header))
    return pe_path


def _make_minimal_elf64(tmp_path: Path) -> Path:
    """최소한의 유효한 ELF64 (x86-64) 파일을 생성한다."""
    elf_path = tmp_path / "test_minimal.elf"

    # ELF Header + Program Header (최소 64 + 56 = 120 bytes)
    header = bytearray(128)
    header[0:4] = b"\x7fELF"
    header[4] = 2  # ELFCLASS64
    header[5] = 1  # LSB (little-endian)
    header[6] = 1  # EV_CURRENT
    # e_type at offset 16: ET_EXEC (2)
    struct.pack_into("<H", header, 16, 2)
    # e_machine at offset 18: EM_X86_64 (62)
    struct.pack_into("<H", header, 18, 62)
    # e_version at offset 20: EV_CURRENT (1)
    struct.pack_into("<I", header, 20, 1)
    # e_entry at offset 24: 0x400000
    struct.pack_into("<Q", header, 24, 0x400000)
    # e_phoff at offset 32: 64 (right after header)
    struct.pack_into("<Q", header, 32, 64)
    # e_shoff at offset 40: 0 (no section headers for simplicity)
    struct.pack_into("<Q", header, 40, 0)
    # e_flags at offset 48: 0
    struct.pack_into("<I", header, 48, 0)
    # e_ehsize at offset 52: 64
    struct.pack_into("<H", header, 52, 64)
    # e_phentsize at offset 54: 56 (ELF64 program header entry size)
    struct.pack_into("<H", header, 54, 56)
    # e_phnum at offset 56: 1
    struct.pack_into("<H", header, 56, 1)
    # e_shentsize at offset 58: 0
    struct.pack_into("<H", header, 58, 0)
    # e_shnum at offset 60: 0
    struct.pack_into("<H", header, 60, 0)
    # e_shstrndx at offset 62: 0
    struct.pack_into("<H", header, 62, 0)

    # Program Header (56 bytes) at offset 64
    # p_type = PT_LOAD (1)
    struct.pack_into("<I", header, 64, 1)
    # p_flags = PF_R | PF_X (5)
    struct.pack_into("<I", header, 68, 5)
    # p_offset = 0
    struct.pack_into("<Q", header, 72, 0)
    # p_vaddr = 0x400000
    struct.pack_into("<Q", header, 80, 0x400000)
    # p_paddr = 0x400000
    struct.pack_into("<Q", header, 88, 0x400000)
    # p_filesz = 0x1000
    struct.pack_into("<Q", header, 96, 0x1000)
    # p_memsz = 0x1000
    struct.pack_into("<Q", header, 104, 0x1000)
    # p_align = 0x1000
    struct.pack_into("<Q", header, 112, 0x1000)

    # Add code bytes at offset 0x1000 within file
    code = bytes([0x90, 0x90, 0x48, 0x89, 0xE5, 0xC3])
    # Pad file to at least 0x1000 + len(code)
    padded = bytearray(0x1000 + len(code))
    padded[0:len(header)] = header
    padded[0x1000:0x1000 + len(code)] = code

    elf_path.write_bytes(bytes(padded))
    return elf_path


# ---------------------------------------------------------------------------
# 테스트: 데이터 모델
# ---------------------------------------------------------------------------


def test_section_info_creation() -> None:
    s = SectionInfo(
        name=".text",
        virtual_address=0x1000,
        virtual_size=0x200,
        raw_offset=0x200,
        raw_size=0x200,
        characteristics=0x60000020,
        is_executable=True,
        is_writable=False,
        is_readable=True,
    )
    assert s.name == ".text"
    assert s.is_executable is True
    d = s.to_dict()
    assert d["name"] == ".text"


def test_symbol_info_creation() -> None:
    sym = SymbolInfo(
        name="main",
        address=0x401000,
        size=100,
        symbol_type="function",
        is_exported=True,
    )
    assert sym.name == "main"
    assert sym.symbol_type == "function"
    d = sym.to_dict()
    assert d["name"] == "main"


def test_import_export_info() -> None:
    imp = ImportInfo(dll_name="kernel32.dll", function_name="CreateFileA", address=0x1000)
    assert imp.dll_name == "kernel32.dll"
    assert imp.function_name == "CreateFileA"

    exp = ExportInfo(function_name="main", address=0x401000, ordinal=1)
    assert exp.function_name == "main"


# ---------------------------------------------------------------------------
# 테스트: PE 파서
# ---------------------------------------------------------------------------


def test_pe_parser_minimal(tmp_path: Path) -> None:
    pe_path = _make_minimal_pe(tmp_path)
    parser = PeParser(pe_path.read_bytes(), str(pe_path))
    bi = parser.parse()

    assert bi.file_format == "PE"
    assert bi.architecture == "x64"
    assert bi.entry_point == 0x1000
    assert bi.image_base == 0x140000000
    assert bi.file_size > 0
    assert len(bi.sections) == 1
    assert bi.sections[0].name == ".text"
    assert bi.sections[0].is_executable is True


def test_load_binary_pe(tmp_path: Path) -> None:
    pe_path = _make_minimal_pe(tmp_path)
    bi = load_binary(pe_path)
    assert isinstance(bi, BinaryInfo)
    assert bi.file_format == "PE"
    assert bi.architecture == "x64"


# ---------------------------------------------------------------------------
# 테스트: ELF 파서
# ---------------------------------------------------------------------------


def test_elf_parser_minimal(tmp_path: Path) -> None:
    elf_path = _make_minimal_elf64(tmp_path)
    parser = ElfParser(elf_path.read_bytes(), str(elf_path))
    bi = parser.parse()

    assert bi.file_format == "ELF"
    assert bi.architecture == "x64"
    assert bi.entry_point == 0x400000
    assert len(bi.sections) >= 1
    # 실행 가능 세그먼트가 있어야 함
    exec_sections = [s for s in bi.sections if s.is_executable]
    assert len(exec_sections) >= 1


def test_load_binary_elf(tmp_path: Path) -> None:
    elf_path = _make_minimal_elf64(tmp_path)
    bi = load_binary(elf_path)
    assert isinstance(bi, BinaryInfo)
    assert bi.file_format == "ELF"
    assert bi.architecture == "x64"


# ---------------------------------------------------------------------------
# 테스트: 지원하지 않는 포맷
# ---------------------------------------------------------------------------


def test_load_binary_unsupported(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.bin"
    bad_path.write_bytes(b"\x00\x01\x02\x03")
    with pytest.raises(ValueError, match="지원하지 않는"):
        load_binary(bad_path)


def test_load_binary_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        load_binary("/nonexistent/path/to/file.bin")


# ---------------------------------------------------------------------------
# 테스트: 실제 시스템 ELF (/usr/bin/python3)
# ---------------------------------------------------------------------------


def test_load_system_elf() -> None:
    elf_path = Path("/usr/bin/python3")
    if not elf_path.exists():
        pytest.skip("/usr/bin/python3 not found")
    bi = load_binary(elf_path)
    assert bi.file_format == "ELF"
    assert bi.architecture in ("x64", "x86")
    assert bi.entry_point > 0
    assert bi.file_size > 0
    assert len(bi.sections) > 0
    exec_sections = bi.get_code_sections()
    assert len(exec_sections) > 0
    # section_by_address
    bi.get_section_by_address(bi.entry_point)
    # entry point may or may not be in a loaded section in our minimal parse


__all__ = [
    "test_section_info_creation",
    "test_symbol_info_creation",
    "test_import_export_info",
    "test_pe_parser_minimal",
    "test_load_binary_pe",
    "test_elf_parser_minimal",
    "test_load_binary_elf",
    "test_load_binary_unsupported",
    "test_load_binary_not_found",
    "test_load_system_elf",
]

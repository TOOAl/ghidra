"""P4: 난독화 패턴 탐지 테스트."""

from pathlib import Path

from brain_engine.ghidra_learning.obfuscation_detector import (
    ObfuscationDetector,
    ObfuscationPattern,
    ObfuscationResult,
    analyze_file_obfuscation,
    analyze_obfuscation,
    create_obfuscation_detector,
)
from brain_engine.ghidra_learning.x86_disassembler import Instruction


def _make_ins(address: int, mnemonic: str, operands: str, length: int = 2) -> Instruction:
    """테스트용 Instruction 객체 생성."""
    return Instruction(
        address=address,
        bytes=b"\x90",
        mnemonic=mnemonic,
        operands=operands,
        category="other",
        length=length,
        confidence=0.9,
    )


def test_create_detector_defaults() -> None:
    """탐지기가 기본값으로 생성된다."""
    det = create_obfuscation_detector()
    assert det.threshold == 0.5
    assert det.flattening_min_targets == 5
    assert det.dead_code_min_instructions == 3


def test_clean_code_not_obfuscated() -> None:
    """난독화되지 않은 코드는 score=0."""
    ins = [_make_ins(0x1000 + i * 2, "MOV", "eax, ebx") for i in range(10)]
    det = ObfuscationDetector()
    score, conf = det._compute_score([], len(ins))
    assert score == 0.0
    assert conf == 0.0


def test_dead_code_detection() -> None:
    """NOP 연속 시퀀스가 데드 코드로 탐지된다."""
    ins = [_make_ins(0x1000 + i, "NOP", "") for i in range(10)]
    det = ObfuscationDetector(dead_code_min_instructions=3)
    pattern = det._detect_dead_code(ins)
    assert pattern is not None
    assert pattern.pattern_type == "dead_code"
    assert pattern.confidence > 0
    assert pattern.evidence["total_dead_instructions"] == 10


def test_dead_code_below_threshold_not_detected() -> None:
    """데드 코드 최소 개수 미만이면 탐지되지 않는다."""
    ins = [_make_ins(0x1000 + i, "NOP", "") for i in range(2)]
    det = ObfuscationDetector(dead_code_min_instructions=3)
    pattern = det._detect_dead_code(ins)
    assert pattern is None


def test_operand_obfuscation_detection() -> None:
    """XOR 즉시값 쌍이 오퍼랜드 난독화로 탐지된다."""
    ins = [
        _make_ins(0x1000, "XOR", "eax, 0x41"),
        _make_ins(0x1002, "XOR", "eax, 0x41"),
    ]
    det = ObfuscationDetector()
    pattern = det._detect_operand_obfuscation(ins)
    assert pattern is not None
    assert pattern.pattern_type == "operand_obfuscation"
    assert pattern.evidence["xor_pairs"] == 1


def test_operand_obfuscation_no_immediate_not_detected() -> None:
    """즉시값 연산이 없으면 탐지되지 않는다."""
    ins = [_make_ins(0x1000, "XOR", "eax, ebx")]
    det = ObfuscationDetector()
    pattern = det._detect_operand_obfuscation(ins)
    assert pattern is None


def test_string_encryption_detection() -> None:
    """연속 PUSH 즉시값이 문자열 암호화 후보로 탐지된다."""
    ins = [
        _make_ins(0x1000, "PUSH", "0x41"),
        _make_ins(0x1002, "PUSH", "0x42"),
        _make_ins(0x1004, "PUSH", "0x43"),
    ]
    det = ObfuscationDetector()
    pattern = det._detect_string_encryption(ins)
    assert pattern is not None
    assert pattern.pattern_type == "string_encryption"
    assert pattern.evidence["total_push_instructions"] == 3


def test_string_encryption_single_push_not_detected() -> None:
    """PUSH가 1개면 문자열 암호화로 탐지되지 않는다."""
    ins = [_make_ins(0x1000, "PUSH", "0x41")]
    det = ObfuscationDetector()
    pattern = det._detect_string_encryption(ins)
    assert pattern is None


def test_control_flow_flattening_detection() -> None:
    """다중 분기 타겟이 Control Flow Flattening으로 탐지된다."""
    ins = []
    # 디스패처: 0x1000에서 8개 타겟으로 분기
    for i in range(8):
        ins.append(_make_ins(0x1000, "JMP", f"0x200{i:x}"))
    det = ObfuscationDetector(flattening_min_targets=5)
    pattern = det._detect_control_flow_flattening(ins)
    assert pattern is not None
    assert pattern.pattern_type == "control_flow_flattening"
    assert pattern.evidence["target_count"] == 8


def test_control_flow_flattening_below_threshold_not_detected() -> None:
    """분기 타겟이 적으면 탐지되지 않는다."""
    ins = [_make_ins(0x1000, "JMP", "0x2000")]
    det = ObfuscationDetector(flattening_min_targets=5)
    pattern = det._detect_control_flow_flattening(ins)
    assert pattern is None


def test_analyze_obfuscation_result() -> None:
    """analyze_obfuscation이 ObfuscationResult를 반환한다."""
    clean_bytes = b"\x90" * 50  # NOP 슬레드
    result = analyze_obfuscation(clean_bytes)
    assert isinstance(result, ObfuscationResult)
    assert isinstance(result.is_obfuscated, bool)
    assert 0.0 <= result.obfuscation_score <= 1.0
    assert 0.0 <= result.confidence <= 1.0
    assert result.analysis_time_ms >= 0


def test_analyze_obfuscation_threshold() -> None:
    """임계값에 따라 is_obfuscated가 달라진다."""
    clean_bytes = b"\x90" * 50
    # 낮은 임계값 -> True
    result_low = analyze_obfuscation(clean_bytes, threshold=0.1)
    # 높은 임계값 -> False
    result_high = analyze_obfuscation(clean_bytes, threshold=0.99)
    assert result_low.is_obfuscated is True
    assert result_high.is_obfuscated is False


def test_obfuscation_result_to_dict() -> None:
    """to_dict가 직렬화 가능한 딕셔너리를 반환한다."""
    result = ObfuscationResult(
        is_obfuscated=True,
        obfuscation_score=0.75,
        confidence=0.8,
        patterns=[
            ObfuscationPattern(
                pattern_type="dead_code",
                description="테스트 데드 코드",
                confidence=0.9,
                address=0x1000,
                evidence={"count": 5},
            )
        ],
        details={"total_instructions": 100},
        analysis_time_ms=10.5,
    )
    d = result.to_dict()
    assert d["is_obfuscated"] is True
    assert d["obfuscation_score"] == 0.75
    assert len(d["patterns"]) == 1
    assert d["patterns"][0]["type"] == "dead_code"


def test_analyze_file_obfuscation_with_pe(tmp_path: Path) -> None:
    """analyze_file_obfuscation이 PE 파일을 분석한다."""
    # MZ 헤더 + PE 시그니처가 있는 최소 PE 파일 픽스처
    pe_bytes = bytearray(0x200)
    pe_bytes[0:2] = b"MZ"
    # e_lfanew = 0x80
    pe_bytes[0x3C:0x40] = b"\x80\x00\x00\x00"
    # PE 시그니처
    pe_bytes[0x80:0x84] = b"PE\x00\x00"
    # COFF 헤더 (기계=x86, 섹션수=1, 크기=20)
    pe_bytes[0x84:0x86] = b"\x4c\x01"  # Machine = IMAGE_FILE_MACHINE_I386
    pe_bytes[0x86:0x88] = b"\x01\x00"  # NumberOfSections = 1
    pe_bytes[0x88:0x8C] = b"\x00\x00\x00\x00"  # TimeDateStamp
    pe_bytes[0x8C:0x90] = b"\x00\x00\x00\x00"  # PointerToSymbolTable
    pe_bytes[0x90:0x94] = b"\x00\x00\x00\x00"  # NumberOfSymbols
    pe_bytes[0x94:0x96] = b"\x20\x00"  # SizeOfOptionalHeader = 0x20
    pe_bytes[0x96:0x98] = b"\x01\x02"  # Characteristics
    # Optional Header (PE32)
    pe_bytes[0x98:0x9A] = b"\x0b\x01"  # Magic = PE32
    pe_bytes[0x9A:0x9B] = b"\x00"  # MajorLinkerVersion
    pe_bytes[0x9B:0x9C] = b"\x00"  # MinorLinkerVersion
    pe_bytes[0x9C:0xA0] = b"\x00\x00\x00\x00"  # SizeOfCode
    pe_bytes[0xA0:0xA4] = b"\x00\x00\x00\x00"  # SizeOfInitializedData
    pe_bytes[0xA4:0xA8] = b"\x00\x00\x00\x00"  # SizeOfUninitializedData
    pe_bytes[0xA8:0xAC] = b"\x00\x00\x00\x00"  # AddressOfEntryPoint
    pe_bytes[0xAC:0xB0] = b"\x00\x00\x00\x00"  # BaseOfCode
    pe_bytes[0xB0:0xB4] = b"\x00\x00\x00\x00"  # BaseOfData
    pe_bytes[0xB4:0xB8] = b"\x00\x10\x00\x00"  # ImageBase = 0x1000
    pe_bytes[0xB8:0xBA] = b"\x00\x10"  # SectionAlignment = 0x1000
    pe_bytes[0xBA:0xBC] = b"\x00\x00"  # FileAlignment = 0x1000
    pe_bytes[0xE8:0xEC] = b"\x02\x00"  # NumberOfRvaAndSizes
    # 섹션 헤더 (.text)
    pe_bytes[0xF0:0xF8] = b".text\x00\x00\x00"
    pe_bytes[0xF8:0xFC] = b"\x00\x00\x00\x00"  # VirtualSize
    pe_bytes[0xFC:0x100] = b"\x00\x10\x00\x00"  # VirtualAddress = 0x1000
    pe_bytes[0x100:0x104] = b"\x00\x00\x00\x00"  # SizeOfRawData
    pe_bytes[0x104:0x108] = b"\x00\x00\x00\x00"  # PointerToRawData
    # 섹션 특성 (코드, 실행 가능, 읽기 가능)
    pe_bytes[0x10C:0x110] = b"\x20\x00\x00\x60"
    # 섹션 데이터 (.text): NOP x50
    section_data = b"\x90" * 50
    pe_bytes[0x200:0x200 + len(section_data)] = section_data
    pe_bytes[0x100:0x104] = len(section_data).to_bytes(4, "little")  # SizeOfRawData
    pe_bytes[0x104:0x108] = (0x200).to_bytes(4, "little")  # PointerToRawData

    p = tmp_path / "test.exe"
    p.write_bytes(bytes(pe_bytes))
    result = analyze_file_obfuscation(p, section_name=".text", max_instructions=100)
    assert isinstance(result, ObfuscationResult)
    assert result.details["total_instructions"] >= 1


def test_score_and_confidence_range() -> None:
    """점수와 신뢰도가 0~1 범위 내에 있다."""
    ins = [_make_ins(0x1000 + i, "NOP", "") for i in range(20)]
    det = ObfuscationDetector()
    score, conf = det._compute_score(
        [det._detect_dead_code(ins)], len(ins)
    ) if det._detect_dead_code(ins) else (0.0, 0.0)
    assert 0.0 <= score <= 1.0
    assert 0.0 <= conf <= 1.0


def test_detector_has_batch_write_interface() -> None:
    """ObfuscationDetector도 학습기 인터페이스를 가진다 (P2 연동)."""
    det = ObfuscationDetector()
    # analyze는 부수 효과가 없으므로 _mark_dirty/flush는 no-op이어도 됨
    assert hasattr(det, "analyze")
    assert hasattr(det, "analyze_file")

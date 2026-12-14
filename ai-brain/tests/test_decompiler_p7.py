"""Phase 7: Decompiler tests."""

from brain_engine.ghidra_learning.decompiler import (
    ArithmeticPattern,
    CallPattern,
    CmpJmpPattern,
    DecompilationPattern,
    DecompilationResult,
    DecompiledFunction,
    MovPattern,
    NopPattern,
    RetPattern,
    UnconditionalJumpPattern,
    create_decompiler,
    decompile_code,
)
from brain_engine.ghidra_learning.x86_disassembler import Instruction


def test_cmp_jmp_pattern_match() -> None:
    """CMP+JE 패턴 매칭이 동작한다."""
    pattern = CmpJmpPattern()
    ins1 = Instruction(
        address=0x1000, bytes=b"\x3b\xc1", mnemonic="CMP",
        operands="eax, ecx", category="comparison", length=2, confidence=0.9,
    )
    ins2 = Instruction(
        address=0x1002, bytes=b"\x74\x0a", mnemonic="JE",
        operands="+0xa", category="control_flow", length=2, confidence=0.9,
    )
    result = pattern.match([ins1, ins2], 0)
    assert result is not None
    pseudo, consumed = result
    assert consumed == 2
    assert "if (" in pseudo


def test_unconditional_jump_pattern() -> None:
    """JMP 패턴 매칭이 동작한다."""
    pattern = UnconditionalJumpPattern()
    ins = Instruction(
        address=0x1000, bytes=b"\xe9\x10\x00\x00\x00", mnemonic="JMP",
        operands="0x1014", category="control_flow", length=5, confidence=0.9,
    )
    result = pattern.match([ins], 0)
    assert result is not None
    pseudo, consumed = result
    assert consumed == 1
    assert "goto" in pseudo


def test_call_pattern() -> None:
    """CALL 패턴 매칭이 동작한다."""
    pattern = CallPattern()
    ins = Instruction(
        address=0x1000, bytes=b"\xe8\x10\x00\x00\x00", mnemonic="CALL",
        operands="0x1014", category="control_flow", length=5, confidence=0.9,
    )
    result = pattern.match([ins], 0)
    assert result is not None
    pseudo, consumed = result
    assert consumed == 1
    assert "sub_" in pseudo


def test_mov_pattern() -> None:
    """MOV 패턴 매칭이 동작한다."""
    pattern = MovPattern()
    ins = Instruction(
        address=0x1000, bytes=b"\x8b\xc1", mnemonic="MOV",
        operands="eax, ecx", category="data_transfer", length=2, confidence=0.9,
    )
    result = pattern.match([ins], 0)
    assert result is not None
    pseudo, consumed = result
    assert consumed == 1
    assert "eax = ecx" in pseudo


def test_arithmetic_pattern() -> None:
    """ADD/SUB/XOR 패턴 매칭이 동작한다."""
    pattern = ArithmeticPattern()
    ins = Instruction(
        address=0x1000, bytes=b"\x01\xc8", mnemonic="ADD",
        operands="eax, ecx", category="arithmetic", length=2, confidence=0.9,
    )
    result = pattern.match([ins], 0)
    assert result is not None
    pseudo, consumed = result
    assert "eax +=" in pseudo
    assert "ecx" in pseudo


def test_ret_pattern() -> None:
    """RET 패턴 매칭이 동작한다."""
    pattern = RetPattern()
    ins = Instruction(
        address=0x1000, bytes=b"\xc3", mnemonic="RET",
        operands="", category="control_flow", length=1, confidence=0.9,
    )
    result = pattern.match([ins], 0)
    assert result is not None
    pseudo, consumed = result
    assert consumed == 1
    assert "return" in pseudo


def test_nop_pattern() -> None:
    """NOP 패턴 매칭이 동작한다."""
    pattern = NopPattern()
    ins = Instruction(
        address=0x1000, bytes=b"\x90", mnemonic="NOP",
        operands="", category="other", length=1, confidence=0.9,
    )
    result = pattern.match([ins], 0)
    assert result is not None
    pseudo, consumed = result
    assert "nop" in pseudo.lower()


def test_pattern_priority_ordering() -> None:
    """패턴 우선순위가 적용된다."""
    patterns = [
        NopPattern(),
        CmpJmpPattern(),
        RetPattern(),
    ]
    patterns.sort(key=lambda p: p.priority(), reverse=True)
    assert patterns[0].priority() >= patterns[1].priority() >= patterns[2].priority()


def test_decompiler_creation() -> None:
    """Decompiler가 생성된다."""
    dec = create_decompiler()
    assert dec is not None
    assert len(dec.patterns) > 0


def test_decompile_simple_code() -> None:
    """간단한 코드를 디컴파일한다."""
    # mov eax, 1 (b8 01 00 00 00) + ret (c3)
    code = b"\xb8\x01\x00\x00\x00\xc3"
    result = decompile_code(code)
    assert isinstance(result, DecompilationResult)
    assert result.total_functions >= 1
    assert result.analysis_time_ms >= 0


def test_decompiled_function_to_dict() -> None:
    """DecompiledFunction이 딕셔너리로 변환된다."""
    func = DecompiledFunction(
        name="test_func",
        address=0x1000,
        pseudocode="eax = 1;\nreturn;",
        confidence=0.8,
        variables={"eax": "int"},
        calls=["sub_0x2000"],
        blocks=1,
    )
    d = func.to_dict()
    assert d["name"] == "test_func"
    assert d["address"] == 0x1000
    assert d["confidence"] == 0.8
    assert d["variables"] == {"eax": "int"}


def test_decompilation_result_to_dict() -> None:
    """DecompilationResult가 딕셔너리로 변환된다."""
    result = DecompilationResult(
        functions=[
            DecompiledFunction(
                name="main", address=0x1000,
                pseudocode="return;", confidence=0.9, blocks=1,
            )
        ],
        total_functions=1,
        total_blocks=1,
        average_confidence=0.9,
        analysis_time_ms=5.5,
    )
    d = result.to_dict()
    assert d["total_functions"] == 1
    assert d["average_confidence"] == 0.9
    assert len(d["functions"]) == 1


def test_register_custom_pattern() -> None:
    """사용자 정의 패턴을 등록할 수 있다."""

    class CustomPattern(DecompilationPattern):
        def priority(self) -> int:
            return 90

        def match(
            self, instructions: list[Instruction], start_index: int
        ) -> tuple[str, int] | None:
            return None

    dec = create_decompiler()
    initial_count = len(dec.patterns)
    dec.register_pattern(CustomPattern())
    assert len(dec.patterns) == initial_count + 1
    # 우선순위 90이 가장 높아야 함
    assert dec.patterns[0].priority() == 90


def test_empty_code() -> None:
    """빈 코드에 대한 디컴파일이 동작한다."""
    result = decompile_code(b"")
    assert result.total_functions == 0
    assert result.average_confidence == 0.0


def test_pattern_no_match() -> None:
    """매칭되지 않는 명령어는 None을 반환한다."""
    pattern = CmpJmpPattern()
    ins = Instruction(
        address=0x1000, bytes=b"\x90", mnemonic="NOP",
        operands="", category="other", length=1, confidence=0.9,
    )
    result = pattern.match([ins], 0)
    assert result is None


def test_decompiler_confidence_range() -> None:
    """디컴파일 신뢰도가 0~1 범위 내에 있다."""
    code = b"\xb8\x01\x00\x00\x00\xc3"
    result = decompile_code(code)
    for func in result.functions:
        assert 0.0 <= func.confidence <= 1.0

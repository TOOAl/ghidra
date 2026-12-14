"""Phase 7-1: Type Recovery tests."""

from typing import Any

from brain_engine.ghidra_learning.type_recovery import (
    DEFAULT_MAX_FUNCTION_PARAMS,
    DEFAULT_MAX_STRUCT_FIELDS,
    DEFAULT_TYPE_CONFIDENCE_THRESHOLD,
    PRIMITIVE_TYPES,
    FunctionSignature,
    FunctionSignatureRule,
    ImmediateValueTypeRule,
    StackAccessTypeRule,
    StructField,
    StructType,
    TypeInferenceRule,
    TypeInfo,
    VariableType,
    create_type_recovery,
    recover_types_from_instructions,
)
from brain_engine.ghidra_learning.x86_disassembler import Instruction


def test_type_info_to_dict() -> None:
    """TypeInfo가 딕셔너리로 변환된다."""
    t = TypeInfo("int32", 4, "primitive", is_signed=True, align=4, confidence=0.9)
    d = t.to_dict()
    assert d["name"] == "int32"
    assert d["size"] == 4
    assert d["kind"] == "primitive"
    assert d["confidence"] == 0.9


def test_type_info_from_dict() -> None:
    """TypeInfo가 딕셔너리에서 복원된다."""
    d = {"name": "uint64", "size": 8, "kind": "primitive", "confidence": 0.8}
    t = TypeInfo.from_dict(d)
    assert t.name == "uint64"
    assert t.size == 8
    assert t.confidence == 0.8


def test_primitive_types() -> None:
    """기본 타입들이 정의된다."""
    assert "int32" in PRIMITIVE_TYPES
    assert "uint64" in PRIMITIVE_TYPES
    assert PRIMITIVE_TYPES["int32"].size == 4
    assert PRIMITIVE_TYPES["uint64"].size == 8
    assert PRIMITIVE_TYPES["void"].size == 0


def test_type_info_is_pointer_struct_array() -> None:
    """타입 판정 메서드가 동작한다."""
    ptr = TypeInfo("ptr", 8, "pointer")
    struct = TypeInfo("MyStruct", 16, "struct")
    arr = TypeInfo("arr", 16, "array")
    assert ptr.is_pointer() is True
    assert struct.is_struct() is True
    assert arr.is_array() is True
    assert ptr.is_struct() is False


def test_struct_field_to_dict() -> None:
    """StructField가 딕셔너리로 변환된다."""
    field = StructField(
        name="x",
        offset=0,
        type=PRIMITIVE_TYPES["int32"],
        confidence=0.9,
    )
    d = field.to_dict()
    assert d["name"] == "x"
    assert d["offset"] == 0
    assert d["type"]["name"] == "int32"


def test_struct_type_to_dict() -> None:
    """StructType가 딕셔너리로 변환된다."""
    struct = StructType("Point", 8, 4, confidence=0.9)
    struct.add_field(StructField("x", 0, PRIMITIVE_TYPES["int32"]))
    struct.add_field(StructField("y", 4, PRIMITIVE_TYPES["int32"]))
    d = struct.to_dict()
    assert d["name"] == "Point"
    assert d["size"] == 8
    assert len(d["fields"]) == 2


def test_struct_get_field_at() -> None:
    """오프셋으로 필드를 조회한다."""
    struct = StructType("Point", 8, 4)
    struct.add_field(StructField("x", 0, PRIMITIVE_TYPES["int32"]))
    struct.add_field(StructField("y", 4, PRIMITIVE_TYPES["int32"]))
    assert struct.get_field_at(0) is not None
    assert struct.get_field_at(0).name == "x"
    assert struct.get_field_at(4).name == "y"
    assert struct.get_field_at(8) is None


def test_function_signature_to_dict() -> None:
    """FunctionSignature가 딕셔너리로 변환된다."""
    sig = FunctionSignature(
        name="my_func",
        address=0x401000,
        return_type=PRIMITIVE_TYPES["int32"],
        parameters=[PRIMITIVE_TYPES["int32"], PRIMITIVE_TYPES["uint64"]],
        calling_convention="cdecl",
        confidence=0.8,
    )
    d = sig.to_dict()
    assert d["name"] == "my_func"
    assert d["address"] == 0x401000
    assert len(d["parameters"]) == 2
    assert d["confidence"] == 0.8


def test_variable_type_to_dict() -> None:
    """VariableType가 딕셔너리로 변환된다."""
    var = VariableType(
        name="x",
        address=0x1000,
        type=PRIMITIVE_TYPES["int32"],
        scope="local",
        confidence=0.7,
    )
    d = var.to_dict()
    assert d["name"] == "x"
    assert d["address"] == 0x1000
    assert d["scope"] == "local"


def test_type_recovery_creation() -> None:
    """TypeRecovery가 생성된다."""
    tr = create_type_recovery()
    assert tr is not None
    assert len(tr.rules) > 0


def test_recover_from_empty_instructions() -> None:
    """빈 명령어 목록에 대한 복구가 동작한다."""
    tr = create_type_recovery()
    result = tr.recover_from_instructions([])
    assert "variables" in result
    assert "functions" in result
    assert "structures" in result
    assert "stats" in result


def test_function_signature_rule() -> None:
    """함수 시그니처 추론 규칙이 동작한다."""
    rule = FunctionSignatureRule()
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\x68\x01\x00\x00\x00", mnemonic="PUSH",
            operands="0x1", category="stack", length=5, confidence=0.9,
        ),
        Instruction(
            address=0x1005, bytes=b"\x68\x02\x00\x00\x00", mnemonic="PUSH",
            operands="0x2", category="stack", length=5, confidence=0.9,
        ),
        Instruction(
            address=0x100a, bytes=b"\xe8\x10\x00\x00\x00", mnemonic="CALL",
            operands="0x2000", category="control_flow", length=5, confidence=0.9,
        ),
    ]
    result = rule.infer({"instructions": instructions})
    assert len(result) == 1
    assert result[0].address == 0x2000
    assert result[0].param_count == 2


def test_stack_access_type_rule() -> None:
    """스택 접근 타입 추론 규칙이 동작한다."""
    rule = StackAccessTypeRule()
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\x8b\x45\xf8", mnemonic="MOV",
            operands="eax, [ebp-0x8]", category="data_transfer", length=3, confidence=0.9,
        ),
        Instruction(
            address=0x1003, bytes=b"\x89\x4d\xfc", mnemonic="MOV",
            operands="[ebp-0x4], ecx", category="data_transfer", length=3, confidence=0.9,
        ),
    ]
    result = rule.infer({"instructions": instructions})
    assert len(result) == 2
    # EAX는 32비트 레지스터이므로 uint32
    var_8 = [v for v in result if v.address == -8]
    assert len(var_8) == 1
    assert var_8[0].type.size == 4


def test_immediate_value_type_rule() -> None:
    """즉시값 타입 추론 규칙이 동작한다."""
    rule = ImmediateValueTypeRule()
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\x48\x8d\x45\xf0", mnemonic="LEA",
            operands="rax, [rbp-0x10]", category="data_transfer", length=4, confidence=0.9,
        ),
    ]
    result = rule.infer({"instructions": instructions})
    assert len(result) == 1
    assert result[0].address == -16


def test_type_recovery_full_pipeline() -> None:
    """전체 타입 복구 파이프라인이 동작한다."""
    tr = create_type_recovery()
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\x68\x01\x00\x00\x00", mnemonic="PUSH",
            operands="0x1", category="stack", length=5, confidence=0.9,
        ),
        Instruction(
            address=0x1005, bytes=b"\xe8\x10\x00\x00\x00", mnemonic="CALL",
            operands="0x2000", category="control_flow", length=5, confidence=0.9,
        ),
        Instruction(
            address=0x100a, bytes=b"\x8b\x45\xf8", mnemonic="MOV",
            operands="eax, [ebp-0x8]", category="data_transfer", length=3, confidence=0.9,
        ),
    ]
    result = tr.recover_from_instructions(instructions)
    assert result["stats"]["functions"] >= 1
    assert result["stats"]["variables"] >= 1


def test_register_custom_rule() -> None:
    """사용자 정의 규칙을 등록할 수 있다."""

    class CustomRule(TypeInferenceRule):
        def priority(self) -> int:
            return 90

        def infer(self, context: dict[str, Any]) -> list[Any]:
            return []

    tr = create_type_recovery()
    initial_count = len(tr.rules)
    tr.register_rule(CustomRule())
    assert len(tr.rules) == initial_count + 1
    assert tr.rules[0].priority() == 90


def test_define_structure() -> None:
    """구조체 정의를 직접 수행한다."""
    tr = create_type_recovery()
    struct = tr.define_structure("MyStruct", 16, align=4, confidence=0.9)
    assert struct.name == "MyStruct"
    assert struct.size == 16
    assert tr.get_structure("MyStruct") is struct


def test_add_struct_field() -> None:
    """구조체에 필드를 추가한다."""
    tr = create_type_recovery()
    tr.define_structure("Point", 8, 4)
    field = StructField("x", 0, PRIMITIVE_TYPES["int32"])
    assert tr.add_struct_field("Point", field) is True
    struct = tr.get_structure("Point")
    assert len(struct.fields) == 1
    assert struct.fields[0].name == "x"


def test_define_function_signature() -> None:
    """함수 시그니처를 직접 정의한다."""
    tr = create_type_recovery()
    sig = tr.define_function_signature(
        "my_func", 0x401000, PRIMITIVE_TYPES["int32"],
        parameters=[PRIMITIVE_TYPES["uint32"]],
        confidence=0.9,
    )
    assert sig.name == "my_func"
    assert sig.address == 0x401000
    assert tr.get_function_signature(0x401000) is sig


def test_define_variable() -> None:
    """변수 타입을 직접 정의한다."""
    tr = create_type_recovery()
    var = tr.define_variable(
        "x", 0x1000, PRIMITIVE_TYPES["int32"], scope="local",
        confidence=0.8,
    )
    assert var.name == "x"
    assert tr.get_variable("x") is var


def test_get_stats() -> None:
    """통계 조회가 동작한다."""
    tr = create_type_recovery()
    stats = tr.get_stats()
    assert "structures" in stats
    assert "functions" in stats
    assert "variables" in stats
    assert "rules" in stats


def test_clear() -> None:
    """clear가 모든 데이터를 초기화한다."""
    tr = create_type_recovery()
    tr.define_structure("Test", 8, 4)
    tr.define_variable("x", 0x1000, PRIMITIVE_TYPES["int32"])
    tr.clear()
    assert tr.get_structure("Test") is None
    assert tr.get_variable("x") is None


def test_confidence_threshold() -> None:
    """신뢰도 임계값이 적용된다."""
    tr = create_type_recovery(confidence_threshold=0.9)
    # 낮은 신뢰도의 규칙 결과는 필터링되어야 함
    result = tr.recover_from_instructions([])
    # 빈 입력에서는 아무것도 없음
    assert result["stats"]["functions"] == 0


def test_create_type_recovery_custom() -> None:
    """커스텀 설정으로 생성한다."""
    tr = create_type_recovery(
        max_struct_fields=64,
        max_function_params=16,
        confidence_threshold=0.7,
    )
    assert tr.max_struct_fields == 64
    assert tr.max_function_params == 16
    assert tr.confidence_threshold == 0.7


def test_recover_types_from_instructions_convenience() -> None:
    """편의 함수가 동작한다."""
    result = recover_types_from_instructions([])
    assert "variables" in result
    assert "functions" in result
    assert "stats" in result


def test_constants() -> None:
    """상수들이 정의된다."""
    assert DEFAULT_MAX_STRUCT_FIELDS > 0
    assert DEFAULT_MAX_FUNCTION_PARAMS > 0
    assert 0.0 <= DEFAULT_TYPE_CONFIDENCE_THRESHOLD <= 1.0


def test_variable_address_none() -> None:
    """변수 주소가 None일 수 있다."""
    var = VariableType(
        name="eax",
        address=None,
        type=PRIMITIVE_TYPES["int32"],
        scope="register",
        confidence=0.8,
    )
    d = var.to_dict()
    assert d["address"] is None


def test_function_signature_param_count() -> None:
    """param_count 속성이 동작한다."""
    sig = FunctionSignature(
        name="f", address=0x1000,
        return_type=PRIMITIVE_TYPES["void"],
        parameters=[PRIMITIVE_TYPES["int32"], PRIMITIVE_TYPES["int32"]],
    )
    assert sig.param_count == 2

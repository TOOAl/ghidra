"""Phase 7-1: Type Recovery (구조체/타입 복구).

이진 분석 결과로부터 구조체, 타입, 함수 시그니처, 변수 타입을 복구한다.
Ghidra 수준의 고급 리버스 엔지니어링 기능을 제공한다.

Design principles:
  - 추상 기반 클래스(ABC)로 타입 추론 규칙 분리 (확장성)
  - 플러그인 스타일: 신규 타입 추론기 쉽게 추가
  - 순수 Python 표준 라이브러리 사용
  - x86_disassembler 결과와 연동
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_STRUCT_FIELDS: int = 128
DEFAULT_MAX_FUNCTION_PARAMS: int = 32
DEFAULT_TYPE_CONFIDENCE_THRESHOLD: float = 0.5


# ---------------------------------------------------------------------------
# Type system data models
# ---------------------------------------------------------------------------


@dataclass
class TypeInfo:
    """타입 정보."""

    name: str
    size: int
    kind: str
    is_signed: bool = True
    align: int = 1
    element_type: str | None = None
    element_count: int = 0
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size": self.size,
            "kind": self.kind,
            "is_signed": self.is_signed,
            "align": self.align,
            "element_type": self.element_type,
            "element_count": self.element_count,
            "confidence": self.confidence,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> TypeInfo:
        return TypeInfo(
            name=d.get("name", "unknown"),
            size=d.get("size", 0),
            kind=d.get("kind", "primitive"),
            is_signed=d.get("is_signed", True),
            align=d.get("align", 1),
            element_type=d.get("element_type"),
            element_count=d.get("element_count", 0),
            confidence=d.get("confidence", 1.0),
        )

    def is_pointer(self) -> bool:
        return self.kind == "pointer"

    def is_struct(self) -> bool:
        return self.kind == "struct"

    def is_array(self) -> bool:
        return self.kind == "array"


# Built-in primitive types
PRIMITIVE_TYPES: dict[str, TypeInfo] = {
    "void": TypeInfo("void", 0, "void", align=1),
    "uint8": TypeInfo("uint8", 1, "primitive", is_signed=False, align=1),
    "int8": TypeInfo("int8", 1, "primitive", is_signed=True, align=1),
    "uint16": TypeInfo("uint16", 2, "primitive", is_signed=False, align=2),
    "int16": TypeInfo("int16", 2, "primitive", is_signed=True, align=2),
    "uint32": TypeInfo("uint32", 4, "primitive", is_signed=False, align=4),
    "int32": TypeInfo("int32", 4, "primitive", is_signed=True, align=4),
    "uint64": TypeInfo("uint64", 8, "primitive", is_signed=False, align=8),
    "int64": TypeInfo("int64", 8, "primitive", is_signed=True, align=8),
    "float32": TypeInfo("float32", 4, "primitive", is_signed=False, align=4),
    "float64": TypeInfo("float64", 8, "primitive", is_signed=False, align=8),
}


@dataclass
class StructField:
    """구조체 필드."""

    name: str
    offset: int
    type: TypeInfo
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "offset": self.offset,
            "type": self.type.to_dict(),
            "confidence": self.confidence,
        }


@dataclass
class StructType:
    """구조체 타입."""

    name: str
    size: int
    align: int
    fields: list[StructField] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size": self.size,
            "align": self.align,
            "fields": [f.to_dict() for f in self.fields],
            "confidence": self.confidence,
        }

    def get_field_at(self, offset: int) -> StructField | None:
        for f in self.fields:
            if f.offset == offset:
                return f
        return None

    def add_field(self, field: StructField) -> None:
        self.fields.append(field)
        self.fields.sort(key=lambda f: f.offset)


@dataclass
class FunctionSignature:
    """함수 시그니처."""

    name: str
    address: int
    return_type: TypeInfo
    parameters: list[TypeInfo] = field(default_factory=list)
    calling_convention: str = "cdecl"
    confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "address": self.address,
            "return_type": self.return_type.to_dict(),
            "parameters": [p.to_dict() for p in self.parameters],
            "calling_convention": self.calling_convention,
            "confidence": self.confidence,
        }

    @property
    def param_count(self) -> int:
        return len(self.parameters)


@dataclass
class VariableType:
    """변수 타입 정보."""

    name: str
    address: int | None
    type: TypeInfo
    scope: str = "local"
    confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "address": self.address,
            "type": self.type.to_dict(),
            "scope": self.scope,
            "confidence": self.confidence,
        }


# ---------------------------------------------------------------------------
# Abstract base classes (extensibility)
# ---------------------------------------------------------------------------


class TypeInferenceRule(ABC):
    """타입 추론 규칙 추상 기반 클래스."""

    @abstractmethod
    def infer(
        self,
        context: dict[str, Any],
    ) -> list[Any]:
        raise NotImplementedError

    @abstractmethod
    def priority(self) -> int:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Default type inference rules
# ---------------------------------------------------------------------------


class StackAccessTypeRule(TypeInferenceRule):
    """스택 접근 패턴 기반 변수 타입 추론 규칙."""

    def priority(self) -> int:
        return 70

    def infer(
        self,
        context: dict[str, Any],
    ) -> list[VariableType]:
        instructions = context.get("instructions", [])
        variables: list[VariableType] = []

        import re

        offset_sizes: dict[int, list[int]] = {}

        for ins in instructions:
            mnemonic = ins.mnemonic.upper()
            operands = ins.operands

            if mnemonic in {"MOV", "ADD", "SUB", "CMP", "TEST"}:
                stack_refs = re.findall(
                    r"\[(?:EBP|RBP|ESP|RSP)[+-]0x([0-9a-fA-F]+)\]",
                    operands,
                    re.IGNORECASE,
                )
                for ref in stack_refs:
                    # [ebp-0x8] 형태에서 부호 추출
                    sign_match = re.search(
                        r"\[(?:EBP|RBP|ESP|RSP)([+-])0x[0-9a-fA-F]+\]",
                        operands,
                        re.IGNORECASE,
                    )
                    sign = -1 if sign_match and sign_match.group(1) == "-" else 1
                    offset = sign * int(ref, 16)
                    access_size = self._estimate_access_size(ins)
                    offset_sizes.setdefault(offset, []).append(access_size)

        for offset, sizes in offset_sizes.items():
            max_size = max(sizes)
            var_type = self._size_to_type(max_size)
            var_name = f"var_{offset:+d}"

            variables.append(
                VariableType(
                    name=var_name,
                    address=offset,
                    type=var_type,
                    scope="local",
                    confidence=0.6,
                )
            )

        return variables

    def _estimate_access_size(self, ins: Any) -> int:
        mnemonic = ins.mnemonic.upper()
        operands = ins.operands

        if any(r in operands.upper() for r in {"RAX", "RBX", "RCX", "RDX", "RDI", "RSI", "RBP", "RSP", "R8", "R9", "R10", "R11", "R12", "R13", "R14", "R15"}):
            return 8
        if any(r in operands.upper() for r in {"EAX", "EBX", "ECX", "EDX", "EDI", "ESI", "EBP", "ESP"}):
            return 4
        if any(r in operands.upper() for r in {"AX", "BX", "CX", "DX"}):
            return 2
        if any(r in operands.upper() for r in {"AL", "BL", "CL", "DL"}):
            return 1

        if mnemonic in {"MOVSQ", "CMPSQ", "STOSQ", "LODSQ", "SCASQ"}:
            return 8
        if mnemonic in {"MOVSD", "CMPSD", "STOSD", "LODSD", "SCASD"}:
            return 4
        if mnemonic in {"MOVSW", "CMPSW", "STOSW", "LODSW", "SCASW"}:
            return 2
        if mnemonic in {"MOVSB", "CMPSB", "STOSB", "LODSB", "SCASB"}:
            return 1

        return 4

    def _size_to_type(self, size: int) -> TypeInfo:
        if size == 1:
            return PRIMITIVE_TYPES["uint8"]
        if size == 2:
            return PRIMITIVE_TYPES["uint16"]
        if size == 4:
            return PRIMITIVE_TYPES["uint32"]
        if size == 8:
            return PRIMITIVE_TYPES["uint64"]
        return PRIMITIVE_TYPES["uint8"]


class ImmediateValueTypeRule(TypeInferenceRule):
    """즉시값 패턴 기반 타입 추론 규칙."""

    def priority(self) -> int:
        return 60

    def infer(
        self,
        context: dict[str, Any],
    ) -> list[VariableType]:
        instructions = context.get("instructions", [])
        variables: list[VariableType] = []

        import re

        for ins in instructions:
            operands = ins.operands

            lea_match = re.match(
                r"(RAX|RBX|RCX|RDX|RSI|RDI|RBP|RSP|R8|R9|R10|R11|R12|R13|R14|R15|EAX|EBX|ECX|EDX|ESI|EDI|EBP|ESP|AX|BX|CX|DX|SI|DI|BP|SP|AL|BL|CL|DL|AH|BH|CH|DH),\s*\[(?:EBP|RBP)[+-]0x([0-9a-fA-F]+)\]",
                operands,
                re.IGNORECASE,
            )
            if lea_match:
                reg = lea_match.group(1)
                # [rbp-0x10] 형태에서 부호 추출
                sign_match = re.search(
                    r"\[(?:EBP|RBP)([+-])0x[0-9a-fA-F]+\]",
                    operands,
                    re.IGNORECASE,
                )
                sign = -1 if sign_match and sign_match.group(1) == "-" else 1
                offset = sign * int(lea_match.group(2), 16)
                variables.append(
                    VariableType(
                        name=f"field_{reg.lower()}",
                        address=offset,
                        type=PRIMITIVE_TYPES["uint64"],
                        scope="local",
                        confidence=0.5,
                    )
                )

            struct_refs = re.findall(
                r"\[(?:RAX|RBX|RCX|RDX|RDI|RSI|R8|R9|R10|R11|R12|R13|R14|R15)\+0x([0-9a-fA-F]+)\]",
                operands,
            )
            for ref in struct_refs:
                offset = int(ref, 16)
                variables.append(
                    VariableType(
                        name=f"struct_field_0x{offset:x}",
                        address=offset,
                        type=PRIMITIVE_TYPES["uint64"],
                        scope="local",
                        confidence=0.4,
                    )
                )

        return variables


class FunctionSignatureRule(TypeInferenceRule):
    """함수 시그니처 추론 규칙."""

    def priority(self) -> int:
        return 80

    def infer(
        self,
        context: dict[str, Any],
    ) -> list[FunctionSignature]:
        instructions = context.get("instructions", [])
        functions: list[FunctionSignature] = []

        for i, ins in enumerate(instructions):
            if ins.mnemonic.upper() != "CALL":
                continue

            target = self._extract_call_target(ins.operands)
            if target is None:
                continue

            param_count = 0
            for j in range(max(0, i - 5), i):
                prev_ins = instructions[j]
                if prev_ins.mnemonic.upper() == "PUSH":
                    param_count += 1

            return_type = PRIMITIVE_TYPES["uint32"]

            functions.append(
                FunctionSignature(
                    name=f"sub_{target:x}",
                    address=target,
                    return_type=return_type,
                    parameters=[PRIMITIVE_TYPES["uint32"]] * param_count,
                    calling_convention="cdecl",
                    confidence=0.5,
                )
            )

        return functions

    def _extract_call_target(self, operands: str) -> int | None:
        import re
        m = re.match(r"^(0[xX][0-9a-fA-F]+|\d+)$", operands.strip())
        if m:
            val = m.group(1)
            return int(val, 16) if val.startswith(("0x", "0X")) else int(val)
        return None


# ---------------------------------------------------------------------------
# Type recovery main class
# ---------------------------------------------------------------------------


class TypeRecovery:
    """타입 복구 엔진."""

    def __init__(
        self,
        rules: list[TypeInferenceRule] | None = None,
        max_struct_fields: int = DEFAULT_MAX_STRUCT_FIELDS,
        max_function_params: int = DEFAULT_MAX_FUNCTION_PARAMS,
        confidence_threshold: float = DEFAULT_TYPE_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.rules = rules or self._default_rules()
        self.rules.sort(key=lambda r: r.priority(), reverse=True)
        self.max_struct_fields = max(1, max_struct_fields)
        self.max_function_params = max(1, max_function_params)
        self.confidence_threshold = max(0.0, min(1.0, confidence_threshold))

        self._structures: dict[str, StructType] = {}
        self._function_signatures: dict[int, FunctionSignature] = {}
        self._variables: dict[str, VariableType] = {}

    def _default_rules(self) -> list[TypeInferenceRule]:
        return [
            FunctionSignatureRule(),
            StackAccessTypeRule(),
            ImmediateValueTypeRule(),
        ]

    def register_rule(self, rule: TypeInferenceRule) -> None:
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority(), reverse=True)

    def recover_from_instructions(
        self,
        instructions: list[Any],
        base_address: int = 0x1000,
    ) -> dict[str, Any]:
        context = {
            "instructions": instructions,
            "base_address": base_address,
        }

        variables: list[VariableType] = []
        functions: list[FunctionSignature] = []
        structures: list[StructType] = []

        for rule in self.rules:
            try:
                results = rule.infer(context)
                for r in results:
                    if isinstance(r, VariableType):
                        if r.confidence >= self.confidence_threshold:
                            variables.append(r)
                    elif isinstance(r, FunctionSignature):
                        if r.confidence >= self.confidence_threshold:
                            functions.append(r)
                    elif isinstance(r, StructType):
                        if r.confidence >= self.confidence_threshold:
                            structures.append(r)
            except Exception:
                continue

        self._merge_variables(variables)
        self._merge_functions(functions)
        self._merge_structures(structures)

        return {
            "variables": [v.to_dict() for v in self._variables.values()],
            "functions": [f.to_dict() for f in self._function_signatures.values()],
            "structures": [s.to_dict() for s in self._structures.values()],
            "stats": self.get_stats(),
        }

    def _merge_variables(self, variables: list[VariableType]) -> None:
        for v in variables:
            key = v.name or f"var_{v.address}"
            if key not in self._variables or v.confidence > self._variables[key].confidence:
                self._variables[key] = v

    def _merge_functions(self, functions: list[FunctionSignature]) -> None:
        for f in functions:
            key = f.address
            if key not in self._function_signatures or f.confidence > self._function_signatures[key].confidence:
                self._function_signatures[key] = f

    def _merge_structures(self, structures: list[StructType]) -> None:
        for s in structures:
            if s.name not in self._structures or s.confidence > self._structures[s.name].confidence:
                self._structures[s.name] = s

    def define_structure(
        self,
        name: str,
        size: int,
        align: int = 1,
        confidence: float = 1.0,
    ) -> StructType:
        struct = StructType(
            name=name,
            size=size,
            align=align,
            confidence=confidence,
        )
        self._structures[name] = struct
        return struct

    def add_struct_field(
        self,
        struct_name: str,
        field: StructField,
    ) -> bool:
        struct = self._structures.get(struct_name)
        if struct is None:
            return False
        if len(struct.fields) >= self.max_struct_fields:
            return False
        struct.add_field(field)
        return True

    def define_function_signature(
        self,
        name: str,
        address: int,
        return_type: TypeInfo,
        parameters: list[TypeInfo] | None = None,
        calling_convention: str = "cdecl",
        confidence: float = 0.8,
    ) -> FunctionSignature:
        sig = FunctionSignature(
            name=name,
            address=address,
            return_type=return_type,
            parameters=parameters or [],
            calling_convention=calling_convention,
            confidence=confidence,
        )
        self._function_signatures[address] = sig
        return sig

    def define_variable(
        self,
        name: str,
        address: int | None,
        type_info: TypeInfo,
        scope: str = "local",
        confidence: float = 0.8,
    ) -> VariableType:
        var = VariableType(
            name=name,
            address=address,
            type=type_info,
            scope=scope,
            confidence=confidence,
        )
        key = name or f"var_{address}"
        self._variables[key] = var
        return var

    def get_structure(self, name: str) -> StructType | None:
        return self._structures.get(name)

    def get_function_signature(self, address: int) -> FunctionSignature | None:
        return self._function_signatures.get(address)

    def get_variable(self, name: str) -> VariableType | None:
        return self._variables.get(name)

    def get_all_structures(self) -> list[StructType]:
        return list(self._structures.values())

    def get_all_functions(self) -> list[FunctionSignature]:
        return list(self._function_signatures.values())

    def get_all_variables(self) -> list[VariableType]:
        return list(self._variables.values())

    def get_stats(self) -> dict[str, Any]:
        return {
            "structures": len(self._structures),
            "functions": len(self._function_signatures),
            "variables": len(self._variables),
            "rules": len(self.rules),
            "confidence_threshold": self.confidence_threshold,
        }

    def clear(self) -> None:
        self._structures.clear()
        self._function_signatures.clear()
        self._variables.clear()


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_type_recovery(
    max_struct_fields: int = DEFAULT_MAX_STRUCT_FIELDS,
    max_function_params: int = DEFAULT_MAX_FUNCTION_PARAMS,
    confidence_threshold: float = DEFAULT_TYPE_CONFIDENCE_THRESHOLD,
) -> TypeRecovery:
    return TypeRecovery(
        max_struct_fields=max_struct_fields,
        max_function_params=max_function_params,
        confidence_threshold=confidence_threshold,
    )


def recover_types_from_instructions(
    instructions: list[Any],
    base_address: int = 0x1000,
) -> dict[str, Any]:
    tr = create_type_recovery()
    return tr.recover_from_instructions(instructions, base_address=base_address)


__all__ = [
    "TypeInfo",
    "StructField",
    "StructType",
    "FunctionSignature",
    "VariableType",
    "TypeInferenceRule",
    "TypeRecovery",
    "StackAccessTypeRule",
    "ImmediateValueTypeRule",
    "FunctionSignatureRule",
    "PRIMITIVE_TYPES",
    "create_type_recovery",
    "recover_types_from_instructions",
    "DEFAULT_MAX_STRUCT_FIELDS",
    "DEFAULT_MAX_FUNCTION_PARAMS",
    "DEFAULT_TYPE_CONFIDENCE_THRESHOLD",
]

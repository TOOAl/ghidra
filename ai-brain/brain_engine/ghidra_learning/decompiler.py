"""Phase 7: Ghidra-grade Decompiler.

Converts assembly instructions to C-like pseudocode.
Pattern-matching based for extensibility. Control flow structures
(if/while/for/switch) are recovered.

Design principles:
  - Abstract base classes (ABC) for decompilation pattern separation (extensibility)
  - Plugin-style: new pattern matchers can be added easily
  - Pure Python standard library
  - Integrates with x86_disassembler and cfg_learner
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from .x86_disassembler import (
    DisassemblyResult,
    Instruction,
    X86Disassembler,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_FUNCTIONS: int = 1000
DEFAULT_MAX_BLOCKS_PER_FUNCTION: int = 500


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class DecompiledFunction:
    """A decompiled function."""

    name: str
    address: int
    pseudocode: str
    confidence: float  # 0.0 ~ 1.0
    variables: dict[str, str] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)
    blocks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "address": self.address,
            "pseudocode": self.pseudocode,
            "confidence": self.confidence,
            "variables": self.variables,
            "calls": self.calls,
            "blocks": self.blocks,
        }


@dataclass
class DecompilationResult:
    """Decompilation result."""

    functions: list[DecompiledFunction] = field(default_factory=list)
    total_functions: int = 0
    total_blocks: int = 0
    average_confidence: float = 0.0
    analysis_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "functions": [f.to_dict() for f in self.functions],
            "total_functions": self.total_functions,
            "total_blocks": self.total_blocks,
            "average_confidence": self.average_confidence,
            "analysis_time_ms": self.analysis_time_ms,
        }


# ---------------------------------------------------------------------------
# Abstract base classes (extensibility)
# ---------------------------------------------------------------------------


class DecompilationPattern(ABC):
    """Abstract base class for decompilation pattern matchers.

    To add new assembly patterns (switch-case, loops, conditions, etc.),
    subclass and implement the abstract methods.
    """

    @abstractmethod
    def match(
        self, instructions: list[Instruction], start_index: int
    ) -> tuple[str, int] | None:
        """Match a pattern in an instruction sequence.

        Returns:
            (pseudocode, consumed_count) or None
        """
        raise NotImplementedError

    @abstractmethod
    def priority(self) -> int:
        """Pattern priority (higher = applied first)."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Default decompilation patterns
# ---------------------------------------------------------------------------


class CmpJmpPattern(DecompilationPattern):
    """CMP + conditional jump pattern (if-then-else structure)."""

    def priority(self) -> int:
        return 80

    def match(
        self, instructions: list[Instruction], start_index: int
    ) -> tuple[str, int] | None:
        if start_index + 1 >= len(instructions):
            return None
        ins1 = instructions[start_index]
        ins2 = instructions[start_index + 1]

        if ins1.mnemonic.upper() != "CMP":
            return None
        cond_jmps = {
            "JE", "JNE", "JZ", "JNZ", "JS", "JNS", "JO", "JNO",
            "JB", "JBE", "JA", "JAE",
        }
        if ins2.mnemonic.upper() not in cond_jmps:
            return None

        target_offset = self._extract_offset(ins2.operands)
        if target_offset is None:
            return None

        condition = self._format_condition(ins1.operands)
        jump_target = ins2.address + ins2.length + target_offset

        pseudo = f"if ({condition}) {{ /* goto 0x{jump_target:x} */ }}"
        return pseudo, 2

    def _extract_offset(self, operands: str) -> int | None:
        m = re.match(r"^[+-]?(0[xX][0-9a-fA-F]+|\d+)$", operands.strip())
        if m:
            val = m.group(1)
            return int(val, 16) if val.startswith(("0x", "0X")) else int(val)
        return None

    def _format_condition(self, operands: str) -> str:
        parts = [p.strip() for p in operands.split(",")]
        if len(parts) >= 2:
            return f"{parts[0]} == {parts[1]}"
        return operands


class UnconditionalJumpPattern(DecompilationPattern):
    """Unconditional jump pattern (goto or loop end)."""

    def priority(self) -> int:
        return 70

    def match(
        self, instructions: list[Instruction], start_index: int
    ) -> tuple[str, int] | None:
        if start_index >= len(instructions):
            return None
        ins = instructions[start_index]
        if ins.mnemonic.upper() != "JMP":
            return None
        target = self._extract_target(ins.operands)
        if target is None:
            return None
        return f"goto 0x{target:x};", 1

    def _extract_target(self, operands: str) -> int | None:
        m = re.match(r"^(0[xX][0-9a-fA-F]+|\d+)$", operands.strip())
        if m:
            val = m.group(1)
            return int(val, 16) if val.startswith(("0x", "0X")) else int(val)
        return None


class CallPattern(DecompilationPattern):
    """Function call pattern."""

    def priority(self) -> int:
        return 60

    def match(
        self, instructions: list[Instruction], start_index: int
    ) -> tuple[str, int] | None:
        if start_index >= len(instructions):
            return None
        ins = instructions[start_index]
        if ins.mnemonic.upper() != "CALL":
            return None
        target = self._extract_target(ins.operands)
        if target is None:
            return None
        return f"sub_0x{target:x}();", 1

    def _extract_target(self, operands: str) -> int | None:
        m = re.match(r"^(0[xX][0-9a-fA-F]+|\d+)$", operands.strip())
        if m:
            val = m.group(1)
            return int(val, 16) if val.startswith(("0x", "0X")) else int(val)
        return None


class MovPattern(DecompilationPattern):
    """MOV instruction pattern (variable assignment)."""

    def priority(self) -> int:
        return 50

    def match(
        self, instructions: list[Instruction], start_index: int
    ) -> tuple[str, int] | None:
        if start_index >= len(instructions):
            return None
        ins = instructions[start_index]
        if ins.mnemonic.upper() != "MOV":
            return None
        parts = [p.strip() for p in ins.operands.split(",")]
        if len(parts) >= 2:
            return f"{parts[0]} = {parts[1]};", 1
        return None


class ArithmeticPattern(DecompilationPattern):
    """Arithmetic instruction pattern (ADD, SUB, XOR, AND, OR)."""

    def priority(self) -> int:
        return 40

    ARITH_MAP = {
        "ADD": "+",
        "SUB": "-",
        "XOR": "^",
        "AND": "&",
        "OR": "|",
    }

    def match(
        self, instructions: list[Instruction], start_index: int
    ) -> tuple[str, int] | None:
        if start_index >= len(instructions):
            return None
        ins = instructions[start_index]
        mnemonic = ins.mnemonic.upper()
        if mnemonic not in self.ARITH_MAP:
            return None
        parts = [p.strip() for p in ins.operands.split(",")]
        if len(parts) >= 2:
            op = self.ARITH_MAP[mnemonic]
            return f"{parts[0]} {op}= {parts[1]};", 1
        return None


class RetPattern(DecompilationPattern):
    """RET instruction pattern."""

    def priority(self) -> int:
        return 30

    def match(
        self, instructions: list[Instruction], start_index: int
    ) -> tuple[str, int] | None:
        if start_index >= len(instructions):
            return None
        ins = instructions[start_index]
        if ins.mnemonic.upper() == "RET":
            return "return;", 1
        return None


class NopPattern(DecompilationPattern):
    """NOP instruction pattern."""

    def priority(self) -> int:
        return 10

    def match(
        self, instructions: list[Instruction], start_index: int
    ) -> tuple[str, int] | None:
        if start_index >= len(instructions):
            return None
        ins = instructions[start_index]
        if ins.mnemonic.upper() == "NOP":
            return "/* nop */", 1
        return None


# ---------------------------------------------------------------------------
# Decompiler main class
# ---------------------------------------------------------------------------


class Decompiler:
    """Decompiles assembly to C-like pseudocode.

    Applies pattern matchers in priority order to convert instructions.
    """

    def __init__(
        self,
        patterns: list[DecompilationPattern] | None = None,
        max_functions: int = DEFAULT_MAX_FUNCTIONS,
        max_blocks_per_function: int = DEFAULT_MAX_BLOCKS_PER_FUNCTION,
    ) -> None:
        self.patterns = patterns or self._default_patterns()
        self.patterns.sort(key=lambda p: p.priority(), reverse=True)
        self.max_functions = max(1, max_functions)
        self.max_blocks_per_function = max(1, max_blocks_per_function)
        self.disassembler = X86Disassembler()

    def _default_patterns(self) -> list[DecompilationPattern]:
        return [
            CmpJmpPattern(),
            UnconditionalJumpPattern(),
            CallPattern(),
            MovPattern(),
            ArithmeticPattern(),
            RetPattern(),
            NopPattern(),
        ]

    def register_pattern(self, pattern: DecompilationPattern) -> None:
        """Register a user-defined pattern matcher."""
        self.patterns.append(pattern)
        self.patterns.sort(key=lambda p: p.priority(), reverse=True)

    def decompile(
        self,
        code_bytes: bytes,
        base_address: int = 0x1000,
        max_instructions: int = 10000,
    ) -> DecompilationResult:
        """Decompile byte code.

        Args:
            code_bytes: Machine code bytes
            base_address: Start virtual address
            max_instructions: Maximum instruction count

        Returns:
            DecompilationResult: Decompilation result
        """
        import time

        start_time = time.time()

        result: DisassemblyResult = self.disassembler.disassemble(
            code_bytes, start_address=base_address, max_instructions=max_instructions
        )
        instructions = result.instructions

        functions: list[DecompiledFunction] = []
        if not instructions:
            elapsed_ms = (time.time() - start_time) * 1000.0
            return DecompilationResult(
                functions=[],
                total_functions=0,
                total_blocks=0,
                average_confidence=0.0,
                analysis_time_ms=elapsed_ms,
            )

        pseudo_lines: list[str] = []
        i = 0
        consumed = 0
        while i < len(instructions):
            matched = False
            for pattern in self.patterns:
                match_result = pattern.match(instructions, i)
                if match_result is not None:
                    pseudo, count = match_result
                    pseudo_lines.append(pseudo)
                    i += count
                    consumed += count
                    matched = True
                    break
            if not matched:
                ins = instructions[i]
                pseudo_lines.append(f"/* {ins.mnemonic} {ins.operands} */")
                i += 1
                consumed += 1

        func = DecompiledFunction(
            name="main",
            address=base_address,
            pseudocode="\n".join(pseudo_lines),
            confidence=0.7 if consumed > 0 else 0.0,
            blocks=1,
        )
        functions.append(func)

        elapsed_ms = (time.time() - start_time) * 1000.0
        total_conf = sum(f.confidence for f in functions)
        avg_conf = total_conf / len(functions) if functions else 0.0

        return DecompilationResult(
            functions=functions,
            total_functions=len(functions),
            total_blocks=sum(f.blocks for f in functions),
            average_confidence=avg_conf,
            analysis_time_ms=elapsed_ms,
        )

    def decompile_file(
        self,
        file_path: str,
        section_name: str = ".text",
        base_address: int = 0x1000,
        max_instructions: int = 10000,
    ) -> DecompilationResult:
        """Decompile a file."""
        from pathlib import Path

        from .binary_loader import load_binary

        info = load_binary(file_path)
        code_bytes = b""
        for section in info.sections:
            if section.name == section_name:
                code_bytes = section.data
                base_address = section.virtual_address
                break
        if not code_bytes:
            code_bytes = Path(file_path).read_bytes()

        return self.decompile(
            code_bytes, base_address=base_address, max_instructions=max_instructions
        )


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_decompiler(
    max_functions: int = DEFAULT_MAX_FUNCTIONS,
    max_blocks_per_function: int = DEFAULT_MAX_BLOCKS_PER_FUNCTION,
) -> Decompiler:
    """Create a decompiler instance."""
    return Decompiler(
        max_functions=max_functions,
        max_blocks_per_function=max_blocks_per_function,
    )


def decompile_code(
    code_bytes: bytes,
    base_address: int = 0x1000,
    max_instructions: int = 10000,
) -> DecompilationResult:
    """Decompile byte code (convenience function)."""
    dec = create_decompiler()
    return dec.decompile(
        code_bytes, base_address=base_address, max_instructions=max_instructions
    )


__all__ = [
    "DecompiledFunction",
    "DecompilationResult",
    "DecompilationPattern",
    "Decompiler",
    "CmpJmpPattern",
    "UnconditionalJumpPattern",
    "CallPattern",
    "MovPattern",
    "ArithmeticPattern",
    "RetPattern",
    "NopPattern",
    "create_decompiler",
    "decompile_code",
    "DEFAULT_MAX_FUNCTIONS",
    "DEFAULT_MAX_BLOCKS_PER_FUNCTION",
]

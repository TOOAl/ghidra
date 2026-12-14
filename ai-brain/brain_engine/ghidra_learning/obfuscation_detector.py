"""P4: 난독화 패턴 탐지 모듈 (Obfuscation Detector).

Control Flow Flattening, 오퍼랜드 난독화, 데드 코드 삽입,
문자열 암호화 패턴 등을 탐지하고 난독화 점수를 산출한다.

순수 Python 표준 라이브러리만 사용한다.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .x86_disassembler import (
    DisassemblyResult,
    Instruction,
    X86Disassembler,
)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

DEFAULT_OBFUSCATION_THRESHOLD: float = 0.5
DEFAULT_FLATTENING_DISPATCHER_MIN_TARGETS: int = 5
DEFAULT_DEAD_CODE_MIN_INSTRUCTIONS: int = 3

# 부작용이 없는 명령어 니모닉 (데드 코드 후보)
NO_EFFECT_MNEMONICS: frozenset[str] = frozenset(
    {
        "NOP",
        "XCHG",  # xchg eax, eax 등
        "LEA",  # 레지스터 자기 자신 참조 시
    }
)

# 즉시값 오퍼랜드 패턴 (PUSH imm 등)
IMMEDIATE_PATTERN = re.compile(r"^(0[xX][0-9a-fA-F]+|\d+)$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class ObfuscationPattern:
    """탐지된 난독화 패턴."""

    pattern_type: str  # "control_flow_flattening", "operand_obfuscation", "dead_code", "string_encryption"
    description: str
    confidence: float  # 0.0 ~ 1.0
    address: int | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObfuscationResult:
    """난독화 탐지 결과."""

    is_obfuscated: bool
    obfuscation_score: float  # 0.0 ~ 1.0
    confidence: float  # 0.0 ~ 1.0
    patterns: list[ObfuscationPattern] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    analysis_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_obfuscated": self.is_obfuscated,
            "obfuscation_score": self.obfuscation_score,
            "confidence": self.confidence,
            "patterns": [
                {
                    "type": p.pattern_type,
                    "description": p.description,
                    "confidence": p.confidence,
                    "address": p.address,
                    "evidence": p.evidence,
                }
                for p in self.patterns
            ],
            "details": self.details,
            "analysis_time_ms": self.analysis_time_ms,
        }


# ---------------------------------------------------------------------------
# 난독화 탐지기
# ---------------------------------------------------------------------------


class ObfuscationDetector:
    """이진 코드의 난독화 패턴을 탐지한다.

    Args:
        threshold: 난독화 판정 임계값 (0.0 ~ 1.0)
        flattening_min_targets: 디스패처 최소 분기 대상 수
        dead_code_min_instructions: 데드 코드 최소 명령어 수
    """

    def __init__(
        self,
        threshold: float = DEFAULT_OBFUSCATION_THRESHOLD,
        flattening_min_targets: int = DEFAULT_FLATTENING_DISPATCHER_MIN_TARGETS,
        dead_code_min_instructions: int = DEFAULT_DEAD_CODE_MIN_INSTRUCTIONS,
    ) -> None:
        self.threshold = max(0.0, min(1.0, threshold))
        self.flattening_min_targets = max(1, flattening_min_targets)
        self.dead_code_min_instructions = max(1, dead_code_min_instructions)
        self.disassembler = X86Disassembler()

    # ------------------------------------------------------------------
    # 공개 API: 바이트 분석
    # ------------------------------------------------------------------

    def analyze(
        self,
        code_bytes: bytes,
        base_address: int = 0x1000,
        max_instructions: int = 10000,
    ) -> ObfuscationResult:
        """바이트 코드를 분석하여 난독화 패턴을 탐지한다.

        Args:
            code_bytes: 분석할 기계 코드 바이트
            base_address: 코드 시작 가상 주소
            max_instructions: 최대 디스어셈블 명령어 수

        Returns:
            ObfuscationResult: 탐지 결과
        """
        start_time = time.time()

        # 디스어셈블
        result: DisassemblyResult = self.disassembler.disassemble(
            code_bytes, start_address=base_address, max_instructions=max_instructions
        )
        instructions = result.instructions

        if not instructions:
            elapsed_ms = (time.time() - start_time) * 1000.0
            return ObfuscationResult(
                is_obfuscated=False,
                obfuscation_score=0.0,
                confidence=0.0,
                details={"reason": "no_instructions_disassembled"},
                analysis_time_ms=elapsed_ms,
            )

        patterns: list[ObfuscationPattern] = []

        # 1. Control Flow Flattening 탐지
        flattening = self._detect_control_flow_flattening(instructions)
        if flattening:
            patterns.append(flattening)

        # 2. 오퍼랜드 난독화 탐지
        operand = self._detect_operand_obfuscation(instructions)
        if operand:
            patterns.append(operand)

        # 3. 데드 코드 삽입 탐지
        dead_code = self._detect_dead_code(instructions)
        if dead_code:
            patterns.append(dead_code)

        # 4. 문자열 암호화 패턴 탐지
        string_enc = self._detect_string_encryption(instructions)
        if string_enc:
            patterns.append(string_enc)

        # 점수 계산
        score, confidence = self._compute_score(patterns, len(instructions))

        elapsed_ms = (time.time() - start_time) * 1000.0

        return ObfuscationResult(
            is_obfuscated=score >= self.threshold,
            obfuscation_score=score,
            confidence=confidence,
            patterns=patterns,
            details={
                "total_instructions": len(instructions),
                "base_address": base_address,
                "pattern_count": len(patterns),
            },
            analysis_time_ms=elapsed_ms,
        )

    def analyze_file(
        self,
        file_path: Path | str,
        section_name: str = ".text",
        base_address: int = 0x1000,
        max_instructions: int = 10000,
    ) -> ObfuscationResult:
        """파일을 분석하여 난독화 패턴을 탐지한다.

        Args:
            file_path: 이진 파일 경로
            section_name: 분석할 섹션 이름 (.text 등)
            base_address: 코드 시작 가상 주소
            max_instructions: 최대 디스어셈블 명령어 수

        Returns:
            ObfuscationResult: 탐지 결과
        """
        from .binary_loader import load_binary

        info = load_binary(file_path)

        # 지정된 섹션 찾기
        code_bytes = b""
        for section in info.sections:
            if section.name == section_name:
                code_bytes = section.data
                base_address = section.virtual_address
                break

        if not code_bytes:
            # 섹션을 찾지 못하면 전체 바이트 사용 (fallback)
            path = Path(file_path)
            code_bytes = path.read_bytes()

        return self.analyze(
            code_bytes, base_address=base_address, max_instructions=max_instructions
        )

    # ------------------------------------------------------------------
    # 내부: 개별 패턴 탐지
    # ------------------------------------------------------------------

    def _detect_control_flow_flattening(
        self, instructions: list[Instruction]
    ) -> ObfuscationPattern | None:
        """Control Flow Flattening 패턴을 탐지한다.

        디스패처 패턴: 하나의 기본 블록이 많은 다른 주소로 분기하며,
        상태 변수에 따라 다음 블록이 결정되는 형태.
        """
        # 분기 명령어 수집
        branch_instructions = [
            ins
            for ins in instructions
            if ins.mnemonic.upper()
            in {"JMP", "JE", "JNE", "JZ", "JNZ", "JS", "JNS", "JO", "JNO", "CALL", "RET"}
        ]

        if len(branch_instructions) < self.flattening_min_targets:
            return None

        # 분기 대상 주소 수집
        dispatcher_candidates: dict[int, set[int]] = {}  # source address -> set of targets

        for ins in branch_instructions:
            # 오퍼랜드에서 대상 주소 추출 (즉시값 또는 상대 주소)
            target = self._extract_branch_target(ins, instructions)
            if target is not None:
                dispatcher_candidates.setdefault(ins.address, set()).add(target)

        # 다중 타겟을 가진 소스 찾기 (디스패처 후보)
        dispatcher_sources = {
            addr: tgts
            for addr, tgts in dispatcher_candidates.items()
            if len(tgts) >= self.flattening_min_targets
        }

        if not dispatcher_sources:
            return None

        # 최대 디스패처 선택
        best_addr = max(dispatcher_sources, key=lambda a: len(dispatcher_sources[a]))
        best_targets = dispatcher_sources[best_addr]

        # 신뢰도: 분기 대상 수가 많을수록 높음
        confidence = min(
            0.95,
            0.4 + 0.1 * len(best_targets) + 0.1 * len(branch_instructions) / 100.0,
        )

        return ObfuscationPattern(
            pattern_type="control_flow_flattening",
            description=(
                f"Control Flow Flattening 후보: 주소 {best_addr:#x}에서 "
                f"{len(best_targets)}개 분기 대상 ({sorted(best_targets)[:5]}...)"
            ),
            confidence=confidence,
            address=best_addr,
            evidence={
                "dispatcher_address": best_addr,
                "target_count": len(best_targets),
                "targets": sorted(best_targets),
                "total_branch_instructions": len(branch_instructions),
            },
        )

    def _extract_branch_target(
        self,
        ins: Instruction,
        all_instructions: list[Instruction],
    ) -> int | None:
        """분기 명령어의 대상 주소를 추출한다."""
        operand = ins.operands.upper()

        # 즉시값 주소: JMP 0x401000
        imm_match = re.match(r"^(0[Xx][0-9A-Fa-f]+|\d+)$", operand)
        if imm_match:
            val_str = imm_match.group(1)
            val = int(val_str, 16) if val_str.startswith(("0x", "0X")) else int(val_str)
            return val

        # 상대 주소: JE +0x100 또는 JE -0x50
        rel_match = re.match(r"^([+-])(0[Xx][0-9A-Fa-f]+|\d+)$", operand)
        if rel_match:
            sign = 1 if rel_match.group(1) == "+" else -1
            val_str = rel_match.group(2)
            val = int(val_str, 16) if val_str.startswith(("0x", "0X")) else int(val_str)
            return ins.address + ins.length + (sign * val)

        return None

    def _detect_operand_obfuscation(
        self, instructions: list[Instruction]
    ) -> ObfuscationPattern | None:
        """오퍼랜드 난독화 패턴을 탐지한다.

        XOR/ADD/SUB 연산으로 즉시값이 가려진 패턴:
        예) xor eax, 0xDEADBEEF / xor eax, 0xDEADBEEF (쌍으로 나타나면 원상복구)
        """
        xor_pairs = 0
        add_sub_pairs = 0
        immediate_obfuscations = 0

        for i, ins in enumerate(instructions):
            mnemonic = ins.mnemonic.upper()
            if mnemonic in {"XOR", "ADD", "SUB"}:
                # 두 번째 오퍼랜드가 즉시값인지 확인
                operands = ins.operands.split(",")
                if len(operands) >= 2:
                    second = operands[1].strip()
                    if re.match(r"^(0[Xx][0-9A-Fa-f]+|\d+)$", second):
                        immediate_obfuscations += 1
                        # 같은 명령어가 곧이어 반복되는지 확인 (쌍)
                        if i + 1 < len(instructions):
                            next_ins = instructions[i + 1]
                            if next_ins.mnemonic.upper() == mnemonic and next_ins.operands == ins.operands:
                                if mnemonic == "XOR":
                                    xor_pairs += 1
                                else:
                                    add_sub_pairs += 1

        if immediate_obfuscations == 0:
            return None

        total_pairs = xor_pairs + add_sub_pairs
        confidence = min(0.9, 0.3 + 0.1 * immediate_obfuscations + 0.2 * total_pairs)

        return ObfuscationPattern(
            pattern_type="operand_obfuscation",
            description=(
                f"오퍼랜드 난독화: 즉시값 연산 {immediate_obfuscations}개, "
                f"쌍 연산(XOR/ADD/SUB) {total_pairs}개"
            ),
            confidence=confidence,
            address=instructions[0].address if instructions else None,
            evidence={
                "immediate_operations": immediate_obfuscations,
                "xor_pairs": xor_pairs,
                "add_sub_pairs": add_sub_pairs,
                "total_pairs": total_pairs,
            },
        )

    def _detect_dead_code(
        self, instructions: list[Instruction]
    ) -> ObfuscationPattern | None:
        """데드 코드 삽입 패턴을 탐지한다.

        부작용이 없는 명령어(NOP, xchg eax, eax 등)가 연속으로 나타나는 패턴.
        """
        dead_sequences: list[list[Instruction]] = []
        current_sequence: list[Instruction] = []

        for ins in instructions:
            mnemonic = ins.mnemonic.upper()
            if mnemonic in NO_EFFECT_MNEMONICS:
                current_sequence.append(ins)
            else:
                if len(current_sequence) >= self.dead_code_min_instructions:
                    dead_sequences.append(list(current_sequence))
                current_sequence = []

        if current_sequence and len(current_sequence) >= self.dead_code_min_instructions:
            dead_sequences.append(current_sequence)

        if not dead_sequences:
            return None

        total_dead = sum(len(seq) for seq in dead_sequences)
        confidence = min(0.85, 0.3 + 0.1 * len(dead_sequences) + 0.05 * total_dead)

        return ObfuscationPattern(
            pattern_type="dead_code",
            description=(
                f"데드 코드 삽입: {len(dead_sequences)}개 시퀀스, "
                f"{total_dead}개 부작용 없는 명령어"
            ),
            confidence=confidence,
            address=dead_sequences[0][0].address if dead_sequences else None,
            evidence={
                "sequence_count": len(dead_sequences),
                "total_dead_instructions": total_dead,
                "sequences": [
                    {
                        "start_address": seq[0].address,
                        "count": len(seq),
                        "mnemonics": [ins.mnemonic for ins in seq],
                    }
                    for seq in dead_sequences[:5]
                ],
            },
        )

    def _detect_string_encryption(
        self, instructions: list[Instruction]
    ) -> ObfuscationPattern | None:
        """문자열 암호화 패턴을 탐지한다.

        스택에 즉시값을 연속으로 푸시하는 패턴 (문자열 바이트 단위 푸시).
        """
        push_sequences: list[list[Instruction]] = []
        current_sequence: list[Instruction] = []

        for ins in instructions:
            if ins.mnemonic.upper() == "PUSH" and IMMEDIATE_PATTERN.match(ins.operands):
                current_sequence.append(ins)
            else:
                if len(current_sequence) >= 2:
                    push_sequences.append(list(current_sequence))
                current_sequence = []

        if current_sequence and len(current_sequence) >= 2:
            push_sequences.append(current_sequence)

        if not push_sequences:
            return None

        total_pushes = sum(len(seq) for seq in push_sequences)
        confidence = min(0.8, 0.3 + 0.1 * len(push_sequences) + 0.05 * total_pushes)

        return ObfuscationPattern(
            pattern_type="string_encryption",
            description=(
                f"문자열 암호화 후보: 즉시값 푸시 {len(push_sequences)}개 시퀀스, "
                f"{total_pushes}개 PUSH 명령어"
            ),
            confidence=confidence,
            address=push_sequences[0][0].address if push_sequences else None,
            evidence={
                "sequence_count": len(push_sequences),
                "total_push_instructions": total_pushes,
            },
        )

    # ------------------------------------------------------------------
    # 내부: 점수 계산
    # ------------------------------------------------------------------

    def _compute_score(
        self,
        patterns: list[ObfuscationPattern],
        total_instructions: int,
    ) -> tuple[float, float]:
        """패턴들로부터 난독화 점수와 신뢰도를 계산한다.

        Returns:
            (score, confidence): 각 0.0 ~ 1.0
        """
        if not patterns:
            return 0.0, 0.0

        # 가중 평균: 각 패턴의 신뢰도를 가중치로 사용
        weights = {
            "control_flow_flattening": 0.4,
            "operand_obfuscation": 0.3,
            "dead_code": 0.2,
            "string_encryption": 0.1,
        }

        total_weight = 0.0
        weighted_sum = 0.0
        max_confidence = 0.0

        for p in patterns:
            w = weights.get(p.pattern_type, 0.2)
            total_weight += w
            weighted_sum += p.confidence * w
            max_confidence = max(max_confidence, p.confidence)

        score = weighted_sum / total_weight if total_weight > 0 else 0.0
        confidence = min(0.95, max_confidence + 0.05 * len(patterns))

        return score, confidence


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_obfuscation_detector(
    threshold: float = DEFAULT_OBFUSCATION_THRESHOLD,
    flattening_min_targets: int = DEFAULT_FLATTENING_DISPATCHER_MIN_TARGETS,
    dead_code_min_instructions: int = DEFAULT_DEAD_CODE_MIN_INSTRUCTIONS,
) -> ObfuscationDetector:
    """난독화 탐지기를 생성한다.

    Args:
        threshold: 난독화 판정 임계값
        flattening_min_targets: 디스패처 최소 분기 대상 수
        dead_code_min_instructions: 데드 코드 최소 명령어 수

    Returns:
        ObfuscationDetector: 생성된 탐지기
    """
    return ObfuscationDetector(
        threshold=threshold,
        flattening_min_targets=flattening_min_targets,
        dead_code_min_instructions=dead_code_min_instructions,
    )


def analyze_obfuscation(
    code_bytes: bytes,
    base_address: int = 0x1000,
    max_instructions: int = 10000,
    threshold: float = DEFAULT_OBFUSCATION_THRESHOLD,
) -> ObfuscationResult:
    """바이트 코드의 난독화를 분석한다 (편의 함수).

    Args:
        code_bytes: 분석할 기계 코드 바이트
        base_address: 코드 시작 가상 주소
        max_instructions: 최대 디스어셈블 명령어 수
        threshold: 난독화 판정 임계값

    Returns:
        ObfuscationResult: 탐지 결과
    """
    detector = create_obfuscation_detector(threshold=threshold)
    return detector.analyze(code_bytes, base_address=base_address, max_instructions=max_instructions)


def analyze_file_obfuscation(
    file_path: Path | str,
    section_name: str = ".text",
    base_address: int = 0x1000,
    max_instructions: int = 10000,
    threshold: float = DEFAULT_OBFUSCATION_THRESHOLD,
) -> ObfuscationResult:
    """파일의 난독화를 분석한다 (편의 함수).

    Args:
        file_path: 이진 파일 경로
        section_name: 분석할 섹션 이름
        base_address: 코드 시작 가상 주소
        max_instructions: 최대 디스어셈블 명령어 수
        threshold: 난독화 판정 임계값

    Returns:
        ObfuscationResult: 탐지 결과
    """
    detector = create_obfuscation_detector(threshold=threshold)
    return detector.analyze_file(
        file_path,
        section_name=section_name,
        base_address=base_address,
        max_instructions=max_instructions,
    )


__all__ = [
    "ObfuscationDetector",
    "ObfuscationPattern",
    "ObfuscationResult",
    "create_obfuscation_detector",
    "analyze_obfuscation",
    "analyze_file_obfuscation",
    "DEFAULT_OBFUSCATION_THRESHOLD",
    "DEFAULT_FLATTENING_DISPATCHER_MIN_TARGETS",
    "DEFAULT_DEAD_CODE_MIN_INSTRUCTIONS",
]

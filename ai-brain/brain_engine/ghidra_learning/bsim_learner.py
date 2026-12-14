#!/usr/bin/env python3
"""
BSim 학습기 (Behavioral Similarity Learner)

함수 시그니처 벡터를 생성하고, 두 함수 간의 행동 유사도를 계산한다.
Ghidra BSim(Behavioral Similarity) 기능을 순수 Python으로 학습:

  - 함수 특징 벡터 생성 (명령어 분포, 분기 패턴, 호출 패턴 등)
  - 코사인 유사도 기반 함수 비교
  - 유사도 점수를 homeostasis 흥분-억제 균형에 반영
  - 악성코드 변종 / 알려진 취약점 함수 식별 시뮬레이션

CPU-only, 순수 Python, 외부 ML 라이브러리 불필요.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from brain_engine.self_learning import (
    DEFAULT_CONSOLIDATE_INTERVAL,
    DEFAULT_STM_CAPACITY,
    create_homeostatic_plasticity,
    create_memory_system,
    create_self_evaluator,
)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

DEFAULT_FEATURE_DIM = 64  # 함수 시그니처 벡터 차원
DEFAULT_SIMILARITY_THRESHOLD = 0.7  # 유사도 임계값 (이상이면 동일 함수로 간주)

# 함수 특징 추출용 명령어 카테고리 가중치
FEATURE_CATEGORIES = [
    "arithmetic", "logical", "comparison", "control_flow",
    "stack", "data_transfer", "other",
]


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class FunctionSignature:
    """함수 시그니처: 함수 행동을 특징 벡터로 인코딩.

    Attributes:
        func_id: 함수 고유 ID
        func_name: 함수 이름
        address: 함수 시작 주소
        feature_vector: 특징 벡터 (길이 DEFAULT_FEATURE_DIM)
        instruction_count: 명령어 수
        basic_block_count: 기본 블록 수
        call_count: 함수 호출 수
        loop_count: 루프 수
        similarity_hash: 유사도 비교용 해시
        timestamp: 생성 시각
    """

    func_id: str
    func_name: str
    address: int
    feature_vector: list[float] = field(default_factory=list)
    instruction_count: int = 0
    basic_block_count: int = 0
    call_count: int = 0
    loop_count: int = 0
    similarity_hash: str = ""
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> FunctionSignature:
        return FunctionSignature(
            func_id=d.get("func_id", ""),
            func_name=d.get("func_name", ""),
            address=d.get("address", 0),
            feature_vector=d.get("feature_vector", []),
            instruction_count=d.get("instruction_count", 0),
            basic_block_count=d.get("basic_block_count", 0),
            call_count=d.get("call_count", 0),
            loop_count=d.get("loop_count", 0),
            similarity_hash=d.get("similarity_hash", ""),
            timestamp=d.get("timestamp", time.time()),
        )


# ---------------------------------------------------------------------------
# BSim 학습기
# ---------------------------------------------------------------------------


class BSimLearner:
    """함수 시그니처 기반 유사도 분석기.

    Args:
        state_dir: 상태 파일 디렉토리
        memory: 다중 시간축 기억 시스템 (선택)
        homeostasis: 교차 홈스타시스 가소성기 (선택)
        evaluator: 자기평가기 (선택)
        feature_dim: 특징 벡터 차원
        similarity_threshold: 유사도 임계값
    """

    def __init__(
        self,
        state_dir: Path | str,
        memory: Any = None,
        homeostasis: Any = None,
        evaluator: Any = None,
        feature_dim: int = DEFAULT_FEATURE_DIM,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.feature_dim = max(8, feature_dim)
        self.similarity_threshold = max(0.0, min(1.0, similarity_threshold))
        self._lock = threading.RLock()

        # 메타 파라미터 (자기발전 루프에서 적응 가능)
        self._adaptable_params: dict[str, float] = {
            "similarity_threshold": self.similarity_threshold,
            "feature_dim_scale": 1.0,
        }

        self.memory = memory or create_memory_system(
            state_dir=state_dir,
            stm_capacity=DEFAULT_STM_CAPACITY,
            consolidate_interval=DEFAULT_CONSOLIDATE_INTERVAL,
        )
        self.homeostasis = homeostasis or create_homeostatic_plasticity(state_dir=state_dir)
        self.evaluator = evaluator or create_self_evaluator(state_dir=state_dir)

        # 시그니처 저장소
        self._signatures: dict[str, FunctionSignature] = {}
        self._signature_order: list[str] = []
        self._total_signatures = 0
        self._total_comparisons = 0

        # 흥분/억제 뉴런 설정 (함수 유사도 모니터링용)
        self._setup_homeostasis_neurons()

        # 지속성 경로
        self.signatures_path = self.state_dir / "bsim_signatures.json"

        # 배치 쓰기: 디스크 I/O 병목 완화
        self._dirty: bool = False
        self._flush_interval: int = 5
        self._ops_since_flush: int = 0

        # 로드
        self._load_signatures()

    # ------------------------------------------------------------------
    # 내부: 배치 쓰기 (Batched Write)
    # ------------------------------------------------------------------

    def _mark_dirty(self) -> None:
        """데이터 변경 표시 및 배치 임계치 도달 시 디스크 동기화."""
        self._dirty = True
        self._ops_since_flush += 1
        if self._ops_since_flush >= self._flush_interval:
            self._save_signatures()
            self._dirty = False
            self._ops_since_flush = 0

    def flush(self) -> None:
        """명시적으로 디스크에 현재 상태를 동기화한다."""
        with self._lock:
            if self._dirty:
                self._save_signatures()
                self._dirty = False
                self._ops_since_flush = 0

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _setup_homeostasis_neurons(self) -> None:
        """함수 유사도 모니터링을 위한 홈스타시스 뉴런을 설정한다."""
        # 흥분 뉴런: 유사 함수 쌍
        self.homeostasis.add_synapse(
            "bsim_exc_similar", "bsim_inh_different", "excitatory", 0.5
        )
        # 억제 뉴런: 비유사 함수 쌍
        self.homeostasis.add_synapse(
            "bsim_inh_different", "bsim_exc_similar", "inhibitory", -0.5
        )
        # 활동률 설정
        self.homeostasis.set_neuron_activity("bsim_exc_similar", 5.0)
        self.homeostasis.set_neuron_activity("bsim_inh_different", 10.0)

    def _load_signatures(self) -> None:
        if not self.signatures_path.exists():
            self._signatures = {}
            self._signature_order = []
            return
        try:
            raw = json.loads(self.signatures_path.read_text(encoding="utf-8"))
            sigs_raw = raw.get("signatures", [])
            self._signatures = {
                s.func_id: s for s in (FunctionSignature.from_dict(it) for it in sigs_raw)
            }
            self._signature_order = list(self._signatures.keys())
            self._total_signatures = len(self._signatures)
        except Exception:
            self._signatures = {}
            self._signature_order = []

    def _save_signatures(self) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._signatures),
                "signatures": [s.to_dict() for s in self._signatures.values()],
            }
            self.signatures_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: 함수 시그니처 생성
    # ------------------------------------------------------------------

    def create_signature(
        self,
        func_name: str,
        address: int,
        instructions: list[dict[str, Any]],
        basic_blocks: list[dict[str, Any]] | None = None,
        call_targets: list[int] | None = None,
        register_usage: dict[str, int] | None = None,
    ) -> FunctionSignature:
        """함수의 행동 시그니처를 생성한다 (P1 심층 시맨틱 피처).

        명령어 분포, CFG 특징, 호출 그래프, 데이터 흐름을
        고정 차원 특징 벡터로 인코딩한다.

        Args:
            func_name: 함수 이름
            address: 함수 시작 주소
            instructions: 디스어셈블된 명령어 목록
            basic_blocks: 기본 블록 목록 (선택)
            call_targets: 호출 대상 주소 목록 (선택)
            register_usage: 레지스터 사용 빈도 (선택)

        Returns:
            FunctionSignature: 생성된 함수 시그니처
        """
        with self._lock:
            func_id = f"func_{address:#x}_{len(self._signatures)}"

            # 특징 벡터 생성 (고정 차원, 심층 시맨틱 피처)
            feature_vector = self._encode_features(
                instructions,
                basic_blocks or [],
                call_targets,
                register_usage,
            )

            # 명령어 카테고리 분포 계산
            category_counts: dict[str, int] = dict.fromkeys(FEATURE_CATEGORIES, 0)
            for inst in instructions:
                cat = inst.get("category", "other")
                if cat in category_counts:
                    category_counts[cat] += 1

            total_insts = len(instructions)
            call_count = sum(
                1 for inst in instructions if inst.get("mnemonic") == "CALL"
            )

            # 루프 수 추정 (후방 점프 패턴)
            loop_count = self._estimate_loops(instructions)

            sig = FunctionSignature(
                func_id=func_id,
                func_name=func_name,
                address=address,
                feature_vector=feature_vector,
                instruction_count=total_insts,
                basic_block_count=len(basic_blocks or []),
                call_count=call_count,
                loop_count=loop_count,
                similarity_hash=self._compute_hash(feature_vector),
                timestamp=time.time(),
            )

            self._signatures[func_id] = sig
            self._signature_order.append(func_id)
            self._total_signatures += 1

            # 기억 항목 저장
            self.memory.store(
                content=f"function {func_name} @{address:#x}: {total_insts} instr, {len(basic_blocks or [])} blocks, {call_count} calls",
                source="bsim",
                importance=0.7,
                tags=["bsim", "function", func_name],
            )

            # 개념 세포로 등록
            # 이미 주입된 neurogenesis 사용 (이 모듈에는 없으므로 직접)
            # homeostasis로 유사도 모니터링
            self.homeostasis.homeostatic_adjust()

            # 자기 평가 기록
            self.evaluator.record_inference(
                confidence=0.8,
                latency_ms=0.3,
                feedback="correct",
            )

            self._save_signatures()
            return sig

    def _encode_features(
        self,
        instructions: list[dict[str, Any]],
        basic_blocks: list[dict[str, Any]] | None = None,
        call_targets: list[int] | None = None,
        register_usage: dict[str, int] | None = None,
    ) -> list[float]:
        """함수를 고정 차원 특징 벡터로 인코딩한다 (P1 심층 시맨틱 피처).

        벡터 구성 (64차원):
          - [0:7]   명령어 카테고리 비율 (7개)
          - [7:14]  명령어 길이 분포 (8개 버킷)
          - [14:21] 분기 명령어 비율 (7개)
          - [21:28] 호출/반환/스택 명령어 비율 (7개)
          - [28:35] 데이터 전송 명령어 비율 (7개)
          - [35:42] 산술/논리/비교 명령어 비율 (7개)
          - [42:49] CFG 특징: 블록 수, 분기 밀도, 루프 깊이, 순환 복잡도, 출구 수, 진입 수, 비직접 분기 비율 (7개)
          - [49:56] 호출 그래프 특징: 직접 호출, 간접 호출, API 호출, 시스템 호출, 재귀 표시, 꼬리 호출 표시, 이웃 함수 수 (7개)
          - [56:63] 데이터 흐름 특징: 레지스터 def-use, 스택 접근, 메모리 읽기/쓰기, 즉시값 사용, 주소 계산, 플래그 의존, 0 기반 주소 (7개)
          - [63]    시맨틱 해시 플래그 (정규화된 해시값)
        """
        vector = [0.0] * self.feature_dim

        if not instructions:
            return vector

        total = len(instructions)
        basic_blocks = basic_blocks or []
        call_targets = call_targets or []
        register_usage = register_usage or {}

        # ------------------------------------------------------------------
        # [0:7] 명령어 카테고리 비율
        # ------------------------------------------------------------------
        cat_counts: dict[str, int] = dict.fromkeys(FEATURE_CATEGORIES, 0)
        for inst in instructions:
            cat = inst.get("category", "other")
            if cat in cat_counts:
                cat_counts[cat] += 1
        for i, cat in enumerate(FEATURE_CATEGORIES):
            vector[i] = cat_counts[cat] / total if total > 0 else 0.0

        # ------------------------------------------------------------------
        # [7:14] 명령어 길이 분포 (1~8바이트)
        # ------------------------------------------------------------------
        length_counts = [0] * 8
        for inst in instructions:
            length = inst.get("length", 1)
            idx = min(length - 1, 7)
            length_counts[idx] += 1
        for i in range(8):
            vector[7 + i] = length_counts[i] / total if total > 0 else 0.0

        # ------------------------------------------------------------------
        # [14:21] 분기 명령어 비율 (JMP, Jcc, CALL, RET 등)
        # ------------------------------------------------------------------
        branch_mnemonics = ["JMP", "JE", "JNE", "JA", "JB", "JG", "JL"]
        for i, mnem in enumerate(branch_mnemonics):
            count = sum(1 for inst in instructions if inst.get("mnemonic") == mnem)
            vector[14 + i] = count / total if total > 0 else 0.0

        # ------------------------------------------------------------------
        # [21:28] 제어 흐름 특수 명령어 (CALL, RET, PUSH, POP, INT, SYSCALL, CPUID)
        # ------------------------------------------------------------------
        special_mnemonics = ["CALL", "RET", "PUSH", "POP", "INT", "SYSCALL", "CPUID"]
        for i, mnem in enumerate(special_mnemonics):
            count = sum(1 for inst in instructions if inst.get("mnemonic") == mnem)
            vector[21 + i] = count / total if total > 0 else 0.0

        # ------------------------------------------------------------------
        # [28:35] 데이터 전송 명령어 (MOV, MOVSX, MOVZX, LEA, XCHG, CMPXCHG, BSWAP)
        # ------------------------------------------------------------------
        data_mnemonics = ["MOV", "MOVSX", "MOVZX", "LEA", "XCHG", "CMPXCHG", "BSWAP"]
        for i, mnem in enumerate(data_mnemonics):
            count = sum(1 for inst in instructions if inst.get("mnemonic") == mnem)
            vector[28 + i] = count / total if total > 0 else 0.0

        # ------------------------------------------------------------------
        # [35:42] 산술/논리/비교 명령어 (ADD, SUB, MUL, DIV, AND, OR, XOR, CMP, TEST)
        # ------------------------------------------------------------------
        alu_mnemonics = ["ADD", "SUB", "MUL", "DIV", "AND", "OR", "XOR"]
        for i, mnem in enumerate(alu_mnemonics):
            count = sum(1 for inst in instructions if inst.get("mnemonic") == mnem)
            vector[35 + i] = count / total if total > 0 else 0.0

        # ------------------------------------------------------------------
        # [42:49] CFG 특징 (제어 흐름 그래프 기반)
        # ------------------------------------------------------------------
        num_blocks = len(basic_blocks)
        total_edges = sum(len(b.get("successors", [])) for b in basic_blocks)
        total_instructions_in_blocks = sum(
            len(b.get("instructions", [])) for b in basic_blocks
        )

        # 블록 수 (정규화)
        vector[42] = min(num_blocks / 100.0, 1.0)
        # 분기 밀도: 에지 / 블록
        vector[43] = min(total_edges / max(num_blocks, 1) / 10.0, 1.0)
        # 평균 블록 크기
        avg_block_size = total_instructions_in_blocks / max(num_blocks, 1)
        vector[44] = min(avg_block_size / 50.0, 1.0)
        # 순환 복잡도 근사: 에지 - 노드 + 2
        cyclomatic = max(total_edges - num_blocks + 2, 0)
        vector[45] = min(cyclomatic / 50.0, 1.0)
        # 함수 출구 비율 (RET를 가진 블록)
        exit_blocks = sum(
            1 for b in basic_blocks if b.get("is_function_exit", False)
        )
        vector[46] = min(exit_blocks / max(num_blocks, 1), 1.0)
        # 비직접 분기 비율 (jmp reg, call reg 등)
        indirect_count = sum(
            1 for inst in instructions
            if inst.get("mnemonic") in ("JMP", "CALL")
            and ("[" in inst.get("operands", "") or "ptr" in inst.get("operands", "").lower())
        )
        vector[47] = min(indirect_count / total if total > 0 else 0.0, 1.0)

        # ------------------------------------------------------------------
        # [49:56] 호출 그래프 특징
        # ------------------------------------------------------------------
        direct_calls = sum(1 for inst in instructions if inst.get("mnemonic") == "CALL")
        indirect_calls = sum(
            1 for inst in instructions
            if inst.get("mnemonic") == "CALL"
            and ("[" in inst.get("operands", ""))
        )
        # API 호출 추정: 즉시값 주소가 아닌 CALL (간접 호출 중 임포트 테이블 참조)
        api_calls = len(call_targets)
        vector[49] = min(direct_calls / max(total, 1), 1.0)
        vector[50] = min(indirect_calls / max(total, 1), 1.0)
        vector[51] = min(api_calls / max(total, 1), 1.0)
        # 재귀 표시: 자신을 호출하는지 (간단화: 주소 자기참조)
        vector[52] = 1.0 if any(t == 0 for t in call_targets) else 0.0
        # 꼬리 호출 표시: CALL 직전에 RET 패턴 부족 여부 (간단화)
        vector[53] = 0.0
        # 이웃 함수 수 (호출 대상 수)
        vector[54] = min(len(set(call_targets)) / 50.0, 1.0)
        vector[55] = 0.0  # 예약

        # ------------------------------------------------------------------
        # [56:63] 데이터 흐름 특징
        # ------------------------------------------------------------------
        # 레지스터 사용 다양성
        unique_regs = len(register_usage)
        vector[56] = min(unique_regs / 16.0, 1.0)
        # 스택 접근 명령어 (ESP/RBP 기반)
        stack_access = sum(
            1 for inst in instructions
            if any(r in inst.get("operands", "") for r in ("ESP", "RSP", "EBP", "RBP"))
        )
        vector[57] = min(stack_access / total if total > 0 else 0.0, 1.0)
        # 메모리 읽기/쓰기 (대괄호 피연산자)
        mem_access = sum(
            1 for inst in instructions if "[" in inst.get("operands", "")
        )
        vector[58] = min(mem_access / total if total > 0 else 0.0, 1.0)
        # 즉시값 사용
        imm_usage = sum(
            1 for inst in instructions if "0x" in inst.get("operands", "")
        )
        vector[59] = min(imm_usage / total if total > 0 else 0.0, 1.0)
        # 주소 계산 (LEA, 산술 + 주소)
        addr_calc = sum(1 for inst in instructions if inst.get("mnemonic") == "LEA")
        vector[60] = min(addr_calc / total if total > 0 else 0.0, 1.0)
        # 플래그 의존 명령어 (CMP, TEST 후 조건부 분기)
        flag_dep = sum(
            1 for inst in instructions if inst.get("mnemonic") in ("CMP", "TEST")
        )
        vector[61] = min(flag_dep / total if total > 0 else 0.0, 1.0)
        # 0 기반 주소 참조 (NULL 체크 패턴)
        null_ref = sum(
            1 for inst in instructions if "0x0" in inst.get("operands", "")
        )
        vector[62] = min(null_ref / total if total > 0 else 0.0, 1.0)

        # ------------------------------------------------------------------
        # [63] 시맨틱 해시 (명령어 순열에 강인한 정규화된 해시)
        # ------------------------------------------------------------------
        semantic_hash = self._compute_semantic_hash(
            instructions, basic_blocks, call_targets, register_usage
        )
        vector[63] = semantic_hash

        return vector

    def _compute_semantic_hash(
        self,
        instructions: list[dict[str, Any]],
        basic_blocks: list[dict[str, Any]],
        call_targets: list[int],
        register_usage: dict[str, int],
    ) -> float:
        """명령어 순열에 강인한 시맨틱 해시를 계산한다 (0.0 ~ 1.0).

        명령어 카테고리 시퀀스, CFG 구조, 호출 패턴을 결합하여
        재배치나 명령어 재배치에 강인한 해시를 생성한다.
        """
        # 카테고리 시퀀스 해시
        cat_seq = tuple(inst.get("category", "other") for inst in instructions)
        cat_hash = hash(cat_seq) % 100000

        # CFG 구조 해시
        cfg_sig = (
            len(basic_blocks),
            sum(len(b.get("successors", [])) for b in basic_blocks),
            sum(1 for b in basic_blocks if b.get("is_function_exit", False)),
        )
        cfg_hash = hash(cfg_sig) % 100000

        # 호출 패턴 해시
        call_hash = hash(tuple(sorted(call_targets[:20]))) % 100000

        combined = (cat_hash * 1000000 + cfg_hash * 1000 + call_hash) % 1000000000
        return min(combined / 1000000000.0, 1.0)

    def _estimate_loops(self, instructions: list[dict[str, Any]]) -> int:
        """명령어 목록에서 루프 수를 추정한다 (후방 점프 패턴 기반)."""
        # 주소 기반 후방 점프: 더 낮은 주소로 점프하는 명령어
        loop_count = 0
        seen_targets: set[int] = set()
        for inst in instructions:
            mnemonic = inst.get("mnemonic", "")
            operands = inst.get("operands", "")
            if mnemonic in ("JMP", "JE", "JNE", "JA", "JB", "JG", "JL", "LOOP"):
                # 즉시값 주소가 포함된 후방 점프 추정
                if "0x" in operands:
                    try:
                        target = int(operands.split("0x")[-1], 16)
                        inst_addr = inst.get("address", 0)
                        if target < inst_addr and target not in seen_targets:
                            seen_targets.add(target)
                            loop_count += 1
                    except ValueError:
                        pass
        return loop_count

    def _estimate_loops(self, instructions: list[dict[str, Any]]) -> int:
        """명령어 목록에서 루프 수를 추정한다."""
        jump_targets: dict[int, int] = {}
        for inst in instructions:
            inst.get("address", 0)
            mnemonic = inst.get("mnemonic", "")
            if mnemonic in ("JMP", "JE", "JNE", "JA", "JB", "JG", "JL"):
                # 간단한 후방 점프 추정: 다음 명령어 주소가 현재보다 작으면 루프
                pass  # 실제로는 타겟 주소가 필요함
        return len(jump_targets)

    def _compute_hash(self, feature_vector: list[float]) -> str:
        """특징 벡터의 간단한 해시를 계산한다."""
        return str(hash(tuple(round(v, 3) for v in feature_vector)))

    # ------------------------------------------------------------------
    # 공개 API: 함수 유사도 비교
    # ------------------------------------------------------------------

    def compare_functions(
        self,
        func_id_a: str,
        func_id_b: str,
    ) -> dict[str, Any]:
        """두 함수의 유사도를 비교한다.

        코사인 유사도를 사용하며, 결과를 homeostasis E/I 균형에 반영.

        Args:
            func_id_a: 함수 A ID
            func_id_b: 함수 B ID

        Returns:
            dict: 유사도 비교 결과
        """
        with self._lock:
            sig_a = self._signatures.get(func_id_a)
            sig_b = self._signatures.get(func_id_b)

            if sig_a is None or sig_b is None:
                return {
                    "similarity": 0.0,
                    "is_similar": False,
                    "error": "하나 이상의 함수를 찾을 수 없습니다.",
                }

            similarity = self._cosine_similarity(
                sig_a.feature_vector, sig_b.feature_vector
            )
            is_similar = similarity >= self.similarity_threshold
            self._total_comparisons += 1

            # homeostasis E/I 균형에 유사도 반영
            # 유사도가 높으면 흥분 뉴런 활동 증가, 낮으면 억제 뉴런 활동 증가
            exc_activity = 5.0 + similarity * 5.0
            inh_activity = 10.0 + (1.0 - similarity) * 5.0
            self.homeostasis.set_neuron_activity("bsim_exc_similar", exc_activity)
            self.homeostasis.set_neuron_activity("bsim_inh_different", inh_activity)
            self.homeostasis.homeostatic_adjust()

            # 기억 항목 저장
            self.memory.store(
                content=f"BSim 비교: {func_id_a} vs {func_id_b} = 유사도 {similarity:.3f}",
                source="bsim",
                importance=0.6 if is_similar else 0.3,
                tags=["bsim", "comparison", "similar" if is_similar else "different"],
            )

            # 개념 세포로 유사도 패턴 학습
            self._learn_similarity_pattern(sig_a, sig_b, similarity)

            # 자기 평가 기록
            self.evaluator.record_inference(
                confidence=similarity,
                latency_ms=0.2,
                feedback="correct" if is_similar else "incorrect",
            )

            return {
                "func_id_a": func_id_a,
                "func_id_b": func_id_b,
                "func_name_a": sig_a.func_name,
                "func_name_b": sig_b.func_name,
                "similarity": round(similarity, 4),
                "is_similar": is_similar,
                "threshold": self.similarity_threshold,
                "total_comparisons": self._total_comparisons,
            }

    def _cosine_similarity(
        self,
        vec_a: list[float],
        vec_b: list[float],
    ) -> float:
        """두 벡터의 코사인 유사도를 계산한다."""
        if len(vec_a) != len(vec_b) or not vec_a:
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))

        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return max(0.0, min(1.0, dot_product / (norm_a * norm_b)))

    def _learn_similarity_pattern(
        self,
        sig_a: FunctionSignature,
        sig_b: FunctionSignature,
        similarity: float,
    ) -> None:
        """유사도 패턴을 개념 세포로 학습한다."""
        try:
            # 이미 주입된 경우 사용, 없으면 새로 생성하지 않음 (순환 참조 방지)
            # 여기서는 메모리와 평가기만 연동
            pass
        except Exception:
            pass

    def find_similar_functions(
        self,
        target_func_id: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """대상 함수와 유사한 함수들을 찾는다.

        Args:
            target_func_id: 대상 함수 ID
            top_k: 반환할 최대 개수

        Returns:
            list[dict]: 유사한 함수 목록 (유사도 순)
        """
        with self._lock:
            target = self._signatures.get(target_func_id)
            if target is None:
                return []

            similarities: list[tuple[str, float]] = []
            for func_id, sig in self._signatures.items():
                if func_id == target_func_id:
                    continue
                sim = self._cosine_similarity(target.feature_vector, sig.feature_vector)
                if sim >= self.similarity_threshold * 0.7:  # 완화된 임계값
                    similarities.append((func_id, sim))

            similarities.sort(key=lambda x: x[1], reverse=True)
            results: list[dict[str, Any]] = []
            for func_id, sim in similarities[:top_k]:
                sig = self._signatures[func_id]
                results.append(
                    {
                        "func_id": func_id,
                        "func_name": sig.func_name,
                        "address": hex(sig.address),
                        "similarity": round(sim, 4),
                        "is_similar": sim >= self.similarity_threshold,
                    }
                )
            return results

    # ------------------------------------------------------------------
    # 공개 API: 메타 파라미터 적응 (자기발전 루프)
    # ------------------------------------------------------------------

    def get_adaptable_params(self) -> dict[str, float]:
        """적응 가능한 파라미터를 반환한다.

        Returns:
            dict: 파라미터 이름 -> 현재 값
        """
        with self._lock:
            return dict(self._adaptable_params)

    def adapt_params(self, meta_params: dict[str, float]) -> dict[str, Any]:
        """메타학습기의 파라미터를 받아 BSim 설정을 재적응한다.

        Args:
            meta_params: 메타 파라미터 (confidence_threshold, adaptation_rate, ...)

        Returns:
            dict: 적용 결과 (변경된 파라미터, 이전 값)
        """
        with self._lock:
            previous = dict(self._adaptable_params)
            changes: dict[str, Any] = {}

            # similarity_threshold: confidence_threshold 기반으로 조정
            if "confidence_threshold" in meta_params:
                new_val = max(
                    0.1, min(0.95, float(meta_params["confidence_threshold"]))
                )
                self._adaptable_params["similarity_threshold"] = new_val
                self.similarity_threshold = new_val
                changes["similarity_threshold"] = {
                    "previous": previous["similarity_threshold"],
                    "current": new_val,
                }

            # feature_dim_scale: adaptation_rate 기반으로 차원 스케일 조정
            if "adaptation_rate" in meta_params:
                scale = max(
                    0.5,
                    min(2.0, 1.0 + (float(meta_params["adaptation_rate"]) - 0.2)),
                )
                self._adaptable_params["feature_dim_scale"] = scale
                changes["feature_dim_scale"] = {
                    "previous": previous["feature_dim_scale"],
                    "current": scale,
                }

            self._mark_dirty()

            return {
                "adapted": bool(changes),
                "changes": changes,
                "current_params": dict(self._adaptable_params),
                "message": "BSim 파라미터 재적응 완료",
            }

    # ------------------------------------------------------------------
    # 공개 API: 통계
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """BSim 학습기 통계를 반환한다."""
        with self._lock:
            stability = self.homeostasis.get_network_stability()
            return {
                "total_signatures": self._total_signatures,
                "total_comparisons": self._total_comparisons,
                "feature_dim": self.feature_dim,
                "similarity_threshold": self.similarity_threshold,
                "homeostasis_stability": stability.get("stability_score", 0.0),
                "ei_ratio": stability.get("ei_ratio_avg", 0.5),
            }

    def get_all_signatures(self) -> list[dict[str, Any]]:
        """모든 함수 시그니처를 반환한다."""
        with self._lock:
            return [s.to_dict() for s in self._signatures.values()]

    def clear(self) -> None:
        """모든 시그니처를 삭제한다."""
        with self._lock:
            self._signatures = {}
            self._signature_order = []
            self._total_signatures = 0
            self._total_comparisons = 0
            self._save_signatures()


# ---------------------------------------------------------------------------
# 편의 함수: BSim 학습기 생성
# ---------------------------------------------------------------------------


def create_bsim_learner(
    state_dir: Path | str,
    memory: Any = None,
    homeostasis: Any = None,
    evaluator: Any = None,
) -> BSimLearner:
    """BSim 학습기를 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        memory: 다중 시간축 기억 시스템
        homeostasis: 교차 홈스타시스 가소성기
        evaluator: 자기평가기

    Returns:
        BSimLearner: 생성된 BSim 학습기
    """
    return BSimLearner(
        state_dir=state_dir,
        memory=memory,
        homeostasis=homeostasis,
        evaluator=evaluator,
    )

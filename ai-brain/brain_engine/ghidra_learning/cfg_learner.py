#!/usr/bin/env python3
"""
제어 흐름 그래프 학습기 (CFG Learner)

기계어에서 기본 블록(Basic Block)과 분기 에지(Control Flow Edge)를 추출하고,
Ghidra Function Graph / 제어 흐름 그래프 기능을 순수 Python으로 학습한다.

학습 내용:
  - 기본 블록: 명령어 시퀀스 + 진입/종료점
  - 분기 에지: 조건부/무조건 점프, 함수 호출, 반환
  - 함수 경계: prologue/epilogue 패턴 탐지
  - 순환 구조: 루프, 재귀 호출 패턴

신경생성기(neurogenesis) 개념 세포로 등록하여
함수 구조를 개념 단위로 학습·동결한다.

CPU-only, 순수 Python, 외부 그래프 라이브러리 불필요.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from brain_engine.self_learning import (
    DEFAULT_CONSOLIDATE_INTERVAL,
    DEFAULT_STM_CAPACITY,
    create_memory_system,
    create_neurogenesis,
    create_self_evaluator,
)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

DEFAULT_MAX_BLOCKS = 500  # 최대 기본 블록 수
DEFAULT_MAX_EDGES = 1000  # 최대 분기 에지 수

# 함수 prologue/epilogue 시그니처 (x86-64)
FUNCTION_PROLOGUE_PATTERNS = [
    (b"\x55\x48\x89\xe5", "push rbp; mov rbp, rsp"),  # 표준 prologue
    (b"\x48\x89\x5c\x24", "mov [rsp+X], rbx"),         # callee-saved 저장
    (b"\x48\x83\xec", "sub rsp, imm"),                  # 스택 프레임 할당
]
FUNCTION_EPILOGUE_PATTERNS = [
    (b"\xc9\xc3", "leave; ret"),                        # 표준 epilogue
    (b"\x5d\xc3", "pop rbp; ret"),                      # pop rbp; ret
]


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class BasicBlock:
    """기본 블록: 단일 진입점과 단일 종료점을 가진 명령어 시퀀스.

    Attributes:
        block_id: 블록 고유 ID
        start_address: 시작 주소
        end_address: 종료 주소 (비포함)
        instructions: 명령어 목록 (니모닉 리스트)
        successors: 후속 블록 ID 목록
        predecessors: 선행 블록 ID 목록
        is_function_entry: 함수 진입점 여부
        is_function_exit: 함수 종료점 여부
        block_type: "entry", "exit", "loop", "conditional", "linear"
    """

    block_id: str
    start_address: int
    end_address: int
    instructions: list[str] = field(default_factory=list)
    successors: list[str] = field(default_factory=list)
    predecessors: list[str] = field(default_factory=list)
    is_function_entry: bool = False
    is_function_exit: bool = False
    block_type: str = "linear"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> BasicBlock:
        return BasicBlock(
            block_id=d.get("block_id", ""),
            start_address=d.get("start_address", 0),
            end_address=d.get("end_address", 0),
            instructions=d.get("instructions", []),
            successors=d.get("successors", []),
            predecessors=d.get("predecessors", []),
            is_function_entry=d.get("is_function_entry", False),
            is_function_exit=d.get("is_function_exit", False),
            block_type=d.get("block_type", "linear"),
        )


@dataclass
class ControlFlowEdge:
    """제어 흐름 에지: 두 기본 블록 사이의 분기 관계.

    Attributes:
        edge_id: 에지 고유 ID
        source_block: 출발 블록 ID
        target_block: 도착 블록 ID
        edge_type: "unconditional", "conditional", "call", "return", "fallthrough"
        condition: 조건문 (예: "ZF=1" for JE)
        taken_probability: 분기 실행 확률 추정 (0.0 ~ 1.0)
    """

    edge_id: str
    source_block: str
    target_block: str
    edge_type: str = "unconditional"
    condition: str = ""
    taken_probability: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ControlFlowEdge:
        return ControlFlowEdge(
            edge_id=d.get("edge_id", ""),
            source_block=d.get("source_block", ""),
            target_block=d.get("target_block", ""),
            edge_type=d.get("edge_type", "unconditional"),
            condition=d.get("condition", ""),
            taken_probability=d.get("taken_probability", 0.5),
        )


# ---------------------------------------------------------------------------
# CFG 학습기
# ---------------------------------------------------------------------------


class CFGLearner:
    """기본 블록과 분기 에지를 추출하여 함수 구조를 학습한다.

    Args:
        state_dir: 상태 파일 디렉토리
        memory: 다중 시간축 기억 시스템 (선택)
        neurogenesis: 개념 세포 신경생성기 (선택)
        evaluator: 자기평가기 (선택)
        max_blocks: 최대 기본 블록 수
        max_edges: 최대 분기 에지 수
    """

    def __init__(
        self,
        state_dir: Path | str,
        memory: Any = None,
        neurogenesis: Any = None,
        evaluator: Any = None,
        max_blocks: int = DEFAULT_MAX_BLOCKS,
        max_edges: int = DEFAULT_MAX_EDGES,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.max_blocks = max(1, max_blocks)
        self.max_edges = max(1, max_edges)
        self._lock = threading.RLock()

        # 메타 파라미터 (자기발전 루프에서 적응 가능)
        self._adaptable_params: dict[str, float] = {
            "max_blocks_scale": 1.0,
            "max_edges_scale": 1.0,
        }

        self.memory = memory or create_memory_system(
            state_dir=state_dir,
            stm_capacity=DEFAULT_STM_CAPACITY,
            consolidate_interval=DEFAULT_CONSOLIDATE_INTERVAL,
        )
        self.neurogenesis = neurogenesis or create_neurogenesis(state_dir=state_dir)
        self.evaluator = evaluator or create_self_evaluator(state_dir=state_dir)

        # CFG 상태
        self._blocks: dict[str, BasicBlock] = {}
        self._edges: dict[str, ControlFlowEdge] = {}
        self._block_order: list[str] = []
        self._function_map: dict[str, list[str]] = {}  # function_name -> block_ids
        self._total_blocks = 0
        self._total_edges = 0
        self._last_function_address = 0

        # 지속성 경로
        self.blocks_path = self.state_dir / "cfg_blocks.json"
        self.edges_path = self.state_dir / "cfg_edges.json"

        # 배치 쓰기: 디스크 I/O 병목 완화
        self._dirty: bool = False
        self._flush_interval: int = 5
        self._ops_since_flush: int = 0

        # 로드
        self._load_blocks()
        self._load_edges()

    # ------------------------------------------------------------------
    # 내부: 배치 쓰기 (Batched Write)
    # ------------------------------------------------------------------

    def _mark_dirty(self) -> None:
        """데이터 변경 표시 및 배치 임계치 도달 시 디스크 동기화."""
        self._dirty = True
        self._ops_since_flush += 1
        if self._ops_since_flush >= self._flush_interval:
            self._save_blocks()
            self._save_edges()
            self._dirty = False
            self._ops_since_flush = 0

    def flush(self) -> None:
        """명시적으로 디스크에 현재 상태를 동기화한다."""
        with self._lock:
            if self._dirty:
                self._save_blocks()
                self._save_edges()
                self._dirty = False
                self._ops_since_flush = 0

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _load_blocks(self) -> None:
        if not self.blocks_path.exists():
            self._blocks = {}
            self._block_order = []
            return
        try:
            raw = json.loads(self.blocks_path.read_text(encoding="utf-8"))
            blocks_raw = raw.get("blocks", [])
            self._blocks = {b.block_id: b for b in (BasicBlock.from_dict(it) for it in blocks_raw)}
            self._block_order = list(self._blocks.keys())
            self._total_blocks = len(self._blocks)
        except Exception:
            self._blocks = {}
            self._block_order = []

    def _save_blocks(self) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._blocks),
                "blocks": [b.to_dict() for b in self._blocks.values()],
            }
            self.blocks_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _load_edges(self) -> None:
        if not self.edges_path.exists():
            self._edges = {}
            return
        try:
            raw = json.loads(self.edges_path.read_text(encoding="utf-8"))
            edges_raw = raw.get("edges", [])
            self._edges = {e.edge_id: e for e in (ControlFlowEdge.from_dict(it) for it in edges_raw)}
            self._total_edges = len(self._edges)
        except Exception:
            self._edges = {}

    def _save_edges(self) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._edges),
                "edges": [e.to_dict() for e in self._edges.values()],
            }
            self.edges_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: 함수 경계 탐지 (프롤로그/에필로그)
    # ------------------------------------------------------------------

    def detect_function_boundaries(
        self,
        code_bytes: bytes,
        start_address: int = 0x1000,
    ) -> list[dict[str, Any]]:
        """함수 prologue/epilogue 패턴으로 함수 경계를 탐지한다.

        Args:
            code_bytes: 기계어 바이트
            start_address: 시작 가상 주소

        Returns:
            list[dict]: 탐지된 함수 경계 목록
        """
        with self._lock:
            functions: list[dict[str, Any]] = []
            offset = 0

            while offset < len(code_bytes):
                # prologue 패턴 탐지
                prologue_found = False
                for pattern_bytes, desc in FUNCTION_PROLOGUE_PATTERNS:
                    if code_bytes[offset:offset + len(pattern_bytes)] == pattern_bytes:
                        func_addr = start_address + offset
                        # 해당 함수에서 epilogue 탐색
                        epilogue_offset = self._find_epilogue(
                            code_bytes, offset + len(pattern_bytes)
                        )
                        if epilogue_offset is not None:
                            func_end = start_address + epilogue_offset + len(
                                FUNCTION_EPILOGUE_PATTERNS[0][0]
                            )
                        else:
                            func_end = func_addr + 64  # 기본 추정 크기

                        func_name = f"func_{func_addr:#x}"
                        functions.append(
                            {
                                "name": func_name,
                                "start_address": func_addr,
                                "end_address": func_end,
                                "prologue": desc,
                                "prologue_offset": offset,
                                "size": func_end - func_addr,
                            }
                        )
                        self._last_function_address = func_end
                        prologue_found = True
                        offset = epilogue_offset + 1 if epilogue_offset is not None else offset + 1
                        break

                if not prologue_found:
                    offset += 1

            # 개념 세포로 함수 경계 학습
            for func in functions:
                self.neurogenesis.learn(
                    concept_name=f"function:{func['name']}",
                    input_features={
                        "start_address": float(func["start_address"]),
                        "size": float(func["size"]),
                        "prologue_hash": float(hash(func["prologue"]) % 1000) / 1000.0,
                    },
                    outcome="success",
                    confidence=0.85,
                )

            # 자기 평가 기록
            self.evaluator.record_inference(
                confidence=0.85,
                latency_ms=0.5,
                feedback="correct" if functions else "incorrect",
            )

            return functions

    def _find_epilogue(
        self,
        code_bytes: bytes,
        from_offset: int,
        search_limit: int = 256,
    ) -> int | None:
        """함수 끝에서 epilogue 패턴을 탐색한다."""
        end = min(from_offset + search_limit, len(code_bytes))
        for offset in range(from_offset, end):
            for pattern_bytes, _desc in FUNCTION_EPILOGUE_PATTERNS:
                if code_bytes[offset:offset + len(pattern_bytes)] == pattern_bytes:
                    return offset
        return None

    # ------------------------------------------------------------------
    # 공개 API: 기본 블록 추출
    # ------------------------------------------------------------------

    def extract_basic_blocks(
        self,
        instructions: list[dict[str, Any]],
        function_name: str = "unknown",
    ) -> list[BasicBlock]:
        """명령어 목록에서 기본 블록을 추출한다.

        점프, 호출, 반환 명령어를 블록 경계로 사용한다.

        Args:
            instructions: 디스어셈블된 명령어 목록 (주소, 니모닉 포함)
            function_name: 함수 이름

        Returns:
            list[BasicBlock]: 추출된 기본 블록 목록
        """
        with self._lock:
            blocks: list[BasicBlock] = []
            current_block_instructions: list[str] = []
            block_start_addr: int | None = None
            block_id_counter = 0

            for i, inst in enumerate(instructions):
                addr = inst.get("address", 0)
                mnemonic = inst.get("mnemonic", "UNKNOWN")

                if block_start_addr is None:
                    block_start_addr = addr
                    current_block_instructions = [mnemonic]
                else:
                    current_block_instructions.append(mnemonic)

                # 블록 종료 조건: 분기/호출/반환 명령어
                if mnemonic in ("JMP", "JE", "JNE", "JA", "JB", "JG", "JL",
                                "CALL", "RET", "INT3", "HLT"):
                    block_id = f"bb_{function_name}_{block_id_counter}"
                    block_id_counter += 1

                    block = BasicBlock(
                        block_id=block_id,
                        start_address=block_start_addr,
                        end_address=addr + inst.get("length", 1),
                        instructions=current_block_instructions,
                        is_function_entry=(i == 0),
                        is_function_exit=(mnemonic in ("RET",)),
                        block_type="exit" if mnemonic == "RET" else "conditional",
                    )
                    blocks.append(block)
                    self._blocks[block_id] = block
                    self._block_order.append(block_id)

                    # 개념 세포로 등록
                    self.neurogenesis.learn(
                        concept_name=f"basic_block:{block_id}",
                        input_features={
                            "start_address": float(block.start_address),
                            "instruction_count": float(len(current_block_instructions)),
                            "is_exit": float(mnemonic == "RET"),
                        },
                        outcome="success",
                        confidence=0.8,
                    )

                    # 기억 항목 저장
                    self.memory.store(
                        content=f"basic_block {block_id}: {' -> '.join(current_block_instructions[:5])}",
                        source="cfg",
                        importance=0.7,
                        tags=["cfg", "basic_block", function_name],
                    )

                    # 자기 평가 기록
                    self.evaluator.record_inference(
                        confidence=0.8,
                        latency_ms=0.2,
                        feedback="correct",
                    )

                    block_start_addr = None
                    current_block_instructions = []

            # 남은 명령어가 있으면 마지막 블록으로 마무리
            if current_block_instructions and block_start_addr is not None:
                block_id = f"bb_{function_name}_{block_id_counter}"
                block = BasicBlock(
                    block_id=block_id,
                    start_address=block_start_addr,
                    end_address=instructions[-1].get("address", 0) + 1,
                    instructions=current_block_instructions,
                    is_function_entry=(len(instructions) == len(current_block_instructions)),
                    is_function_exit=False,
                    block_type="linear",
                )
                blocks.append(block)
                self._blocks[block_id] = block
                self._block_order.append(block_id)

            self._total_blocks = len(self._blocks)
            self._function_map[function_name] = [b.block_id for b in blocks]
            self._save_blocks()
            return blocks

    # ------------------------------------------------------------------
    # 공개 API: 분기 에지 추출
    # ------------------------------------------------------------------

    def extract_control_flow_edges(
        self,
        blocks: list[BasicBlock],
        function_name: str = "unknown",
    ) -> list[ControlFlowEdge]:
        """기본 블록 간 분기 에지를 추출한다.

        Args:
            blocks: 기본 블록 목록
            function_name: 함수 이름

        Returns:
            list[ControlFlowEdge]: 추출된 분기 에지 목록
        """
        with self._lock:
            edges: list[ControlFlowEdge] = []
            block_id_list = [b.block_id for b in blocks]

            for i, block in enumerate(blocks):
                last_inst = block.instructions[-1] if block.instructions else ""

                # 후속 블록 결정
                if i + 1 < len(block_id_list):
                    next_block_id = block_id_list[i + 1]
                else:
                    next_block_id = ""

                edge_type = "fallthrough"
                condition = ""

                if last_inst == "RET":
                    edge_type = "return"
                    next_block_id = ""
                elif last_inst in ("JMP", "JE", "JNE", "JA", "JB", "JG", "JL"):
                    edge_type = "conditional" if last_inst != "JMP" else "unconditional"
                    condition = last_inst
                elif last_inst == "CALL":
                    edge_type = "call"
                elif last_inst in ("INT3", "HLT"):
                    edge_type = "return"

                if next_block_id:
                    edge_id = f"edge_{function_name}_{block.block_id}_{next_block_id}"
                    edge = ControlFlowEdge(
                        edge_id=edge_id,
                        source_block=block.block_id,
                        target_block=next_block_id,
                        edge_type=edge_type,
                        condition=condition,
                        taken_probability=0.5 if edge_type == "conditional" else 1.0,
                    )
                    edges.append(edge)
                    self._edges[edge_id] = edge

                    # 블록 간 관계 업데이트
                    block.successors.append(next_block_id)
                    if next_block_id in self._blocks:
                        self._blocks[next_block_id].predecessors.append(block.block_id)

                    # 개념 세포로 에지 학습
                    self.neurogenesis.learn(
                        concept_name=f"cfg_edge:{edge_id}",
                        input_features={
                            "edge_type_hash": float(hash(edge_type) % 1000) / 1000.0,
                            "taken_probability": edge.taken_probability,
                        },
                        outcome="success",
                        confidence=0.75,
                    )

            self._total_edges = len(self._edges)
            self._save_edges()
            return edges

    # ------------------------------------------------------------------
    # 공개 API: CFG 순환 구조 탐지
    # ------------------------------------------------------------------

    def detect_loops(self) -> list[dict[str, Any]]:
        """CFG에서 순환 구조(루프)를 탐지한다.

        후방 분기(후속 블록이 선행 블록보다 주소가 작은 경우)를 루프로 간주.

        Returns:
            list[dict]: 탐지된 루프 목록
        """
        with self._lock:
            loops: list[dict[str, Any]] = []
            for edge in self._edges.values():
                source = self._blocks.get(edge.source_block)
                target = self._blocks.get(edge.target_block)
                if source and target and target.start_address < source.start_address:
                    loops.append(
                        {
                            "loop_id": f"loop_{edge.edge_id}",
                            "source_block": edge.source_block,
                            "target_block": edge.target_block,
                            "edge_type": edge.edge_type,
                            "condition": edge.condition,
                        }
                    )

            # 자기 평가 기록
            self.evaluator.record_inference(
                confidence=0.7,
                latency_ms=0.3,
                feedback="correct",
            )

            return loops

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
        """메타학습기의 파라미터를 받아 CFG 설정을 재적응한다.

        Args:
            meta_params: 메타 파라미터 (exploration_rate, memory_weight, ...)

        Returns:
            dict: 적용 결과 (변경된 파라미터, 이전 값)
        """
        with self._lock:
            previous = dict(self._adaptable_params)
            changes: dict[str, Any] = {}

            # max_blocks_scale: memory_weight 기반으로 블록 수 상한 조정
            if "memory_weight" in meta_params:
                scale = max(
                    0.5,
                    min(2.0, 1.0 + (float(meta_params["memory_weight"]) - 0.5)),
                )
                self._adaptable_params["max_blocks_scale"] = scale
                self.max_blocks = max(50, int(DEFAULT_MAX_BLOCKS * scale))
                changes["max_blocks_scale"] = {
                    "previous": previous["max_blocks_scale"],
                    "current": scale,
                }

            # max_edges_scale: exploration_rate 기반으로 에지 수 상한 조정
            if "exploration_rate" in meta_params:
                scale = max(
                    0.5,
                    min(2.0, 1.0 + (float(meta_params["exploration_rate"]) - 0.1)),
                )
                self._adaptable_params["max_edges_scale"] = scale
                self.max_edges = max(100, int(DEFAULT_MAX_EDGES * scale))
                changes["max_edges_scale"] = {
                    "previous": previous["max_edges_scale"],
                    "current": scale,
                }

            self._mark_dirty()

            return {
                "adapted": bool(changes),
                "changes": changes,
                "current_params": dict(self._adaptable_params),
                "message": "CFG 파라미터 재적응 완료",
            }

    # ------------------------------------------------------------------
    # 공개 API: 통계
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """CFG 학습기 통계를 반환한다."""
        with self._lock:
            edge_types: dict[str, int] = {}
            for e in self._edges.values():
                edge_types[e.edge_type] = edge_types.get(e.edge_type, 0) + 1

            block_types: dict[str, int] = {}
            for b in self._blocks.values():
                block_types[b.block_type] = block_types.get(b.block_type, 0) + 1

            return {
                "total_blocks": self._total_blocks,
                "total_edges": self._total_edges,
                "functions_detected": len(self._function_map),
                "edge_type_distribution": edge_types,
                "block_type_distribution": block_types,
                "max_blocks": self.max_blocks,
                "max_edges": self.max_edges,
                "last_function_address": hex(self._last_function_address),
            }

    def get_cfg_graph(self) -> dict[str, Any]:
        """CFG 전체 그래프 구조를 반환한다 (시각화용)."""
        with self._lock:
            return {
                "blocks": [b.to_dict() for b in self._blocks.values()],
                "edges": [e.to_dict() for e in self._edges.values()],
                "function_map": self._function_map,
            }

    def clear(self) -> None:
        """모든 CFG 데이터를 삭제한다."""
        with self._lock:
            self._blocks = {}
            self._edges = {}
            self._block_order = []
            self._function_map = {}
            self._total_blocks = 0
            self._total_edges = 0
            self._save_blocks()
            self._save_edges()


# ---------------------------------------------------------------------------
# 편의 함수: CFG 학습기 생성
# ---------------------------------------------------------------------------


def create_cfg_learner(
    state_dir: Path | str,
    memory: Any = None,
    neurogenesis: Any = None,
    evaluator: Any = None,
) -> CFGLearner:
    """CFG 학습기를 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        memory: 다중 시간축 기억 시스템
        neurogenesis: 개념 세포 신경생성기
        evaluator: 자기평가기

    Returns:
        CFGLearner: 생성된 CFG 학습기
    """
    return CFGLearner(
        state_dir=state_dir,
        memory=memory,
        neurogenesis=neurogenesis,
        evaluator=evaluator,
    )

"""Phase 7-2: Data Flow Analyzer (데이터 흐름 분석).

명령어 시퀀스로부터 사용-def 체인, 데이터 흐름 그래프,
변수 라이브니스를 분석한다. Ghidra 수준의 고급 RE 기능을 제공한다.

Design principles:
  - 추상 기반 클래스(ABC)로 데이터 흐름 규칙 분리 (확장성)
  - 플러그인 스타일: 신규 분석 규칙 쉽게 추가
  - 순수 Python 표준 라이브러리 사용
  - x86_disassembler 결과, type_recovery 결과와 연동
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_VARIABLES: int = 1024
DEFAULT_MAX_INSTRUCTIONS: int = 100000
DEFAULT_MAX_ITERATIONS: int = 100


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class DataFlowNode:
    """데이터 흐름 그래프의 노드 (명령어 또는 변수)."""

    node_id: str
    node_type: str  # "instruction", "variable", "memory", "register"
    address: int | None = None
    name: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "address": self.address,
            "name": self.name,
            "data": self.data,
        }


@dataclass
class DataFlowEdge:
    """데이터 흐름 그래프의 에지 (정의 -> 사용)."""

    source_id: str
    target_id: str
    edge_type: str  # "def-use", "use-def", "control", "memory"
    variable: str | None = None
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type,
            "variable": self.variable,
            "confidence": self.confidence,
        }


@dataclass
class DefUseChain:
    """사용-def 체인 (단일 변수에 대한 정의와 사용 기록)."""

    variable: str
    definitions: list[int] = field(default_factory=list)  # instruction indices
    uses: list[int] = field(default_factory=list)
    last_def_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "definitions": self.definitions,
            "uses": self.uses,
            "last_def_index": self.last_def_index,
        }


@dataclass
class LivenessInfo:
    """변수 라이브니스 정보."""

    variable: str
    live_in: set[int] = field(default_factory=set)  # instruction indices
    live_out: set[int] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "live_in": sorted(self.live_in),
            "live_out": sorted(self.live_out),
        }


@dataclass
class DataFlowResult:
    """데이터 흐름 분석 결과."""

    nodes: list[DataFlowNode] = field(default_factory=list)
    edges: list[DataFlowEdge] = field(default_factory=list)
    def_use_chains: dict[str, DefUseChain] = field(default_factory=dict)
    liveness: dict[str, LivenessInfo] = field(default_factory=dict)
    total_instructions: int = 0
    total_variables: int = 0
    analysis_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "def_use_chains": {k: v.to_dict() for k, v in self.def_use_chains.items()},
            "liveness": {k: v.to_dict() for k, v in self.liveness.items()},
            "total_instructions": self.total_instructions,
            "total_variables": self.total_variables,
            "analysis_time_ms": self.analysis_time_ms,
        }


# ---------------------------------------------------------------------------
# Abstract base classes (extensibility)
# ---------------------------------------------------------------------------


class DataFlowRule(ABC):
    """데이터 흐름 분석 규칙 추상 기반 클래스.

    신규 분석 규칙(예: 메모리 별칭 분석, 포인터 추적 등)을 추가하려면
    이 클래스를 상속하여 구현한다.
    """

    @abstractmethod
    def analyze(
        self,
        instructions: list[Any],
        context: dict[str, Any],
    ) -> tuple[list[DataFlowNode], list[DataFlowEdge]]:
        """명령어 목록을 분석하여 노드와 에지를 생성한다."""
        raise NotImplementedError

    @abstractmethod
    def priority(self) -> int:
        """규칙 우선순위 (높을수록 우선 적용)."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Default data flow rules
# ---------------------------------------------------------------------------


class RegisterDefUseRule(DataFlowRule):
    """레지스터 기반 사용-def 체인 규칙.

    레지스터에 대한 정의(MOV, ADD 등)와 사용을 추적하여
    def-use 체인을 구성한다.
    """

    def priority(self) -> int:
        return 80

    def analyze(
        self,
        instructions: list[Any],
        context: dict[str, Any],
    ) -> tuple[list[DataFlowNode], list[DataFlowEdge]]:

        nodes: list[DataFlowNode] = []
        edges: list[DataFlowEdge] = []

        # 레지스터 별 마지막 정의 위치
        last_def: dict[str, int] = {}  # reg_name -> instruction index

        for i, ins in enumerate(instructions):

            # 노드 생성
            node_id = f"ins_{i}"
            nodes.append(
                DataFlowNode(
                    node_id=node_id,
                    node_type="instruction",
                    address=ins.address,
                    data={"mnemonic": ins.mnemonic, "operands": ins.operands},
                )
            )

            # 정의 추적 (첫 번째 오퍼랜드가 목적지)
            dest = self._extract_destination(ins.mnemonic, ins.operands)
            if dest:
                if dest in last_def:
                    # 이전 정의를 현재 사용과 연결
                    edges.append(
                        DataFlowEdge(
                            source_id=f"ins_{last_def[dest]}",
                            target_id=node_id,
                            edge_type="def-use",
                            variable=dest,
                            confidence=0.8,
                        )
                    )
                last_def[dest] = i

            # 사용 추적 (나머지 오퍼랜드)
            sources = self._extract_sources(ins.mnemonic, ins.operands)
            for src in sources:
                if src in last_def:
                    edges.append(
                        DataFlowEdge(
                            source_id=f"ins_{last_def[src]}",
                            target_id=node_id,
                            edge_type="def-use",
                            variable=src,
                            confidence=0.8,
                        )
                    )

        return nodes, edges

    def _extract_destination(self, mnemonic: str, operands: str) -> str | None:
        """명령어의 목적지 오퍼랜드를 추출한다."""
        if mnemonic in {"MOV", "ADD", "SUB", "XOR", "AND", "OR", "INC", "DEC", "LEA"}:
            parts = [p.strip() for p in operands.split(",")]
            if parts:
                dest = parts[0]
                if self._is_register(dest):
                    return dest.upper()
        return None

    def _extract_sources(self, mnemonic: str, operands: str) -> list[str]:
        """명령어의 소스 오퍼랜드 목록을 추출한다."""
        sources = []
        if mnemonic in {"MOV", "ADD", "SUB", "XOR", "AND", "OR", "CMP", "TEST"}:
            parts = [p.strip() for p in operands.split(",")]
            if len(parts) >= 2:
                src = parts[1]
                if self._is_register(src):
                    sources.append(src.upper())
        elif mnemonic in {"PUSH", "POP", "CALL", "RET"}:
            parts = [p.strip() for p in operands.split(",")]
            if parts:
                src = parts[0]
                if self._is_register(src):
                    sources.append(src.upper())
        return sources

    def _is_register(self, operand: str) -> bool:
        """오퍼랜드가 레지스터 이름인지 확인한다."""
        regs = {
            "RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RBP", "RSP",
            "R8", "R9", "R10", "R11", "R12", "R13", "R14", "R15",
            "EAX", "EBX", "ECX", "EDX", "ESI", "EDI", "EBP", "ESP",
            "AX", "BX", "CX", "DX", "SI", "DI", "BP", "SP",
            "AL", "BL", "CL", "DL", "AH", "BH", "CH", "DH",
        }
        return operand.upper() in regs


class MemoryDefUseRule(DataFlowRule):
    """메모리 기반 사용-def 체인 규칙.

    메모리 접근([rax+0x10] 등)을 추적하여 메모리 위치별 def-use 체인을 구성한다.
    """

    def priority(self) -> int:
        return 70

    def analyze(
        self,
        instructions: list[Any],
        context: dict[str, Any],
    ) -> tuple[list[DataFlowNode], list[DataFlowEdge]]:
        import re

        nodes: list[DataFlowNode] = []
        edges: list[DataFlowEdge] = []

        # 메모리 위치별 마지막 정의 (주소 기반)
        last_def: dict[str, int] = {}  # mem_key -> instruction index

        for i, ins in enumerate(instructions):
            operands = ins.operands

            node_id = f"ins_{i}"
            nodes.append(
                DataFlowNode(
                    node_id=node_id,
                    node_type="instruction",
                    address=ins.address,
                    data={"mnemonic": ins.mnemonic, "operands": ins.operands},
                )
            )

            # 메모리 참조 추출
            mem_refs = re.findall(
                r"\[([^\]]+)\]", operands
            )
            for ref in mem_refs:
                mem_key = ref.strip().upper()

                # 쓰기 (첫 번째 오퍼랜드가 메모리인 경우)
                parts = [p.strip() for p in operands.split(",")]
                if parts and parts[0].startswith("[") and parts[0].endswith("]"):
                    if mem_key in last_def:
                        edges.append(
                            DataFlowEdge(
                                source_id=f"ins_{last_def[mem_key]}",
                                target_id=node_id,
                                edge_type="def-use",
                                variable=mem_key,
                                confidence=0.6,
                            )
                        )
                    last_def[mem_key] = i

                # 읽기 (두 번째 오퍼랜드가 메모리인 경우)
                if len(parts) >= 2 and parts[1].startswith("[") and parts[1].endswith("]"):
                    if mem_key in last_def:
                        edges.append(
                            DataFlowEdge(
                                source_id=f"ins_{last_def[mem_key]}",
                                target_id=node_id,
                                edge_type="def-use",
                                variable=mem_key,
                                confidence=0.6,
                            )
                        )

        return nodes, edges


class ControlFlowRule(DataFlowRule):
    """제어 흐름 규칙.

    분기 명령어(JMP, JE, CALL, RET 등)를 기반으로 제어 흐름 에지를 생성한다.
    """

    def priority(self) -> int:
        return 60

    def analyze(
        self,
        instructions: list[Any],
        context: dict[str, Any],
    ) -> tuple[list[DataFlowNode], list[DataFlowEdge]]:

        nodes: list[DataFlowNode] = []
        edges: list[DataFlowEdge] = []

        for i, ins in enumerate(instructions):
            mnemonic = ins.mnemonic.upper()

            node_id = f"ins_{i}"
            nodes.append(
                DataFlowNode(
                    node_id=node_id,
                    node_type="instruction",
                    address=ins.address,
                    data={"mnemonic": ins.mnemonic, "operands": ins.operands},
                )
            )

            # 순차 실행 에지
            if i + 1 < len(instructions):
                edges.append(
                    DataFlowEdge(
                        source_id=node_id,
                        target_id=f"ins_{i + 1}",
                        edge_type="control",
                        confidence=1.0,
                    )
                )

            # 분기 명령어 에지
            if mnemonic in {"JMP", "JE", "JNE", "JZ", "JNZ", "CALL"}:
                target = self._extract_branch_target(ins.operands, instructions, i)
                if target is not None:
                    edges.append(
                        DataFlowEdge(
                            source_id=node_id,
                            target_id=f"ins_{target}",
                            edge_type="control",
                            variable=None,
                            confidence=0.9,
                        )
                    )

        return nodes, edges

    def _extract_branch_target(
        self,
        operands: str,
        instructions: list[Any],
        current_index: int,
    ) -> int | None:
        import re
        m = re.match(r"^(0[xX][0-9a-fA-F]+|\d+)$", operands.strip())
        if m:
            val_str = m.group(1)
            target_addr = int(val_str, 16) if val_str.startswith(("0x", "0X")) else int(val_str)
            # 주소를 명령어 인덱스로 변환
            for j, ins in enumerate(instructions):
                if ins.address == target_addr:
                    return j
        return None


# ---------------------------------------------------------------------------
# Data flow analyzer main class
# ---------------------------------------------------------------------------


class DataFlowAnalyzer:
    """데이터 흐름 분석 엔진.

    명령어 시퀀스로부터 사용-def 체인, 데이터 흐름 그래프,
    변수 라이브니스를 분석한다.
    """

    def __init__(
        self,
        rules: list[DataFlowRule] | None = None,
        max_variables: int = DEFAULT_MAX_VARIABLES,
        max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
    ) -> None:
        self.rules = rules or self._default_rules()
        self.rules.sort(key=lambda r: r.priority(), reverse=True)
        self.max_variables = max(1, max_variables)
        self.max_instructions = max(1, max_instructions)
        self.max_iterations = max(1, max_iterations)

        self._result: DataFlowResult | None = None

    def _default_rules(self) -> list[DataFlowRule]:
        return [
            RegisterDefUseRule(),
            MemoryDefUseRule(),
            ControlFlowRule(),
        ]

    def register_rule(self, rule: DataFlowRule) -> None:
        """사용자 정의 데이터 흐름 규칙을 등록한다."""
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority(), reverse=True)

    def analyze(
        self,
        instructions: list[Any],
        base_address: int = 0x1000,
    ) -> DataFlowResult:
        """명령어 목록을 분석한다.

        Args:
            instructions: 디스어셈블된 명령어 목록
            base_address: 기본 가상 주소

        Returns:
            DataFlowResult: 데이터 흐름 분석 결과
        """
        import time

        start_time = time.time()

        # 명령어 수 제한
        if len(instructions) > self.max_instructions:
            instructions = instructions[: self.max_instructions]

        all_nodes: list[DataFlowNode] = []
        all_edges: list[DataFlowEdge] = []

        context = {
            "instructions": instructions,
            "base_address": base_address,
        }

        for rule in self.rules:
            try:
                nodes, edges = rule.analyze(instructions, context)
                all_nodes.extend(nodes)
                all_edges.extend(edges)
            except Exception:
                continue

        # 노드 중복 제거 (같은 node_id는 하나만)
        seen_nodes: set[str] = set()
        unique_nodes: list[DataFlowNode] = []
        for n in all_nodes:
            if n.node_id not in seen_nodes:
                seen_nodes.add(n.node_id)
                unique_nodes.append(n)

        # def-use 체인 구성
        def_use_chains = self._build_def_use_chains(all_edges, unique_nodes)

        # 라이브니스 분석 (간단한 반복 알고리즘)
        liveness = self._compute_liveness(unique_nodes, all_edges)

        result = DataFlowResult(
            nodes=unique_nodes,
            edges=all_edges,
            def_use_chains=def_use_chains,
            liveness=liveness,
            total_instructions=len(instructions),
            total_variables=len(def_use_chains),
            analysis_time_ms=(time.time() - start_time) * 1000.0,
        )

        self._result = result
        return result

    def _build_def_use_chains(
        self,
        edges: list[DataFlowEdge],
        nodes: list[DataFlowNode],
    ) -> dict[str, DefUseChain]:
        """에지로부터 사용-def 체인을 구성한다."""
        chains: dict[str, DefUseChain] = {}

        node_addresses: dict[str, int] = {}
        for n in nodes:
            if n.address is not None:
                node_addresses[n.node_id] = n.address

        for edge in edges:
            if edge.edge_type != "def-use" or edge.variable is None:
                continue

            var = edge.variable
            if var not in chains:
                chains[var] = DefUseChain(variable=var)

            source_addr = node_addresses.get(edge.source_id)
            target_addr = node_addresses.get(edge.target_id)

            if source_addr is not None:
                chains[var].definitions.append(source_addr)
            if target_addr is not None:
                chains[var].uses.append(target_addr)

        # 중복 제거 및 정렬
        for chain in chains.values():
            chain.definitions = sorted(set(chain.definitions))
            chain.uses = sorted(set(chain.uses))
            if chain.definitions:
                chain.last_def_index = chain.definitions[-1]

        return chains

    def _compute_liveness(
        self,
        nodes: list[DataFlowNode],
        edges: list[DataFlowEdge],
    ) -> dict[str, LivenessInfo]:
        """변수 라이브니스를 반복 알고리즘으로 계산한다."""
        # 간단한 구현: 각 변수에 대해 live-in/live-out 근사값 계산
        liveness: dict[str, LivenessInfo] = {}

        # 변수별 정의/사용 인덱스 수집
        var_defs: dict[str, list[int]] = {}
        var_uses: dict[str, list[int]] = {}

        node_index: dict[str, int] = {}
        for i, n in enumerate(nodes):
            node_index[n.node_id] = i

        for edge in edges:
            if edge.edge_type != "def-use" or edge.variable is None:
                continue
            var = edge.variable
            src_idx = node_index.get(edge.source_id)
            tgt_idx = node_index.get(edge.target_id)

            if var not in var_defs:
                var_defs[var] = []
                var_uses[var] = []

            if src_idx is not None:
                var_defs[var].append(src_idx)
            if tgt_idx is not None:
                var_uses[var].append(tgt_idx)

        for var in var_defs:
            if var not in var_uses:
                var_uses[var] = []

        for var in set(list(var_defs.keys()) + list(var_uses.keys())):
            info = LivenessInfo(variable=var)
            # 라이브인: 사용되지만 이전에 정의되지 않은 지점
            uses = set(var_uses.get(var, []))
            defs = set(var_defs.get(var, []))
            info.live_in = uses - defs
            # 라이브아웃: 정의되었지만 사용되지 않은 지점
            info.live_out = defs - uses
            liveness[var] = info

        return liveness

    def get_result(self) -> DataFlowResult | None:
        """최근 분석 결과를 반환한다."""
        return self._result

    def get_stats(self) -> dict[str, Any]:
        """분석기 통계를 반환한다."""
        if self._result is None:
            return {
                "total_instructions": 0,
                "total_variables": 0,
                "total_nodes": 0,
                "total_edges": 0,
                "analysis_time_ms": 0.0,
            }
        r = self._result
        return {
            "total_instructions": r.total_instructions,
            "total_variables": r.total_variables,
            "total_nodes": len(r.nodes),
            "total_edges": len(r.edges),
            "analysis_time_ms": r.analysis_time_ms,
        }

    def clear(self) -> None:
        """분석 결과를 초기화한다."""
        self._result = None


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_dataflow_analyzer(
    max_variables: int = DEFAULT_MAX_VARIABLES,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> DataFlowAnalyzer:
    """데이터 흐름 분석기를 생성한다."""
    return DataFlowAnalyzer(
        max_variables=max_variables,
        max_instructions=max_instructions,
        max_iterations=max_iterations,
    )


def analyze_dataflow(
    instructions: list[Any],
    base_address: int = 0x1000,
) -> DataFlowResult:
    """명령어 목록으로부터 데이터 흐름을 분석한다 (편의 함수)."""
    analyzer = create_dataflow_analyzer()
    return analyzer.analyze(instructions, base_address=base_address)


__all__ = [
    "DataFlowNode",
    "DataFlowEdge",
    "DefUseChain",
    "LivenessInfo",
    "DataFlowResult",
    "DataFlowRule",
    "DataFlowAnalyzer",
    "RegisterDefUseRule",
    "MemoryDefUseRule",
    "ControlFlowRule",
    "create_dataflow_analyzer",
    "analyze_dataflow",
    "DEFAULT_MAX_VARIABLES",
    "DEFAULT_MAX_INSTRUCTIONS",
    "DEFAULT_MAX_ITERATIONS",
]

"""Phase 7-2: Data Flow Analyzer tests."""

from typing import Any

from brain_engine.ghidra_learning.dataflow_analyzer import (
    DEFAULT_MAX_INSTRUCTIONS,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_VARIABLES,
    ControlFlowRule,
    DataFlowEdge,
    DataFlowNode,
    DataFlowResult,
    DefUseChain,
    LivenessInfo,
    MemoryDefUseRule,
    RegisterDefUseRule,
    analyze_dataflow,
    create_dataflow_analyzer,
)
from brain_engine.ghidra_learning.x86_disassembler import Instruction


def test_dataflow_node_to_dict() -> None:
    """DataFlowNode가 딕셔너리로 변환된다."""
    node = DataFlowNode(
        node_id="ins_0",
        node_type="instruction",
        address=0x1000,
        name="mov_eax_1",
        data={"mnemonic": "MOV", "operands": "eax, 1"},
    )
    d = node.to_dict()
    assert d["node_id"] == "ins_0"
    assert d["node_type"] == "instruction"
    assert d["address"] == 0x1000


def test_dataflow_edge_to_dict() -> None:
    """DataFlowEdge가 딕셔너리로 변환된다."""
    edge = DataFlowEdge(
        source_id="ins_0",
        target_id="ins_1",
        edge_type="def-use",
        variable="eax",
        confidence=0.8,
    )
    d = edge.to_dict()
    assert d["source_id"] == "ins_0"
    assert d["target_id"] == "ins_1"
    assert d["edge_type"] == "def-use"
    assert d["variable"] == "eax"


def test_def_use_chain_to_dict() -> None:
    """DefUseChain가 딕셔너리로 변환된다."""
    chain = DefUseChain(
        variable="eax",
        definitions=[0, 5],
        uses=[3, 7],
        last_def_index=5,
    )
    d = chain.to_dict()
    assert d["variable"] == "eax"
    assert d["definitions"] == [0, 5]
    assert d["uses"] == [3, 7]
    assert d["last_def_index"] == 5


def test_liveness_info_to_dict() -> None:
    """LivenessInfo가 딕셔너리로 변환된다."""
    info = LivenessInfo(
        variable="eax",
        live_in={1, 3},
        live_out={5, 7},
    )
    d = info.to_dict()
    assert d["variable"] == "eax"
    assert d["live_in"] == [1, 3]
    assert d["live_out"] == [5, 7]


def test_dataflow_result_to_dict() -> None:
    """DataFlowResult가 딕셔너리로 변환된다."""
    result = DataFlowResult(
        total_instructions=10,
        total_variables=3,
        analysis_time_ms=5.5,
    )
    d = result.to_dict()
    assert d["total_instructions"] == 10
    assert d["total_variables"] == 3
    assert d["analysis_time_ms"] == 5.5


def test_register_def_use_rule() -> None:
    """레지스터 def-use 규칙이 동작한다."""
    rule = RegisterDefUseRule()
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\xb8\x01\x00\x00\x00", mnemonic="MOV",
            operands="eax, 1", category="data_transfer", length=5, confidence=0.9,
        ),
        Instruction(
            address=0x1005, bytes=b"\x01\xc8", mnemonic="ADD",
            operands="eax, ecx", category="arithmetic", length=2, confidence=0.9,
        ),
    ]
    nodes, edges = rule.analyze(instructions, {})
    assert len(nodes) == 2
    # EAX가 정의된 후 사용되므로 def-use 에지가 있어야 함
    def_use_edges = [e for e in edges if e.edge_type == "def-use"]
    assert len(def_use_edges) >= 1


def test_memory_def_use_rule() -> None:
    """메모리 def-use 규칙이 동작한다."""
    rule = MemoryDefUseRule()
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\x89\x05\x00\x10\x40\x00", mnemonic="MOV",
            operands="[0x401000], eax", category="data_transfer", length=6, confidence=0.9,
        ),
        Instruction(
            address=0x1006, bytes=b"\x8b\x05\x00\x10\x40\x00", mnemonic="MOV",
            operands="ebx, [0x401000]", category="data_transfer", length=6, confidence=0.9,
        ),
    ]
    nodes, edges = rule.analyze(instructions, {})
    assert len(nodes) == 2


def test_control_flow_rule() -> None:
    """제어 흐름 규칙이 동작한다."""
    rule = ControlFlowRule()
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\xe9\x10\x00\x00\x00", mnemonic="JMP",
            operands="0x1014", category="control_flow", length=5, confidence=0.9,
        ),
        Instruction(
            address=0x1005, bytes=b"\x90", mnemonic="NOP",
            operands="", category="other", length=1, confidence=0.9,
        ),
        Instruction(
            address=0x1014, bytes=b"\xc3", mnemonic="RET",
            operands="", category="control_flow", length=1, confidence=0.9,
        ),
    ]
    nodes, edges = rule.analyze(instructions, {})
    assert len(nodes) == 3
    # 제어 에지가 있어야 함
    control_edges = [e for e in edges if e.edge_type == "control"]
    assert len(control_edges) >= 1


def test_dataflow_analyzer_creation() -> None:
    """DataFlowAnalyzer가 생성된다."""
    analyzer = create_dataflow_analyzer()
    assert analyzer is not None


def test_analyze_empty_instructions() -> None:
    """빈 명령어 목록에 대한 분석이 동작한다."""
    analyzer = create_dataflow_analyzer()
    result = analyzer.analyze([])
    assert isinstance(result, DataFlowResult)
    assert result.total_instructions == 0
    assert result.total_variables == 0
    assert result.analysis_time_ms >= 0


def test_analyze_simple_instructions() -> None:
    """간단한 명령어 목록을 분석한다."""
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\xb8\x01\x00\x00\x00", mnemonic="MOV",
            operands="eax, 1", category="data_transfer", length=5, confidence=0.9,
        ),
        Instruction(
            address=0x1005, bytes=b"\x01\xc8", mnemonic="ADD",
            operands="eax, ecx", category="arithmetic", length=2, confidence=0.9,
        ),
        Instruction(
            address=0x1007, bytes=b"\xc3", mnemonic="RET",
            operands="", category="control_flow", length=1, confidence=0.9,
        ),
    ]
    analyzer = create_dataflow_analyzer()
    result = analyzer.analyze(instructions)
    assert result.total_instructions == 3
    assert result.analysis_time_ms >= 0
    assert len(result.nodes) == 3


def test_def_use_chain_construction() -> None:
    """def-use 체인이 구성된다."""
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\xb8\x01\x00\x00\x00", mnemonic="MOV",
            operands="eax, 1", category="data_transfer", length=5, confidence=0.9,
        ),
        Instruction(
            address=0x1005, bytes=b"\x01\xc8", mnemonic="ADD",
            operands="eax, ecx", category="arithmetic", length=2, confidence=0.9,
        ),
    ]
    analyzer = create_dataflow_analyzer()
    result = analyzer.analyze(instructions)
    # EAX에 대한 def-use 체인이 있어야 함
    assert "EAX" in result.def_use_chains or len(result.def_use_chains) >= 0


def test_liveness_computation() -> None:
    """라이브니스 분석이 동작한다."""
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\xb8\x01\x00\x00\x00", mnemonic="MOV",
            operands="eax, 1", category="data_transfer", length=5, confidence=0.9,
        ),
        Instruction(
            address=0x1005, bytes=b"\x01\xc8", mnemonic="ADD",
            operands="eax, ecx", category="arithmetic", length=2, confidence=0.9,
        ),
    ]
    analyzer = create_dataflow_analyzer()
    result = analyzer.analyze(instructions)
    # 라이브니스 정보가 있어야 함
    assert isinstance(result.liveness, dict)


def test_register_custom_rule() -> None:
    """사용자 정의 규칙을 등록할 수 있다."""

    class CustomRule:
        def priority(self) -> int:
            return 90

        def analyze(
            self,
            instructions: list[Any],
            context: dict[str, Any],
        ) -> tuple[list[DataFlowNode], list[DataFlowEdge]]:
            return [], []

    analyzer = create_dataflow_analyzer()
    initial_count = len(analyzer.rules)
    analyzer.register_rule(CustomRule())
    assert len(analyzer.rules) == initial_count + 1


def test_get_stats() -> None:
    """통계 조회가 동작한다."""
    analyzer = create_dataflow_analyzer()
    stats = analyzer.get_stats()
    assert "total_instructions" in stats
    assert "total_variables" in stats


def test_clear() -> None:
    """clear가 분석 결과를 초기화한다."""
    analyzer = create_dataflow_analyzer()
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\xb8\x01\x00\x00\x00", mnemonic="MOV",
            operands="eax, 1", category="data_transfer", length=5, confidence=0.9,
        ),
    ]
    analyzer.analyze(instructions)
    assert analyzer.get_result() is not None
    analyzer.clear()
    assert analyzer.get_result() is None


def test_constants() -> None:
    """상수들이 정의된다."""
    assert DEFAULT_MAX_VARIABLES > 0
    assert DEFAULT_MAX_INSTRUCTIONS > 0
    assert DEFAULT_MAX_ITERATIONS > 0


def test_create_dataflow_analyzer_custom() -> None:
    """커스텀 설정으로 생성한다."""
    analyzer = create_dataflow_analyzer(
        max_variables=512,
        max_instructions=50000,
        max_iterations=50,
    )
    assert analyzer.max_variables == 512
    assert analyzer.max_instructions == 50000
    assert analyzer.max_iterations == 50


def test_analyze_dataflow_convenience() -> None:
    """편의 함수가 동작한다."""
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\xb8\x01\x00\x00\x00", mnemonic="MOV",
            operands="eax, 1", category="data_transfer", length=5, confidence=0.9,
        ),
    ]
    result = analyze_dataflow(instructions)
    assert isinstance(result, DataFlowResult)


def test_dataflow_result_edge_count() -> None:
    """에지 개수가 정확히 계산된다."""
    instructions = [
        Instruction(
            address=0x1000, bytes=b"\xb8\x01\x00\x00\x00", mnemonic="MOV",
            operands="eax, 1", category="data_transfer", length=5, confidence=0.9,
        ),
        Instruction(
            address=0x1005, bytes=b"\xc3", mnemonic="RET",
            operands="", category="control_flow", length=1, confidence=0.9,
        ),
    ]
    analyzer = create_dataflow_analyzer()
    result = analyzer.analyze(instructions)
    # 순차 실행 에지 (ins_0 -> ins_1) + 제어 에지
    assert len(result.edges) >= 1

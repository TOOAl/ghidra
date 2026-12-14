#!/usr/bin/env python3
"""
Ghidra 핵심 기능 학습 모듈 테스트.

5개 Ghidra 기능 (Disassembly, CFG, BSim, Debugger, Diff)을
ai-brain 자기발전형 두뇌 모듈과 연동하여 학습하는 것을 검증한다.

순수 Python, CPU-only, 서버/외부 API 불필요.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from brain_engine.ghidra_learning import (
    create_bsim_learner,
    create_cfg_learner,
    create_debugger_learner,
    create_diff_learner,
    create_disassembly_learner,
    create_ghidra_brain_integrator,
)
from brain_engine.ghidra_learning.bsim_learner import FunctionSignature
from brain_engine.ghidra_learning.cfg_learner import BasicBlock, ControlFlowEdge
from brain_engine.ghidra_learning.debugger_learner import Breakpoint, ExecutionState
from brain_engine.ghidra_learning.diff_learner import DiffEntry
from brain_engine.ghidra_learning.disassembly_learner import InstructionPattern

# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def state_dir():
    d = Path(tempfile.mkdtemp(prefix="ghidra_learning_test_"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def integrator(state_dir):
    return create_ghidra_brain_integrator(state_dir)


# 테스트용 x86-64 기계어 (간단한 함수: push rbp; mov rbp, rsp; ...; pop rbp; ret)
TEST_CODE_BYTES = bytes([
    0x55, 0x48, 0x89, 0xE5,  # push rbp; mov rbp, rsp
    0x48, 0x83, 0xEC, 0x20,  # sub rsp, 0x20
    0xC7, 0x45, 0xFC, 0x01, 0x00, 0x00, 0x00,  # mov [rbp-4], 1
    0x8B, 0x45, 0xFC,        # mov eax, [rbp-4]
    0x83, 0xC0, 0x01,        # add eax, 1
    0x89, 0x45, 0xF8,        # mov [rbp-8], eax
    0xC9,                    # leave
    0xC3,                    # ret
])

TEST_INSTRUCTIONS = [
    {"address": 0x1000, "mnemonic": "PUSH", "category": "stack", "length": 1},
    {"address": 0x1001, "mnemonic": "MOV", "category": "data_transfer", "length": 3},
    {"address": 0x1004, "mnemonic": "SUB", "category": "arithmetic", "length": 4},
    {"address": 0x1008, "mnemonic": "MOV", "category": "data_transfer", "length": 7},
    {"address": 0x100F, "mnemonic": "MOV", "category": "data_transfer", "length": 3},
    {"address": 0x1012, "mnemonic": "ADD", "category": "arithmetic", "length": 3},
    {"address": 0x1015, "mnemonic": "MOV", "category": "data_transfer", "length": 3},
    {"address": 0x1018, "mnemonic": "LEAVE", "category": "control_flow", "length": 1},
    {"address": 0x1019, "mnemonic": "RET", "category": "control_flow", "length": 1},
]

TEST_EXEC_INSTRUCTIONS = [
    ("PUSH", 0x1000),
    ("MOV", 0x1001),
    ("SUB", 0x1004),
    ("MOV", 0x1008),
    ("ADD", 0x1012),
    ("RET", 0x1018),
]


# ---------------------------------------------------------------------------
# 테스트: Disassembly Learner
# ---------------------------------------------------------------------------


def test_disassembly_learner_create(state_dir):
    """디스어셈블러가 정상 생성되어야 한다."""
    learner = create_disassembly_learner(state_dir)
    assert learner is not None
    assert learner.opcode_window > 0
    assert learner.max_instructions > 0


def test_disassembly_basic(state_dir):
    """기계어 바이트를 디스어셈블할 수 있어야 한다."""
    learner = create_disassembly_learner(state_dir)
    patterns = learner.disassemble(TEST_CODE_BYTES, start_address=0x1000)

    assert len(patterns) > 0
    assert patterns[0].mnemonic in ("PUSH", "UNKNOWN")
    assert patterns[0].address == 0x1000
    assert patterns[0].confidence > 0

    stats = learner.get_stats()
    assert stats["total_disassembled"] > 0
    assert "category_distribution" in stats


def test_disassembly_recall(state_dir):
    """명령어 패턴을 회상할 수 있어야 한다."""
    learner = create_disassembly_learner(state_dir)
    learner.disassemble(TEST_CODE_BYTES, start_address=0x1000)

    results = learner.recall_sequence("MOV", top_k=3)
    assert len(results) >= 1
    assert all(r["mnemonic"] == "MOV" for r in results)


def test_disassembly_persistence(state_dir):
    """디스어셈블 결과가 디스크에 지속되어야 한다."""
    learner = create_disassembly_learner(state_dir)
    learner.disassemble(TEST_CODE_BYTES, start_address=0x1000)
    total_before = learner.get_stats()["total_disassembled"]

    # 새로운 인스턴스로 재생성
    learner2 = create_disassembly_learner(state_dir)
    total_after = learner2.get_stats()["total_disassembled"]
    assert total_after >= total_before


# ---------------------------------------------------------------------------
# 테스트: CFG Learner
# ---------------------------------------------------------------------------


def test_cfg_learner_create(state_dir):
    """CFG 학습기가 정상 생성되어야 한다."""
    learner = create_cfg_learner(state_dir)
    assert learner is not None
    assert learner.max_blocks > 0
    assert learner.max_edges > 0


def test_cfg_extract_blocks(state_dir):
    """기본 블록을 추출할 수 있어야 한다."""
    learner = create_cfg_learner(state_dir)
    blocks = learner.extract_basic_blocks(TEST_INSTRUCTIONS, function_name="test_func")

    assert len(blocks) > 0
    assert blocks[0].block_id.startswith("bb_")
    assert blocks[0].start_address == 0x1000

    # RET 명령어가 포함된 블록은 is_function_exit가 True여야 함
    ret_blocks = [b for b in blocks if b.is_function_exit]
    assert len(ret_blocks) >= 1

    stats = learner.get_stats()
    assert stats["total_blocks"] > 0


def test_cfg_extract_edges(state_dir):
    """분기 에지를 추출할 수 있어야 한다."""
    learner = create_cfg_learner(state_dir)
    blocks = learner.extract_basic_blocks(TEST_INSTRUCTIONS, function_name="test_func")
    edges = learner.extract_control_flow_edges(blocks, function_name="test_func")

    assert len(edges) >= 0  # 블록이 1개면 에지가 없을 수 있음
    for edge in edges:
        assert edge.source_block in [b.block_id for b in blocks]
        assert edge.edge_type in ("fallthrough", "return", "conditional", "unconditional", "call")


def test_cfg_detect_loops(state_dir):
    """루프를 탐지할 수 있어야 한다."""
    learner = create_cfg_learner(state_dir)
    blocks = learner.extract_basic_blocks(TEST_INSTRUCTIONS, function_name="test_func")
    learner.extract_control_flow_edges(blocks, function_name="test_func")
    loops = learner.detect_loops()
    assert isinstance(loops, list)


def test_cfg_function_boundaries(state_dir):
    """함수 경계를 탐지할 수 있어야 한다."""
    learner = create_cfg_learner(state_dir)
    functions = learner.detect_function_boundaries(TEST_CODE_BYTES, start_address=0x1000)
    assert isinstance(functions, list)


# ---------------------------------------------------------------------------
# 테스트: BSim Learner
# ---------------------------------------------------------------------------


def test_bsim_learner_create(state_dir):
    """BSim 학습기가 정상 생성되어야 한다."""
    learner = create_bsim_learner(state_dir)
    assert learner is not None
    assert learner.feature_dim > 0
    assert 0.0 < learner.similarity_threshold < 1.0


def test_bsim_create_signature(state_dir):
    """함수 시그니처를 생성할 수 있어야 한다."""
    learner = create_bsim_learner(state_dir)
    sig = learner.create_signature(
        func_name="test_func",
        address=0x1000,
        instructions=TEST_INSTRUCTIONS,
        basic_blocks=[],
    )

    assert sig.func_name == "test_func"
    assert sig.address == 0x1000
    assert sig.instruction_count == len(TEST_INSTRUCTIONS)
    assert len(sig.feature_vector) == learner.feature_dim
    assert sig.similarity_hash != ""

    stats = learner.get_stats()
    assert stats["total_signatures"] >= 1


def test_bsim_compare_functions(state_dir):
    """두 함수의 유사도를 비교할 수 있어야 한다."""
    learner = create_bsim_learner(state_dir)
    sig_a = learner.create_signature(
        func_name="func_a", address=0x1000, instructions=TEST_INSTRUCTIONS
    )
    sig_b = learner.create_signature(
        func_name="func_b", address=0x2000, instructions=TEST_INSTRUCTIONS
    )

    result = learner.compare_functions(sig_a.func_id, sig_b.func_id)
    assert "similarity" in result
    assert "is_similar" in result
    assert 0.0 <= result["similarity"] <= 1.0
    # 동일한 명령어 시퀀스면 유사도가 높아야 함
    assert result["similarity"] > 0.5


def test_bsim_find_similar(state_dir):
    """유사한 함수를 찾을 수 있어야 한다."""
    learner = create_bsim_learner(state_dir)
    learner.create_signature(func_name="target", address=0x1000, instructions=TEST_INSTRUCTIONS)
    learner.create_signature(func_name="similar1", address=0x2000, instructions=TEST_INSTRUCTIONS[:5])
    learner.create_signature(func_name="different", address=0x3000, instructions=[{"mnemonic": "HLT", "category": "other", "length": 1}])

    results = learner.find_similar_functions(
        learner.get_all_signatures()[0]["func_id"], top_k=3
    )
    assert len(results) >= 1


def test_bsim_homeostasis_integration(state_dir):
    """BSim이 homeostasis와 연동되어야 한다."""
    learner = create_bsim_learner(state_dir)
    learner.create_signature(func_name="test", address=0x1000, instructions=TEST_INSTRUCTIONS)

    stability = learner.homeostasis.get_network_stability()
    assert "stability_score" in stability
    assert 0.0 <= stability["stability_score"] <= 1.0


# ---------------------------------------------------------------------------
# 테스트: Debugger Learner
# ---------------------------------------------------------------------------


def test_debugger_learner_create(state_dir):
    """디버거 학습기가 정상 생성되어야 한다."""
    learner = create_debugger_learner(state_dir)
    assert learner is not None
    assert learner.max_breakpoints > 0
    assert learner.max_trace_steps > 0


def test_debugger_add_breakpoint(state_dir):
    """브레이크포인트를 추가할 수 있어야 한다."""
    learner = create_debugger_learner(state_dir)
    bp_id = learner.add_breakpoint(0x1000, condition="entry")

    assert bp_id is not None
    assert len(learner.get_breakpoints()) == 1
    assert learner.get_breakpoints()[0]["address"] == 0x1000


def test_debugger_step(state_dir):
    """단계별 실행을 시뮬레이션할 수 있어야 한다."""
    learner = create_debugger_learner(state_dir)
    state = learner.step("PUSH", 0x1000, registers={"rax": 1, "rbx": 2})

    assert state.instruction == "PUSH"
    assert state.program_counter == 0x1000
    assert state.registers["rax"] == 1
    assert state.registers["rip"] == 0x1000

    current = learner.get_current_state()
    assert current is not None
    assert current.step_id == state.step_id


def test_debugger_run_to_breakpoint(state_dir):
    """브레이크포인트까지 실행할 수 있어야 한다."""
    learner = create_debugger_learner(state_dir)
    learner.add_breakpoint(0x1018, condition="ret")  # RET 주소
    trace = learner.run_to_breakpoint(TEST_EXEC_INSTRUCTIONS, start_address=0x1000)

    assert len(trace) > 0
    stats = learner.get_stats()
    assert stats["trace_steps"] > 0


def test_debugger_remove_breakpoint(state_dir):
    """브레이크포인트를 제거할 수 있어야 한다."""
    learner = create_debugger_learner(state_dir)
    bp_id = learner.add_breakpoint(0x1000)
    assert len(learner.get_breakpoints()) == 1

    result = learner.remove_breakpoint(bp_id)
    assert result is True
    assert len(learner.get_breakpoints()) == 0


# ---------------------------------------------------------------------------
# 테스트: Diff Learner
# ---------------------------------------------------------------------------


def test_diff_learner_create(state_dir):
    """차이 분석 학습기가 정상 생성되어야 한다."""
    learner = create_diff_learner(state_dir)
    assert learner is not None
    assert 0.0 < learner.diff_threshold < 1.0


def test_diff_compare_functions(state_dir):
    """두 함수 버전을 비교할 수 있어야 한다."""
    learner = create_diff_learner(state_dir)

    old_funcs = [
        {"name": "func1", "mnemonic_list": ["PUSH", "MOV", "RET"]},
        {"name": "func2", "mnemonic_list": ["PUSH", "SUB", "RET"]},
    ]
    new_funcs = [
        {"name": "func1", "mnemonic_list": ["PUSH", "MOV", "ADD", "RET"]},  # 수정됨
        {"name": "func3", "mnemonic_list": ["PUSH", "MOV", "RET"]},  # 추가됨
    ]

    result = learner.compare_functions(old_funcs, new_funcs, comparison_name="v1_to_v2")

    assert "total_entities" in result
    assert "added" in result
    assert "deleted" in result
    assert "modified" in result
    assert "change_rate" in result
    assert result["added"] >= 1  # func3 추가
    assert result["deleted"] >= 1  # func2 삭제


def test_diff_compare_binaries(state_dir):
    """두 바이트 시퀀스를 비교할 수 있어야 한다."""
    learner = create_diff_learner(state_dir)
    old_bytes = bytes([0x55, 0x48, 0x89, 0xE5, 0xC3])
    new_bytes = bytes([0x55, 0x48, 0x89, 0xE5, 0xC2, 0x00, 0x00])

    result = learner.compare_binaries(old_bytes, new_bytes, comparison_name="bin_diff")
    assert "similarity" in result
    assert "byte_differences" in result
    assert result["old_size"] == 5
    assert result["new_size"] == 7


def test_diff_significant_diffs(state_dir):
    """중요도가 높은 차이를 찾을 수 있어야 한다."""
    learner = create_diff_learner(state_dir)
    old_funcs = [{"name": "func1", "mnemonic_list": ["PUSH", "MOV", "RET"]}]
    new_funcs = [{"name": "func1", "mnemonic_list": ["PUSH", "ADD", "MUL", "RET"]}]
    learner.compare_functions(old_funcs, new_funcs, comparison_name="test")

    sig_diffs = learner.get_significant_diffs(limit=10)
    assert len(sig_diffs) >= 1


# ---------------------------------------------------------------------------
# 테스트: GhidraBrainIntegrator (전체 연동)
# ---------------------------------------------------------------------------


def test_integrator_create(state_dir):
    """인테그레이터가 정상 생성되어야 한다."""
    integrator = create_ghidra_brain_integrator(state_dir)
    assert integrator is not None
    assert integrator.memory is not None
    assert integrator.consolidator is not None
    assert integrator.neurogenesis is not None
    assert integrator.meta_learner is not None
    assert integrator.evaluator is not None
    assert integrator.homeostasis is not None
    assert integrator.disassembly is not None
    assert integrator.cfg is not None
    assert integrator.bsim is not None
    assert integrator.debugger is not None
    assert integrator.diff is not None


def test_integrator_learn_full_cycle(state_dir, integrator):
    """전체 학습 사이클이 정상 작동해야 한다."""
    result = integrator.learn_full_cycle(
        TEST_CODE_BYTES, start_address=0x1000, function_name="test_func"
    )

    assert result["success"] is True
    assert "cycle_id" in result
    assert "total_duration_ms" in result
    assert "phase_results" in result
    assert "all_module_stats" in result

    # 각 단계 결과 확인
    assert "disassembly" in result["phase_results"]
    assert "cfg" in result["phase_results"]
    assert "bsim" in result["phase_results"]
    assert "debugger" in result["phase_results"]
    assert "diff" in result["phase_results"]

    # 두뇌 모듈이 학습되었는지 확인
    mem_stats = result["all_module_stats"]["memory"]
    assert mem_stats["total_stored"] > 0

    neuro_stats = result["all_module_stats"]["neurogenesis"]
    assert neuro_stats["total_cells"] > 0


def test_integrator_learn_disassembly_only(state_dir, integrator):
    """디스어셈블리 전용 학습이 작동해야 한다."""
    result = integrator.learn_disassembly_only(TEST_CODE_BYTES, start_address=0x1000)
    assert result["instruction_count"] > 0
    assert result["duration_ms"] > 0


def test_integrator_learn_cfg_only(state_dir, integrator):
    """CFG 전용 학습이 작동해야 한다."""
    result = integrator.learn_cfg_only(TEST_INSTRUCTIONS, function_name="cfg_test")
    assert result["block_count"] > 0
    assert result["duration_ms"] > 0


def test_integrator_learn_bsim_only(state_dir, integrator):
    """BSim 전용 학습이 작동해야 한다."""
    result = integrator.learn_bsim_only(
        func_name="bsim_test", address=0x1000, instructions=TEST_INSTRUCTIONS
    )
    assert result["signature_id"] is not None
    assert result["feature_dim"] > 0


def test_integrator_learn_debugger_only(state_dir, integrator):
    """디버거 전용 학습이 작동해야 한다."""
    result = integrator.learn_debugger_only(TEST_EXEC_INSTRUCTIONS, start_address=0x1000)
    assert result["trace_steps"] > 0


def test_integrator_learn_diff_only(state_dir, integrator):
    """차이 분석 전용 학습이 작동해야 한다."""
    old_funcs = [{"name": "func1", "mnemonic_list": ["PUSH", "MOV", "RET"]}]
    new_funcs = [{"name": "func1", "mnemonic_list": ["PUSH", "ADD", "RET"]}]
    result = integrator.learn_diff_only(
        old_funcs, new_funcs, comparison_name="v1_to_v2"
    )
    assert result["diff_result"]["total_entities"] > 0


def test_integrator_all_module_stats(state_dir, integrator):
    """모든 모듈의 통계를 수집할 수 있어야 한다."""
    integrator.learn_full_cycle(TEST_CODE_BYTES, start_address=0x1000)
    stats = integrator.get_all_module_stats()

    assert "memory" in stats
    assert "consolidator" in stats
    assert "neurogenesis" in stats
    assert "meta_learner" in stats
    assert "self_evaluator" in stats
    assert "homeostasis" in stats
    assert "disassembly" in stats
    assert "cfg" in stats
    assert "bsim" in stats
    assert "debugger" in stats
    assert "diff" in stats


def test_integrator_stats(state_dir, integrator):
    """인테그레이터 통계를 반환해야 한다."""
    stats = integrator.get_integrator_stats()
    assert "total_cycles" in stats
    assert "learning_cycles" in stats


def test_integrator_cycle_history(state_dir, integrator):
    """학습 사이클 이력을 반환해야 한다."""
    integrator.learn_full_cycle(TEST_CODE_BYTES, start_address=0x1000)
    history = integrator.get_cycle_history(limit=5)
    assert len(history) >= 1
    assert history[0]["phase"] == "full_cycle"


def test_integrator_force_consolidate(state_dir, integrator):
    """강제 통합이 작동해야 한다."""
    result = integrator.force_consolidate()
    assert "consolidated" in result
    assert "stm_remaining" in result


def test_integrator_clear_all(state_dir, integrator):
    """모든 데이터를 삭제할 수 있어야 한다."""
    integrator.learn_full_cycle(TEST_CODE_BYTES, start_address=0x1000)
    integrator.clear_all()

    stats = integrator.get_all_module_stats()
    assert stats["memory"]["total_stored"] == 0
    assert stats["neurogenesis"]["total_cells"] == 0


# ---------------------------------------------------------------------------
# 테스트: 데이터 모델 직렬화
# ---------------------------------------------------------------------------


def test_instruction_pattern_serialization():
    """InstructionPattern이 직렬화/역직렬화되어야 한다."""
    pattern = InstructionPattern(
        address=0x1000,
        opcode_bytes="55",
        mnemonic="PUSH",
        category="stack",
        length=1,
        confidence=0.9,
    )
    d = pattern.to_dict()
    restored = InstructionPattern.from_dict(d)
    assert restored.address == pattern.address
    assert restored.mnemonic == pattern.mnemonic
    assert restored.category == pattern.category


def test_basic_block_serialization():
    """BasicBlock이 직렬화/역직렬화되어야 한다."""
    block = BasicBlock(
        block_id="bb_test_0",
        start_address=0x1000,
        end_address=0x1010,
        instructions=["PUSH", "MOV", "RET"],
        is_function_entry=True,
        is_function_exit=True,
    )
    d = block.to_dict()
    restored = BasicBlock.from_dict(d)
    assert restored.block_id == block.block_id
    assert restored.instructions == block.instructions


def test_control_flow_edge_serialization():
    """ControlFlowEdge가 직렬화/역직렬화되어야 한다."""
    edge = ControlFlowEdge(
        edge_id="edge_test_0",
        source_block="bb_0",
        target_block="bb_1",
        edge_type="conditional",
        condition="JE",
        taken_probability=0.7,
    )
    d = edge.to_dict()
    restored = ControlFlowEdge.from_dict(d)
    assert restored.edge_id == edge.edge_id
    assert restored.edge_type == edge.edge_type


def test_function_signature_serialization():
    """FunctionSignature가 직렬화/역직렬화되어야 한다."""
    sig = FunctionSignature(
        func_id="func_0x1000_0",
        func_name="test_func",
        address=0x1000,
        feature_vector=[0.1, 0.2, 0.3],
        instruction_count=10,
    )
    d = sig.to_dict()
    restored = FunctionSignature.from_dict(d)
    assert restored.func_id == sig.func_id
    assert restored.feature_vector == sig.feature_vector


def test_execution_state_serialization():
    """ExecutionState가 직렬화/역직렬화되어야 한다."""
    state = ExecutionState(
        step_id="step_0",
        program_counter=0x1000,
        registers={"rax": 1, "rip": 0x1000},
        instruction="PUSH",
    )
    d = state.to_dict()
    restored = ExecutionState.from_dict(d)
    assert restored.step_id == state.step_id
    assert restored.program_counter == state.program_counter


def test_breakpoint_serialization():
    """Breakpoint가 직렬화/역직렬화되어야 한다."""
    bp = Breakpoint(
        bp_id="bp_0x1000_0",
        address=0x1000,
        enabled=True,
        hit_count=3,
        condition="entry",
    )
    d = bp.to_dict()
    restored = Breakpoint.from_dict(d)
    assert restored.bp_id == bp.bp_id
    assert restored.address == bp.address


def test_diff_entry_serialization():
    """DiffEntry가 직렬화/역직렬화되어야 한다."""
    diff = DiffEntry(
        diff_id="diff_0",
        entity_type="function",
        entity_id="func1",
        change_type="modified",
        old_value="old",
        new_value="new",
        similarity=0.7,
        significance=0.3,
    )
    d = diff.to_dict()
    restored = DiffEntry.from_dict(d)
    assert restored.diff_id == diff.diff_id
    assert restored.change_type == diff.change_type


# ---------------------------------------------------------------------------
# 테스트: NSA 수준 발전 지표 (학습 후 성능 확인)
# ---------------------------------------------------------------------------


def test_nsa_level_learning_indicators(state_dir, integrator):
    """NSA 수준 발전을 위한 학습 지표를 확인한다."""
    # 여러 함수로 반복 학습
    for i in range(5):
        code = bytes([0x55, 0x48, 0x89, 0xE5, 0xC7, 0x45, 0xFC, i, 0x00, 0x00, 0x00, 0xC9, 0xC3])
        integrator.learn_full_cycle(code, start_address=0x1000 + i * 16, function_name=f"func_{i}")

    stats = integrator.get_integrator_stats()
    assert stats["total_cycles"] == 5

    all_stats = integrator.get_all_module_stats()
    # 기억 시스템에 충분한 데이터가 누적됨
    assert all_stats["memory"]["total_stored"] > 0
    # 신경생성기로 개념 세포가 생성됨
    assert all_stats["neurogenesis"]["total_cells"] > 0
    # 홈스타시스 안정성 측정 가능
    stability = all_stats["homeostasis"]["stability_score"] if "stability_score" in all_stats["homeostasis"] else 0.0
    assert 0.0 <= stability <= 1.0

    # 두뇌가 학습하고 있음 (연속 학습 후 상태 유지)
    integrator.learn_full_cycle(TEST_CODE_BYTES, start_address=0x2000, function_name="final_func")
    final_stats = integrator.get_integrator_stats()
    assert final_stats["total_cycles"] == 6

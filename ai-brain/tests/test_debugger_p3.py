"""P3 실행 상태 모델링 테스트 (Virtual CPU State, 조건부 브레이크포인트, Step Into/Over/Out)."""

import tempfile

from brain_engine.ghidra_learning.debugger_learner import (
    VirtualCPUState,
    create_debugger_learner,
)


def test_virtual_cpu_state_defaults() -> None:
    """VirtualCPUState가 기본값으로 초기화된다."""
    cpu = VirtualCPUState()
    assert cpu.rip == 0
    assert cpu.registers["rax"] == 0
    assert cpu.registers["rip"] == 0
    assert cpu.eflags["ZF"] is False
    assert cpu.step_count == 0


def test_virtual_cpu_read_write_memory() -> None:
    """가상 메모리 읽기/쓰기가 정상 동작한다."""
    cpu = VirtualCPUState()
    cpu.write_memory(0x1000, 0x12345678, size=4)
    assert cpu.read_memory(0x1000, size=4) == 0x12345678
    assert cpu.memory_access_log[0x1000] == 2  # 쓰기 1회 + 읽기 1회


def test_virtual_cpu_flags() -> None:
    """EFLAGS 업데이트가 정상 동작한다."""
    cpu = VirtualCPUState()
    cpu.update_flags_from_result(0, operand_size=32)
    assert cpu.get_flag("ZF") is True
    assert cpu.get_flag("SF") is False

    cpu.update_flags_from_result(0x80000000, operand_size=32)
    assert cpu.get_flag("SF") is True
    assert cpu.get_flag("ZF") is False


def test_debugger_creates_virtual_cpu() -> None:
    """DebuggerLearner가 가상 CPU 상태를 보유한다."""
    with tempfile.TemporaryDirectory() as td:
        dbg = create_debugger_learner(td)
        assert dbg.virtual_cpu is not None
        assert dbg.virtual_cpu.rip == 0x1000


def test_step_updates_virtual_cpu() -> None:
    """step 호출 시 가상 CPU 상태가 업데이트된다."""
    with tempfile.TemporaryDirectory() as td:
        dbg = create_debugger_learner(td)
        state = dbg.step("MOV", 0x401000, registers={"rax": 0x41})
        assert state.program_counter == 0x401000
        assert dbg.virtual_cpu.rip == 0x401000
        assert dbg.virtual_cpu.registers["rax"] == 0x41
        assert dbg.virtual_cpu.step_count == 1


def test_condition_evaluation_register_eq() -> None:
    """레지스터 == 값 조건이 평가된다."""
    with tempfile.TemporaryDirectory() as td:
        dbg = create_debugger_learner(td)
        dbg.virtual_cpu.registers["rax"] = 0x41
        assert dbg.evaluate_condition("rax == 0x41") is True
        assert dbg.evaluate_condition("rax == 0x42") is False


def test_condition_evaluation_memory() -> None:
    """memory[] 조건이 평가된다."""
    with tempfile.TemporaryDirectory() as td:
        dbg = create_debugger_learner(td)
        dbg.virtual_cpu.write_memory(0x2000, 0x41, size=1)
        assert dbg.evaluate_condition("memory[0x2000] == 0x41") is True
        assert dbg.evaluate_condition("memory[0x2000] != 0x42") is True


def test_condition_evaluation_flag() -> None:
    """플래그 조건이 평가된다."""
    with tempfile.TemporaryDirectory() as td:
        dbg = create_debugger_learner(td)
        dbg.virtual_cpu.set_flag("ZF", True)
        assert dbg.evaluate_condition("zf == 1") is True
        assert dbg.evaluate_condition("zf == 0") is False


def test_condition_evaluation_compound() -> None:
    """AND/OR 복합 조건이 평가된다."""
    with tempfile.TemporaryDirectory() as td:
        dbg = create_debugger_learner(td)
        dbg.virtual_cpu.registers["rax"] = 0x41
        dbg.virtual_cpu.set_flag("ZF", True)
        assert dbg.evaluate_condition("rax == 0x41 AND zf == 1") is True
        assert dbg.evaluate_condition("rax == 0x42 AND zf == 1") is False
        assert dbg.evaluate_condition("rax == 0x42 OR zf == 1") is True


def test_conditional_breakpoint_hit() -> None:
    """조건부 브레이크포인트가 조건 불만족 시 히트하지 않는다."""
    with tempfile.TemporaryDirectory() as td:
        dbg = create_debugger_learner(td)
        dbg.add_breakpoint(0x401000, condition="rax == 0x41")
        # rax=0x42 -> 조건 불만족, 히트 안 함
        state = dbg.step("MOV", 0x401000, registers={"rax": 0x42})
        assert state.program_counter == 0x401000
        bp = dbg.get_breakpoints()[0]
        assert bp["hit_count"] == 0

        # rax=0x41 -> 조건 만족, 히트
        state = dbg.step("MOV", 0x401000, registers={"rax": 0x41})
        bp = dbg.get_breakpoints()[0]
        assert bp["hit_count"] == 1


def test_step_into_over_out() -> None:
    """step_into/step_over/step_out이 정상 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        dbg = create_debugger_learner(td)

        s1 = dbg.step_into("MOV", 0x401000, registers={"rax": 1})
        assert s1.program_counter == 0x401000

        s2 = dbg.step_over("CALL", 0x401005)
        assert s2.program_counter == 0x401005

        s3 = dbg.step_out()
        assert s3 is not None
        assert s3.instruction == "RET"


def test_get_set_register_memory() -> None:
    """레지스터/메모리 get/set이 정상 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        dbg = create_debugger_learner(td)
        dbg.set_register("rax", 0xdeadbeef)
        assert dbg.get_virtual_cpu_state()["registers"]["rax"] == 0xdeadbeef

        dbg.set_memory(0x3000, 0x42, size=1)
        cpu_state = dbg.get_virtual_cpu_state()
        assert cpu_state["memory"]["0x3000"] == 0x42


def test_clear_resets_virtual_cpu() -> None:
    """clear 호출 시 가상 CPU도 초기화된다."""
    with tempfile.TemporaryDirectory() as td:
        dbg = create_debugger_learner(td)
        dbg.step("MOV", 0x401000, registers={"rax": 0x99})
        assert dbg.virtual_cpu.registers["rax"] == 0x99

        dbg.clear()
        assert dbg.virtual_cpu.registers["rax"] == 0
        assert dbg.virtual_cpu.rip == 0x1000


def test_debugger_has_batch_write() -> None:
    """모든 Ghidra 학습기가 _mark_dirty/flush/get_adaptable_params/adapt_params를 가진다."""
    with tempfile.TemporaryDirectory() as td:
        dbg = create_debugger_learner(td)
        assert hasattr(dbg, "_mark_dirty")
        assert hasattr(dbg, "flush")
        assert hasattr(dbg, "get_adaptable_params")
        assert hasattr(dbg, "adapt_params")
        params = dbg.get_adaptable_params()
        assert isinstance(params, dict)
        adapted = dbg.adapt_params({"max_breakpoints_scale": 2.0})
        assert adapted["adapted"] is True

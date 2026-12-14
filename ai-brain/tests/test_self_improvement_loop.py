#!/usr/bin/env python3
"""
자기발전 학습 루프 (Self-Improvement Loop) 테스트 - P2

SelfEvaluator → MetaLearner → 각 Ghidra 학습기 파라미터 재적응 →
재학습 → SelfEvaluator 재평가 순환 구조를 검증한다.

순수 Python, CPU-only, 서버/외부 API 불필요.
"""

from __future__ import annotations

import tempfile

from brain_engine.ghidra_learning.ghidra_brain_integrator import (
    create_ghidra_brain_integrator,
)
from brain_engine.self_learning import (
    create_meta_learner,
    create_self_evaluator,
)

# ---------------------------------------------------------------------------
# 테스트: SelfEvaluator 개선 컨텍스트
# ---------------------------------------------------------------------------


def test_evaluator_improvement_context_normal() -> None:
    """정상 성능 시 개선 컨텍스트가 생성되어야 한다."""
    with tempfile.TemporaryDirectory() as td:
        ev = create_self_evaluator(td)
        for _ in range(10):
            ev.record_inference(confidence=0.9, latency_ms=10.0, error=False, feedback="correct")

        ctx = ev.get_improvement_context()
        assert "overall_score" in ctx
        assert "degraded" in ctx
        assert "suggested_meta_lr" in ctx
        assert "suggested_confidence_threshold" in ctx
        assert 0.0 <= ctx["overall_score"] <= 1.0
        assert ctx["degraded"] is False


def test_evaluator_improvement_context_degraded() -> None:
    """성능 저하 시 개선 컨텍스트가 더 높은 메타 학습률을 제안해야 한다."""
    with tempfile.TemporaryDirectory() as td:
        ev = create_self_evaluator(
            td, performance_threshold=0.6, degradation_patience=1,
            performance_window=10,  # 스냅샷을 자주 생성하여 streak 누적
        )
        for _ in range(25):
            ev.record_inference(confidence=0.2, latency_ms=200.0, error=True, feedback="incorrect")

        ctx = ev.get_improvement_context()
        assert ctx["degraded"] is True
        assert ctx["suggested_meta_lr"] > 0.1  # 성능 저하 시 높은 학습률
        assert ctx["degradation_streak"] >= 1


# ---------------------------------------------------------------------------
# 테스트: MetaLearner 적응 from evaluation
# ---------------------------------------------------------------------------


def test_meta_learner_adapt_from_evaluation_degraded() -> None:
    """성능 저하 시 메타학습기가 메타 파라미터를 재적응해야 한다."""
    with tempfile.TemporaryDirectory() as td:
        meta = create_meta_learner(td)
        initial_lr = meta.meta_lr

        ctx = {
            "overall_score": 0.3,
            "degraded": True,
            "degradation_streak": 5,
            "suggested_meta_lr": 0.3,
            "suggested_confidence_threshold": 0.3,
            "suggested_adaptation_rate": 0.5,
        }

        result = meta.adapt_from_evaluation(ctx)
        assert result["adapted"] is True
        assert result["meta_lr"] >= initial_lr  # 성능 저하 시 학습률 증가 또는 유지
        assert result["degraded"] is True
        assert "param_changes" in result
        assert "message" in result


def test_meta_learner_adapt_from_evaluation_normal() -> None:
    """정상 성능 시 메타학습기가 메타 파라미터를 서서히 낮춰야 한다."""
    with tempfile.TemporaryDirectory() as td:
        meta = create_meta_learner(td)
        initial_lr = meta.meta_lr

        ctx = {
            "overall_score": 0.9,
            "degraded": False,
            "degradation_streak": 0,
            "suggested_meta_lr": 0.1,
            "suggested_confidence_threshold": 0.5,
            "suggested_adaptation_rate": 0.2,
        }

        result = meta.adapt_from_evaluation(ctx)
        assert result["adapted"] is True
        assert result["meta_lr"] <= initial_lr  # 정상 성능 시 학습률 감소 또는 유지


# ---------------------------------------------------------------------------
# 테스트: 각 Ghidra 학습기 파라미터 적응
# ---------------------------------------------------------------------------


def test_disassembly_adapt_params() -> None:
    """DisassemblyLearner가 메타 파라미터를 적응해야 한다."""
    with tempfile.TemporaryDirectory() as td:
        from brain_engine.ghidra_learning.disassembly_learner import (
            create_disassembly_learner,
        )

        disasm = create_disassembly_learner(td)

        result = disasm.adapt_params(
            {"confidence_threshold": 0.3, "exploration_rate": 0.3}
        )
        assert result["adapted"] is True
        assert result["current_params"]["confidence_threshold"] == 0.3
        assert "changes" in result
        assert "confidence_threshold" in result["changes"]


def test_cfg_adapt_params() -> None:
    """CFGLearner가 메타 파라미터를 적응해야 한다."""
    with tempfile.TemporaryDirectory() as td:
        from brain_engine.ghidra_learning.cfg_learner import create_cfg_learner

        cfg = create_cfg_learner(td)
        initial = cfg.get_adaptable_params()

        result = cfg.adapt_params({"memory_weight": 0.8, "exploration_rate": 0.3})
        assert result["adapted"] is True
        assert result["current_params"]["max_blocks_scale"] > initial["max_blocks_scale"]


def test_bsim_adapt_params() -> None:
    """BSimLearner가 메타 파라미터를 적응해야 한다."""
    with tempfile.TemporaryDirectory() as td:
        from brain_engine.ghidra_learning.bsim_learner import create_bsim_learner

        bsim = create_bsim_learner(td)

        result = bsim.adapt_params(
            {"confidence_threshold": 0.4, "adaptation_rate": 0.4}
        )
        assert result["adapted"] is True
        assert result["current_params"]["similarity_threshold"] == 0.4


def test_debugger_adapt_params() -> None:
    """DebuggerLearner가 메타 파라미터를 적응해야 한다."""
    with tempfile.TemporaryDirectory() as td:
        from brain_engine.ghidra_learning.debugger_learner import (
            create_debugger_learner,
        )

        dbg = create_debugger_learner(td)
        initial = dbg.get_adaptable_params()

        result = dbg.adapt_params({"memory_weight": 0.8, "exploration_rate": 0.3})
        assert result["adapted"] is True
        assert result["current_params"]["max_breakpoints_scale"] > initial["max_breakpoints_scale"]


def test_diff_adapt_params() -> None:
    """DiffLearner가 메타 파라미터를 적응해야 한다."""
    with tempfile.TemporaryDirectory() as td:
        from brain_engine.ghidra_learning.diff_learner import create_diff_learner

        diff = create_diff_learner(td)

        result = diff.adapt_params(
            {"confidence_threshold": 0.4, "memory_weight": 0.8}
        )
        assert result["adapted"] is True
        assert result["current_params"]["diff_threshold"] == 0.4


# ---------------------------------------------------------------------------
# 테스트: GhidraBrainIntegrator 자기발전 사이클
# ---------------------------------------------------------------------------


def test_integrator_self_improvement_cycle() -> None:
    """인테그레이터가 자기발전 사이클을 실행해야 한다."""
    with tempfile.TemporaryDirectory() as td:
        integrator = create_ghidra_brain_integrator(td)

        # 성능 저하 데이터 기록
        for _ in range(30):
            integrator.evaluator.record_inference(
                confidence=0.2, latency_ms=200.0, error=True, feedback="incorrect"
            )

        result = integrator.run_self_improvement_cycle()
        assert result["success"] is True
        assert result["cycle_id"].startswith("self_improve_")
        assert "total_duration_ms" in result
        assert "evaluation_context" in result
        assert "meta_adaptation" in result
        assert "adaptation_results" in result
        assert "re_learning" in result
        assert "consolidation" in result

        # 메타 적응이 발생했는지 확인
        assert result["meta_adaptation"]["adapted"] is True

        # 각 학습기 적응 결과가 있어야 함
        for learner_name in ["disassembly", "cfg", "bsim", "debugger", "diff"]:
            assert learner_name in result["adaptation_results"]
            assert result["adaptation_results"][learner_name]["adapted"] is True


def test_integrator_self_improvement_stats() -> None:
    """자기발전 사이클 통계가 누적되어야 한다."""
    with tempfile.TemporaryDirectory() as td:
        integrator = create_ghidra_brain_integrator(td)

        # 초기 통계
        stats = integrator.get_self_improvement_stats()
        assert stats["self_improvement_cycles"] == 0

        # 사이클 실행
        for _ in range(10):
            integrator.evaluator.record_inference(
                confidence=0.2, latency_ms=200.0, error=True, feedback="incorrect"
            )
        integrator.run_self_improvement_cycle()

        stats = integrator.get_self_improvement_stats()
        assert stats["self_improvement_cycles"] == 1
        assert "meta_params" in stats
        assert "evaluator_stats" in stats


def test_integrator_multiple_improvement_cycles() -> None:
    """여러 사이클 실행 후 메타 파라미터가 진화해야 한다."""
    with tempfile.TemporaryDirectory() as td:
        integrator = create_ghidra_brain_integrator(td)

        for _cycle in range(3):
            # 성능 저하 시뮬레이션
            for _ in range(20):
                integrator.evaluator.record_inference(
                    confidence=0.3, latency_ms=150.0, error=True, feedback="incorrect"
                )
            result = integrator.run_self_improvement_cycle()
            assert result["success"] is True

        stats = integrator.get_self_improvement_stats()
        assert stats["self_improvement_cycles"] == 3


# ---------------------------------------------------------------------------
# 테스트: 배치 쓰기 (모든 학습기)
# ---------------------------------------------------------------------------


def test_all_learners_have_batch_write() -> None:
    """모든 Ghidra 학습기가 _mark_dirty와 flush를 가져야 한다."""
    with tempfile.TemporaryDirectory() as td:
        from brain_engine.ghidra_learning.bsim_learner import create_bsim_learner
        from brain_engine.ghidra_learning.cfg_learner import create_cfg_learner
        from brain_engine.ghidra_learning.debugger_learner import (
            create_debugger_learner,
        )
        from brain_engine.ghidra_learning.diff_learner import create_diff_learner
        from brain_engine.ghidra_learning.disassembly_learner import (
            create_disassembly_learner,
        )

        learners = {
            "disassembly": create_disassembly_learner(td),
            "cfg": create_cfg_learner(td),
            "bsim": create_bsim_learner(td),
            "debugger": create_debugger_learner(td),
            "diff": create_diff_learner(td),
        }

        for name, learner in learners.items():
            assert hasattr(learner, "_mark_dirty"), f"{name} missing _mark_dirty"
            assert hasattr(learner, "flush"), f"{name} missing flush"
            assert hasattr(learner, "get_adaptable_params"), f"{name} missing get_adaptable_params"
            assert hasattr(learner, "adapt_params"), f"{name} missing adapt_params"

            # flush 호출이 오류 없이 작동해야 함
            learner.flush()


__all__ = [
    "test_evaluator_improvement_context_normal",
    "test_evaluator_improvement_context_degraded",
    "test_meta_learner_adapt_from_evaluation_degraded",
    "test_meta_learner_adapt_from_evaluation_normal",
    "test_disassembly_adapt_params",
    "test_cfg_adapt_params",
    "test_bsim_adapt_params",
    "test_debugger_adapt_params",
    "test_diff_adapt_params",
    "test_integrator_self_improvement_cycle",
    "test_integrator_self_improvement_stats",
    "test_integrator_multiple_improvement_cycles",
    "test_all_learners_have_batch_write",
]

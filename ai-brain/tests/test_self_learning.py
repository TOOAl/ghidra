#!/usr/bin/env python3
"""
자기발전형 두뇌 학습 시스템 테스트

memory_system, consolidation, neurogenesis, meta_learner, self_evaluator,
homeostasis 모듈을 테스트한다.
순수 Python, CPU-only, 외부 네트워크 호출 없음.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 상위 디렉토리를 sys.path에 추가
_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from brain_engine.self_learning import (  # noqa: E402
    create_consolidator,
    create_homeostatic_plasticity,
    create_memory_system,
    create_meta_learner,
    create_neurogenesis,
    create_self_evaluator,
)
from brain_engine.semantic_memory import SemanticMemory  # noqa: E402

# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_state_dir(tmp_path: Path) -> Path:
    """임시 상태 디렉토리를 반환한다."""
    d = tmp_path / "state"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def semantic_memory(tmp_state_dir: Path) -> SemanticMemory:
    """SemanticMemory 인스턴스를 반환한다."""
    return SemanticMemory(state_dir=tmp_state_dir)


# ---------------------------------------------------------------------------
# MultiTimescaleMemory 테스트
# ---------------------------------------------------------------------------


def test_memory_store_and_recall(tmp_state_dir: Path) -> None:
    """기억 저장 및 회상이 정상 작동해야 한다."""
    mem = create_memory_system(tmp_state_dir)
    item_id = mem.store(
        content="금융위기 리먼브라더스 파산 위기",
        source="wiki",
        importance=0.9,
        tags=["금융위기", "리먼"],
    )
    assert item_id is not None

    results = mem.recall("금융위기 리먼브라더스", top_k=3)
    assert len(results) >= 1
    assert results[0]["item_id"] == item_id
    assert results[0]["source"] == "stm"


def test_memory_stm_capacity(tmp_state_dir: Path) -> None:
    """단기 기억 용량 제한이 정상 작동해야 한다."""
    mem = create_memory_system(tmp_state_dir, stm_capacity=3)
    for _i in range(5):
        mem.store(
            content=f"테스트 기억 {_i}",
            source="test",
            importance=0.5,
        )
    assert len(mem._stm) <= 3  # noqa: SLF001


def test_memory_consolidate(tmp_state_dir: Path) -> None:
    """기억 통합이 정상 작동해야 한다."""
    mem = create_memory_system(tmp_state_dir, consolidate_interval=2)
    mem.store("중요한 지식 A", source="wiki", importance=0.9)
    mem.store("중요한 지식 B", source="wiki", importance=0.8)
    result = mem.consolidate()
    assert "promoted" in result
    assert "forgotten" in result
    assert "message" in result


def test_memory_stats(tmp_state_dir: Path) -> None:
    """기억 통계가 정상 반환되어야 한다."""
    mem = create_memory_system(tmp_state_dir)
    mem.store("테스트", source="test", importance=0.7)
    stats = mem.get_stats()
    assert "stm_count" in stats
    assert "stm_capacity" in stats
    assert "consolidation_count" in stats


# ---------------------------------------------------------------------------
# WakeSleepConsolidator 테스트
# ---------------------------------------------------------------------------


def test_consolidator_wake_and_sleep(tmp_state_dir: Path) -> None:
    """위-수면 사이클이 정상 작동해야 한다."""
    cons = create_consolidator(tmp_state_dir, wake_threshold=3)
    for i in range(3):
        cons.wake_experience(
            content=f"경험 {i}",
            source="test",
            importance=0.6,
        )
    status = cons.get_cycle_status()
    assert "current_phase" in status
    assert "wake_count" in status


def test_consolidator_force_consolidate(tmp_state_dir: Path) -> None:
    """강제 통합이 정상 작동해야 한다."""
    cons = create_consolidator(tmp_state_dir)
    cons.wake_experience("통합 테스트 내용", source="test", importance=0.9)
    result = cons.force_consolidate()
    assert "consolidated" in result
    assert "message" in result


# ---------------------------------------------------------------------------
# ConceptCellNeurogenesis 테스트
# ---------------------------------------------------------------------------


def test_neurogenesis_create_and_freeze_cell(tmp_state_dir: Path) -> None:
    """개념 세포 생성 및 동결이 정상 작동해야 한다."""
    neuro = create_neurogenesis(tmp_state_dir)
    cell = neuro.create_cell("금융위기", tags=["금융", "위기"])
    assert cell.concept_name == "금융위기"
    assert cell.frozen is False

    # 동결
    assert neuro.freeze_cell(cell.cell_id) is True
    assert neuro.get_cell(cell.cell_id).frozen is True


def test_neurogenesis_learn(tmp_state_dir: Path) -> None:
    """개념 세포 학습이 정상 작동해야 한다."""
    neuro = create_neurogenesis(tmp_state_dir)
    result = neuro.learn(
        concept_name="테스트개념",
        input_features={"특성1": 0.8, "특성2": 0.3},
        outcome="success",
        confidence=0.9,
    )
    assert result["updated"] is True
    assert result["confidence"] > 0
    assert result["sample_count"] == 1


def test_neurogenesis_ensemble_predict(tmp_state_dir: Path) -> None:
    """개념 세포 앙상블 예측이 정상 작동해야 한다."""
    neuro = create_neurogenesis(tmp_state_dir)
    neuro.learn("금융", {"특성": 0.8}, "success", 0.9)
    neuro.learn("의료", {"특성": 0.2}, "success", 0.8)
    results = neuro.ensemble_predict("금융위기", top_k=2)
    assert len(results) <= 2
    if results:
        assert "concept_name" in results[0]
        assert "score" in results[0]


def test_neurogenesis_stats(tmp_state_dir: Path) -> None:
    """신경생성기 통계가 정상 반환되어야 한다."""
    neuro = create_neurogenesis(tmp_state_dir)
    neuro.create_cell("개념A")
    neuro.create_cell("개념B")
    stats = neuro.get_stats()
    assert "total_cells" in stats
    assert "frozen_cells" in stats
    assert "active_cells" in stats


# ---------------------------------------------------------------------------
# MetaLearner 테스트
# ---------------------------------------------------------------------------


def test_meta_learner_adapt_few_shot(tmp_state_dir: Path) -> None:
    """Few-shot 적응이 정상 작동해야 한다."""
    meta = create_meta_learner(tmp_state_dir)
    support = [
        {"outcome": "success", "confidence": 0.9},
        {"outcome": "failure", "confidence": 0.3},
        {"outcome": "success", "confidence": 0.8},
    ]
    result = meta.adapt_few_shot(
        task_type="sentiment",
        support_examples=support,
        current_params={"learning_rate": 0.1, "confidence_threshold": 0.5},
    )
    assert result["adapted"] is True
    assert "adapted_params" in result
    assert "avg_performance" in result


def test_meta_learner_transfer_knowledge(tmp_state_dir: Path) -> None:
    """지식 전이가 정상 작동해야 한다."""
    meta = create_meta_learner(tmp_state_dir)
    # 소스 작업 경험 기록
    meta.adapt_few_shot(
        task_type="source_task",
        support_examples=[{"outcome": "success", "confidence": 0.9}],
        current_params={"learning_rate": 0.1},
    )
    result = meta.transfer_knowledge(
        source_task_type="source_task",
        target_task_type="target_task",
        source_params={"learning_rate": 0.1, "confidence_threshold": 0.5},
    )
    assert "transferred_params" in result
    assert "transfer_weight" in result


def test_meta_learner_needs_adaptation(tmp_state_dir: Path) -> None:
    """적응 필요 판단이 정상 작동해야 한다."""
    meta = create_meta_learner(tmp_state_dir)
    # 먼저 경험 기록
    meta.adapt_few_shot(
        task_type="test_task",
        support_examples=[{"outcome": "success", "confidence": 0.9}],
        current_params={"learning_rate": 0.1},
    )
    need, reason = meta.needs_adaptation("test_task", 0.2)
    assert need is True  # 성능이 평균보다 훨씬 낮음


def test_meta_learner_stats(tmp_state_dir: Path) -> None:
    """메타학습기 통계가 정상 반환되어야 한다."""
    meta = create_meta_learner(tmp_state_dir)
    stats = meta.get_stats()
    assert "meta_params" in stats
    assert "meta_update_count" in stats
    assert "total_adaptations" in stats


# ---------------------------------------------------------------------------
# SelfEvaluator 테스트
# ---------------------------------------------------------------------------


def test_self_evaluator_record_and_stats(tmp_state_dir: Path) -> None:
    """추론 기록 및 통계가 정상 작동해야 한다."""
    eval = create_self_evaluator(tmp_state_dir)
    for _i in range(5):
        eval.record_inference(
            confidence=0.8,
            latency_ms=10.0,
            error=False,
            feedback="correct",
        )
    stats = eval.get_stats()
    assert stats["total_inferences"] == 5
    assert stats["total_feedback"] == 5
    assert stats["positive_feedback"] == 5


def test_self_evaluator_detect_degradation(tmp_state_dir: Path) -> None:
    """성능 저하 감지가 정상 작동해야 한다."""
    eval = create_self_evaluator(
        tmp_state_dir, performance_threshold=0.8, performance_window=10
    )
    # 성능 스냅샷 생성 임계치(10회) 이상 기록
    for _ in range(12):
        eval.record_inference(confidence=0.3, latency_ms=100.0, error=True)
    result = eval.detect_degradation()
    assert "degraded" in result
    assert "reason" in result


def test_self_evaluator_suggest_improvements(tmp_state_dir: Path) -> None:
    """개선 제안이 정상 작동해야 한다."""
    eval = create_self_evaluator(tmp_state_dir, performance_window=10)
    # 메모리 용량 임계치 초과로 개선 제안 트리거
    suggestions = eval.suggest_improvements(
        memory_stats={"stm_count": 95, "stm_capacity": 100}
    )
    assert len(suggestions) >= 1
    assert suggestions[0]["category"] == "memory"


# ---------------------------------------------------------------------------
# HomeostaticPlasticity 테스트
# ---------------------------------------------------------------------------


def test_homeostasis_add_and_update(tmp_state_dir: Path) -> None:
    """시냅스 추가 및 Hebbian 업데이트가 정상 작동해야 한다."""
    hp = create_homeostatic_plasticity(tmp_state_dir)
    hp.set_neuron_activity("n1", 1.0)
    hp.set_neuron_activity("n2", 1.0)
    syn_id = hp.add_synapse("n1", "n2", "excitatory", 0.5)
    new_w = hp.hebbian_update("n1", "n2", syn_id)
    assert new_w > 0.5  # Hebbian 학습으로 가중치 증가


def test_homeostasis_adjust(tmp_state_dir: Path) -> None:
    """홈스타시스 조정이 정상 작동해야 한다."""
    hp = create_homeostatic_plasticity(tmp_state_dir)
    hp.set_neuron_activity("n1", 1.0)
    hp.set_neuron_activity("n2", 1.0)
    hp.add_synapse("n1", "n2", "excitatory", 0.5)
    result = hp.homeostatic_adjust()
    assert "adjusted_synapses" in result
    assert "total_synapses" in result


def test_homeostasis_stability(tmp_state_dir: Path) -> None:
    """네트워크 안정성 평가가 정상 작동해야 한다."""
    hp = create_homeostatic_plasticity(tmp_state_dir)
    stability = hp.get_network_stability()
    assert "stability_score" in stability
    assert "is_stable" in stability


def test_homeostasis_stats(tmp_state_dir: Path) -> None:
    """가소성기 통계가 정상 반환되어야 한다."""
    hp = create_homeostatic_plasticity(tmp_state_dir)
    stats = hp.get_stats()
    assert "total_synapses" in stats
    assert "hebbian_updates" in stats
    assert "homeostasis_updates" in stats


# ---------------------------------------------------------------------------
# 통합 테스트: 전체 자기발전 루프
# ---------------------------------------------------------------------------


def test_full_self_learning_loop(tmp_state_dir: Path) -> None:
    """전체 자기발전 루프가 엔드투엔드로 정상 작동해야 한다."""
    # 1. 기억 시스템 생성
    mem = create_memory_system(tmp_state_dir)
    # 2. 통합기 생성
    cons = create_consolidator(tmp_state_dir, wake_threshold=3)
    # 3. 신경생성기 생성
    neuro = create_neurogenesis(tmp_state_dir, mem.get_semantic_memory())
    # 4. 메타학습기 생성
    meta = create_meta_learner(tmp_state_dir)
    # 5. 자기평가기 생성
    eval = create_self_evaluator(tmp_state_dir)
    # 6. 가소성기 생성
    hp = create_homeostatic_plasticity(tmp_state_dir)

    # 7. 경험 누적 및 학습
    for i in range(5):
        # 기억 저장
        mem.store(f"경험 {i}", source="test", importance=0.7)
        # 위상 경험
        cons.wake_experience(f"경험 {i}", source="test", importance=0.7)
        # 개념 세포 학습
        neuro.learn(
            concept_name=f"개념{i % 3}",
            input_features={"f": 0.8},
            outcome="success",
            confidence=0.8,
        )
        # 메타학습 적응
        meta.adapt_few_shot(
            task_type="sentiment",
            support_examples=[{"outcome": "success", "confidence": 0.8}],
            current_params={"learning_rate": 0.1, "confidence_threshold": 0.5},
        )
        # 추론 기록
        eval.record_inference(confidence=0.8, latency_ms=10.0, feedback="correct")

    # 8. 수명 통합
    cons.force_consolidate()

    # 9. 전체 상태 확인
    mem_stats = mem.get_stats()
    cons_status = cons.get_cycle_status()
    neuro_stats = neuro.get_stats()
    meta_stats = meta.get_stats()
    eval_stats = eval.get_stats()
    hp_stats = hp.get_stats()

    assert mem_stats["stm_count"] >= 0
    assert cons_status["total_wake_items"] >= 5
    assert neuro_stats["total_cells"] >= 1
    assert meta_stats["total_adaptations"] >= 5
    assert eval_stats["total_inferences"] == 5
    assert hp_stats["total_synapses"] >= 0

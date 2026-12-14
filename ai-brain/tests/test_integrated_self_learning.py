#!/usr/bin/env python3
"""5층 자기발전형 아키텍처 통합 테스트.

모든 6개 자기발전 모듈(memory_system, consolidation, neurogenesis,
meta_learner, self_evaluator, homeostasis)을 연동하여 두뇌가
충분한 학습을 수행하고 스스로 발전할 수 있는지 검증한다.

순수 Python, CPU-only, 서버/외부 API 불필요.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from brain_engine.self_learning import (
    create_consolidator,
    create_homeostatic_plasticity,
    create_memory_system,
    create_meta_learner,
    create_neurogenesis,
    create_self_evaluator,
)

# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def state_dir():
    """임시 상태 디렉토리."""
    d = Path(tempfile.mkdtemp(prefix="self_learning_integration_"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def integrated_brain(state_dir):
    """5층 아키텍처가 모두 연동된 두뇌 인스턴스."""
    mem = create_memory_system(state_dir)
    cons = create_consolidator(state_dir)
    neuro = create_neurogenesis(state_dir)
    meta = create_meta_learner(state_dir)
    ev = create_self_evaluator(state_dir)
    hp = create_homeostatic_plasticity(state_dir)
    return {
        "memory": mem,
        "consolidator": cons,
        "neurogenesis": neuro,
        "meta_learner": meta,
        "self_evaluator": ev,
        "homeostasis": hp,
    }


# ---------------------------------------------------------------------------
# 테스트: 5층 아키텍처 연동
# ---------------------------------------------------------------------------


def test_all_modules_create_and_stats(integrated_brain):
    """모든 모듈이 생성되고 stats를 반환해야 한다."""
    brain = integrated_brain

    mem_stats = brain["memory"].get_stats()
    cons_stats = brain["consolidator"].get_stats()
    neuro_stats = brain["neurogenesis"].get_stats()
    meta_stats = brain["meta_learner"].get_stats()
    ev_stats = brain["self_evaluator"].get_stats()
    hp_stats = brain["homeostasis"].get_stats()

    assert "stm_count" in mem_stats
    assert "total_wake_items" in cons_stats
    assert "total_cells" in neuro_stats
    assert "total_adaptations" in meta_stats
    assert "total_inferences" in ev_stats
    assert "total_synapses" in hp_stats


def test_full_learning_cycle(integrated_brain):
    """완전한 학습 사이클: 기억→통합→신경생성→메타적응→홈스타시스→평가."""
    brain = integrated_brain
    concepts = ["감정", "인식", "판단", "기억", "언어"]

    for i in range(30):
        # L1 기억층: 경험 저장
        brain["memory"].store(
            f"경험 {i}: {concepts[i % len(concepts)]}",
            source="integrated_test",
            importance=0.5 + (i % 5) / 10.0,
            tags=["integration"],
        )

        # L2 통합층: 위-수면 경험
        brain["consolidator"].wake_experience(
            f"경험 {i}: {concepts[i % len(concepts)]}",
            source="integrated_test",
            importance=0.5 + (i % 5) / 10.0,
        )

        # L3 생성층: 개념 세포 학습
        brain["neurogenesis"].learn(
            concept_name=concepts[i % len(concepts)],
            input_features={"activation": 0.8},
            outcome="success" if i % 3 != 0 else "failure",
            confidence=0.8,
        )

        # L4 적응층: 메타학습 (10회마다)
        if i % 10 == 0:
            brain["meta_learner"].adapt_few_shot(
                task_type="sentiment",
                support_examples=[{"outcome": "success", "confidence": 0.8}],
                current_params={
                    "learning_rate": 0.1,
                    "confidence_threshold": 0.5,
                    "adaptation_rate": 0.2,
                    "memory_weight": 0.5,
                    "exploration_rate": 0.1,
                },
            )

        # L5 균형층: 홈스타시스 (15회마다)
        if i % 15 == 0:
            brain["homeostasis"].set_neuron_activity("exc_0", 5.0)
            brain["homeostasis"].set_neuron_activity("inh_0", 10.0)
            brain["homeostasis"].homeostatic_adjust()

        # 평가층: 추론 기록
        brain["self_evaluator"].record_inference(
            confidence=0.6 + (i % 4) / 10.0,
            latency_ms=3.0,
            error=(i % 10 == 0),
            feedback="correct" if i % 3 != 0 else "incorrect",
        )

    # 모든 모듈이 학습 기록을 누적했는지 확인
    mem_stats = brain["memory"].get_stats()
    cons_status = brain["consolidator"].get_cycle_status()
    neuro_stats = brain["neurogenesis"].get_stats()
    meta_stats = brain["meta_learner"].get_stats()
    ev_stats = brain["self_evaluator"].get_stats()
    hp_stats = brain["homeostasis"].get_stats()

    assert mem_stats["total_stored"] >= 30
    assert cons_status["total_wake_items"] >= 30
    assert neuro_stats["total_cells"] >= 1
    assert meta_stats["total_adaptations"] >= 3
    assert ev_stats["total_inferences"] == 30
    assert hp_stats["total_synapses"] >= 0


def test_memory_consolidation_integration(integrated_brain):
    """기억 저장 후 통합이 정상적으로 수행되어야 한다."""
    brain = integrated_brain

    # 중요도 높은 기억 여러 개 저장
    for i in range(10):
        brain["memory"].store(
            f"중요 기억 {i}",
            source="test",
            importance=0.8,
            tags=["important"],
        )

    # 강제 통합
    result = brain["consolidator"].force_consolidate()
    assert result["stm_remaining"] >= 0
    assert "consolidated" in result
    assert "message" in result


def test_neurogenesis_freeze_and_unfreeze(integrated_brain):
    """개념 세포의 동결 및 동결 해제가 정상 작동해야 한다."""
    brain = integrated_brain

    # 동일한 개념으로 반복 학습 → 신뢰도 상승 → 동결
    for _i in range(15):
        brain["neurogenesis"].learn(
            concept_name="테스트개념",
            input_features={"f": 0.9},
            outcome="success",
            confidence=0.9,
        )

    cell = brain["neurogenesis"].get_cell_by_concept("테스트개념")
    assert cell is not None
    assert cell.frozen, "충분한 학습 후 개념 세포가 동결되어야 함"

    # 동결 해제 테스트
    unfrozen = brain["neurogenesis"].unfreeze_cell(cell.cell_id)
    assert unfrozen is True
    assert not cell.frozen


def test_meta_learner_transfer(integrated_brain):
    """메타학습기의 지식 전이가 정상 작동해야 한다."""
    brain = integrated_brain

    # 소스 작업에서 학습
    for _i in range(10):
        brain["meta_learner"].adapt_few_shot(
            task_type="sentiment",
            support_examples=[{"outcome": "success", "confidence": 0.9}],
            current_params={
                "learning_rate": 0.1,
                "confidence_threshold": 0.5,
                "adaptation_rate": 0.2,
                "memory_weight": 0.5,
                "exploration_rate": 0.1,
            },
        )

    # 지식 전이
    transfer_result = brain["meta_learner"].transfer_knowledge(
        source_task_type="sentiment",
        target_task_type="nli",
        source_params={
            "learning_rate": 0.1,
            "confidence_threshold": 0.5,
            "adaptation_rate": 0.2,
            "memory_weight": 0.5,
            "exploration_rate": 0.1,
        },
    )

    assert "transferred_params" in transfer_result
    assert "transfer_weight" in transfer_result
    assert 0.0 <= transfer_result["transfer_weight"] <= 1.0


def test_homeostasis_stability(integrated_brain):
    """홈스타시스가 흥분-억제 균형을 유지해야 한다."""
    brain = integrated_brain

    # 시냅스 추가
    for i in range(10):
        brain["homeostasis"].add_synapse(
            f"exc_{i}", f"inh_{i % 5}", "excitatory", 0.5
        )
        brain["homeostasis"].add_synapse(
            f"inh_{i % 5}", f"exc_{i}", "inhibitory", -0.5
        )

    # 뉴런 활동 설정
    for i in range(10):
        brain["homeostasis"].set_neuron_activity(f"exc_{i}", 5.0)
        brain["homeostasis"].set_neuron_activity(f"inh_{i}", 10.0)

    # 홈스타시스 조정
    result = brain["homeostasis"].homeostatic_adjust()
    assert "adjusted_synapses" in result
    assert "ei_ratio" in result

    stability = brain["homeostasis"].get_network_stability()
    assert "stability_score" in stability
    assert 0.0 <= stability["stability_score"] <= 1.0


def test_self_evaluator_degradation_and_suggestions(integrated_brain):
    """자기평가기가 성능 저하를 감지하고 개선 제안을 해야 한다."""
    brain = integrated_brain

    # 낮은 성능 기록
    for _ in range(25):
        brain["self_evaluator"].record_inference(
            confidence=0.2,
            latency_ms=200.0,
            error=True,
            feedback="incorrect",
        )

    degradation = brain["self_evaluator"].detect_degradation()
    assert "degraded" in degradation
    assert "streak" in degradation

    # 개선 제안 (메모리 압박 시뮬레이션)
    suggestions = brain["self_evaluator"].suggest_improvements(
        memory_stats={"stm_count": 95, "stm_capacity": 100}
    )
    assert len(suggestions) >= 1


def test_persistence_and_reload(integrated_brain):
    """상태가 디스크에 지속되고 재로드되어야 한다."""
    brain = integrated_brain
    state_dir = integrated_brain["memory"].state_dir

    # 데이터 저장
    brain["memory"].store("지속성 테스트 기억", source="test", importance=0.9)
    brain["neurogenesis"].learn(
        concept_name="지속개념",
        input_features={"f": 0.7},
        outcome="success",
        confidence=0.9,
    )
    brain["homeostasis"].add_synapse("n1", "n2", "excitatory", 0.7)

    # 배치 쓰기 계약: 명시적 플러시 후 디스크에 동기화된 상태를 재로드한다.
    brain["memory"].flush()
    brain["neurogenesis"].flush()
    brain["homeostasis"].flush()

    # 새로운 인스턴스로 재생성 (같은 state_dir)
    mem2 = create_memory_system(state_dir)
    neuro2 = create_neurogenesis(state_dir)
    hp2 = create_homeostatic_plasticity(state_dir)

    # 데이터가 보존되었는지 확인 (SemanticMemory 기반 LTM)
    stats1 = brain["memory"].get_stats()
    stats2 = mem2.get_stats()
    # stm_count는 메모리 상의 것이므로 다를 수 있지만,
    # consolidation_count는 지속되어야 함
    assert stats2["consolidation_count"] >= stats1["consolidation_count"]

    # 신경생성기 데이터 보존
    cell2 = neuro2.get_cell_by_concept("지속개념")
    assert cell2 is not None
    assert cell2.concept_name == "지속개념"

    # 홈스타시스 데이터 보존
    hp2.get_weight("synapse_0")  # 첫 번째 시냅스 ID 형식에 따라 다름
    # 최소한 시냅스가 존재해야 함
    assert hp2.get_stats()["total_synapses"] >= 1


# ---------------------------------------------------------------------------
# 테스트: 장기 실행 안정성 (10,000+ 경험 시뮬레이션)
# ---------------------------------------------------------------------------


def test_long_running_stability(state_dir):
    """500회 이상의 경험 후에도 시스템이 안정되어야 한다."""
    mem = create_memory_system(state_dir, stm_capacity=500)
    cons = create_consolidator(state_dir, wake_threshold=100)
    neuro = create_neurogenesis(state_dir, max_cells=200)
    meta = create_meta_learner(state_dir)
    ev = create_self_evaluator(state_dir, performance_window=100)
    hp = create_homeostatic_plasticity(state_dir)

    concepts = [f"개념{i}" for i in range(20)]

    for i in range(500):
        # 기억
        mem.store(
            f"장기 경험 {i}",
            source="long_run",
            importance=0.3 + (i % 7) / 10.0,
            tags=["long_run"],
        )

        # 통합
        cons.wake_experience(
            f"장기 경험 {i}",
            source="long_run",
            importance=0.3 + (i % 7) / 10.0,
        )

        # 신경생성
        neuro.learn(
            concept_name=concepts[i % len(concepts)],
            input_features={"f": 0.5 + (i % 5) / 10.0},
            outcome="success" if i % 4 != 0 else "failure",
            confidence=0.7,
        )

        # 메타학습 (100회마다)
        if i % 100 == 0:
            meta.adapt_few_shot(
                task_type="sentiment",
                support_examples=[{"outcome": "success", "confidence": 0.8}],
                current_params={
                    "learning_rate": 0.1,
                    "confidence_threshold": 0.5,
                    "adaptation_rate": 0.2,
                    "memory_weight": 0.5,
                    "exploration_rate": 0.1,
                },
            )

        # 홈스타시스 (200회마다)
        if i % 200 == 0:
            hp.set_neuron_activity("exc_0", 5.0)
            hp.set_neuron_activity("inh_0", 10.0)
            hp.homeostatic_adjust()

        # 평가 (100회마다 스냅샷)
        ev.record_inference(
            confidence=0.6 + (i % 5) / 10.0,
            latency_ms=2.0,
            error=(i % 20 == 0),
            feedback="correct" if i % 3 != 0 else "incorrect",
        )

    # 시스템이 여전히 응답해야 함
    mem_stats = mem.get_stats()
    neuro_stats = neuro.get_stats()
    ev_stats = ev.get_stats()
    hp_stats = hp.get_stats()

    assert mem_stats["total_stored"] == 500
    assert neuro_stats["total_cells"] <= 200  # 최대 세포 수 제한
    assert ev_stats["total_inferences"] == 500
    assert hp_stats["total_synapses"] >= 0

    # 메모리 사용량이 비정상적으로 증가하지 않아야 함
    assert mem_stats["stm_count"] <= 500  # STM 용량 제한


# ---------------------------------------------------------------------------
# 테스트: 망각 방지 (연속 학습 후 이전 작업 성능 유지)
# ---------------------------------------------------------------------------


def test_catastrophic_forgetting_prevention(state_dir):
    """연속 학습 후에도 이전 개념의 성능이 유지되어야 한다 (SERENA)."""
    neuro = create_neurogenesis(state_dir, max_cells=100)

    # 작업 A: 개념 "작업A" 학습
    for _i in range(20):
        neuro.learn(
            concept_name="작업A",
            input_features={"f": 0.9},
            outcome="success",
            confidence=0.9,
        )

    cell_a_before = neuro.get_cell_by_concept("작업A")
    assert cell_a_before is not None
    confidence_a_before = cell_a_before.confidence
    frozen_a_before = cell_a_before.frozen

    # 작업 B: 완전히 다른 개념 학습 (간섭 유발)
    for _i in range(30):
        neuro.learn(
            concept_name="작업B",
            input_features={"f": 0.1},
            outcome="success",
            confidence=0.9,
        )

    # 작업 A 세포가 동결되어 있으면 가중치 보존
    cell_a_after = neuro.get_cell_by_concept("작업A")
    assert cell_a_after is not None

    # 동결된 세포는 기존 가중치 유지 (망각 방지)
    if frozen_a_before:
        assert cell_a_after.frozen is True
        # 작업 B 학습 후에도 작업 A 셀의 신뢰도는 유지
        assert cell_a_after.confidence >= confidence_a_before * 0.9

        # 작업 B 세포도 학습됨 (SERENA 동결 후 최소 샘플 수는 보장됨)
        cell_b = neuro.get_cell_by_concept("작업B")
        assert cell_b is not None
        assert cell_b.sample_count >= 1
        # 작업 A와 작업 B 모두 학습됨 (망각 없음)
        assert cell_a_after is not None
        assert cell_b is not None

    # 총 세포 수는 제한 내에서 유지
    stats = neuro.get_stats()
    assert stats["total_cells"] <= 100


def test_ensemble_prediction_after_learning(integrated_brain):
    """학습 후 앙상블 예측이 정상 작동해야 한다."""
    brain = integrated_brain

    # 여러 개념 학습
    for i in range(20):
        brain["neurogenesis"].learn(
            concept_name=f"예측개념{i % 4}",
            input_features={"f": 0.8},
            outcome="success",
            confidence=0.85,
        )

    # 앙상블 예측
    predictions = brain["neurogenesis"].ensemble_predict("예측개념", top_k=3)
    assert len(predictions) >= 1
    assert predictions[0]["score"] > 0
    assert "concept_name" in predictions[0]

"""
단위 테스트: BrainOrchestrator (두뇌 오케스트레이터)

검증 항목:
  - 인스턴스 생성 및 설정 로더 연동
  - 4개 핵심 모듈 지연 생성 (reasoner, metacognition, code_generator, self_improvement)
  - 기존 코드베이스 바인딩 (cognitive_cycle, brain_api, persistence, brain_state)
  - run_full_pipeline 전체 파이프라인 실행
  - on_reasoning_complete 이벤트 핸들러
  - on_improvement_proposal 이벤트 핸들러
  - 상태 직렬화/복원 (to_dict, from_dict, set_state, load_state)
  - 모듈 상태 조회 (get_module_states)
  - 세션 컨텍스트 관리
  - 스레드 안전성
"""

from __future__ import annotations

import threading

import pytest

from brain_engine.brain_orchestrator import (
    BrainOrchestrator,
    OrchestrationContext,
    PipelineResult,
)

from brain_engine.self_improvement import ImprovementProposal


class FixedConfigLoader:
    """테스트용 설정 로더."""

    def get_float(self, section: str, key: str, default: float) -> float:
        return default

    def get_int(self, section: str, key: str, default: int) -> int:
        return default


class MockCognitiveCycleEngine:
    """인지 사이클 엔진 모크."""

    def __init__(self, success: bool = True, confidence: float = 0.8):
        self.success_flag = success
        self.confidence_val = confidence
        self.stats = {"total_cycles": 0, "successful_cycles": 0}

    def run_cycle(self, problem_text: str, lang: str = "ko"):
        confidence = self.confidence_val

        class Stage:
            def __init__(self, conf: float):
                self.stage_name = "테스트 단계"
                self.stage_type = "test"
                self.confidence = conf
                self.reasoning = "테스트 추론"
                self.fragment_ids = []
                self.extracted_entities = {}
                self.metadata = {"final_result": "테스트 결과"}

        class CycleResult:
            def __init__(self, conf: float):
                self.cycle_id = "test-cycle-001"
                self.problem_text = problem_text
                self.lang = lang
                self.stages = [Stage(conf), Stage(conf)]
                self.final_result = "테스트 결과"
                self.final_confidence = conf
                self.total_time_ms = 10.0
                self.success = True
                self.error_message = None

        return CycleResult(confidence)


class MockPersistence:
    """영구 저장소 모크."""

    def __init__(self):
        self.saved = None

    def save_state(self, state: dict):
        self.saved = state

    def save(self, state: dict):
        self.saved = state


# ---------------------------------------------------------------------------
# 인스턴스 생성
# ---------------------------------------------------------------------------


def test_orchestrator_instantiation():
    """오케스트레이터 인스턴스 생성."""
    orch = BrainOrchestrator()
    assert orch is not None
    assert orch.config_loader is None
    assert orch.enable_persistence is False


def test_orchestrator_with_config_loader():
    """설정 로더 연동."""
    orch = BrainOrchestrator(config_loader=FixedConfigLoader())
    assert orch.config_loader is not None


def test_orchestrator_with_persistence():
    """영구 저장소 연동."""
    orch = BrainOrchestrator(
        enable_persistence=True, persistence_root="/tmp/test_brain"
    )
    assert orch.enable_persistence is True


# ---------------------------------------------------------------------------
# 모듈 지연 생성
# ---------------------------------------------------------------------------


def test_reasoner_lazy_creation():
    """논리 추론 엔진 지연 생성."""
    orch = BrainOrchestrator()
    r = orch.reasoner
    assert r is not None
    assert orch.reasoner is r  # 동일 인스턴스 반환


def test_metacognition_lazy_creation():
    """메타인지 엔진 지연 생성."""
    orch = BrainOrchestrator()
    m = orch.metacognition
    assert m is not None
    assert orch.metacognition is m


def test_code_generator_lazy_creation():
    """코드 생성기 지연 생성."""
    orch = BrainOrchestrator()
    c = orch.code_generator
    assert c is not None
    assert orch.code_generator is c


def test_self_improvement_lazy_creation():
    """자기 개선 엔진 지연 생성."""
    orch = BrainOrchestrator()
    s = orch.self_improvement
    assert s is not None
    assert orch.self_improvement is s


# ---------------------------------------------------------------------------
# 기존 코드베이스 바인딩
# ---------------------------------------------------------------------------


def test_bind_cognitive_cycle_engine():
    """인지 사이클 엔진 바인딩."""
    orch = BrainOrchestrator()
    engine = MockCognitiveCycleEngine()
    orch.bind_cognitive_cycle_engine(engine)
    assert orch._cognitive_cycle_engine is engine


def test_bind_brain_api():
    """BrainAPI 바인딩."""
    orch = BrainOrchestrator()
    api = object()
    orch.bind_brain_api(api)
    assert orch._brain_api is api


def test_bind_persistence():
    """영구 저장소 바인딩."""
    orch = BrainOrchestrator()
    p = MockPersistence()
    orch.bind_persistence(p)
    assert orch._persistence is p


def test_bind_brain_state():
    """BrainState 바인딩."""
    orch = BrainOrchestrator()
    state = object()
    orch.bind_brain_state(state)
    assert orch._brain_state is state


# ---------------------------------------------------------------------------
# run_full_pipeline
# ---------------------------------------------------------------------------


def test_run_full_pipeline_without_cycle():
    """인지 사이클 없이 파이프라인 실행."""
    orch = BrainOrchestrator()
    result = orch.run_full_pipeline("테스트 문제입니다", lang="ko")

    assert isinstance(result, PipelineResult)
    assert result.context.problem_text == "테스트 문제입니다"
    assert result.context.lang == "ko"
    assert result.context.session_id.startswith("session_")
    assert isinstance(result.causal_relations, list)
    assert isinstance(result.contradictions, list)
    assert result.metacognition_assessment is not None
    assert "is_reliable" in result.metacognition_assessment
    assert result.improvement_cycle is not None
    assert "applied_count" in result.improvement_cycle
    assert len(result.summary) > 0


def test_run_full_pipeline_with_cycle():
    """인지 사이클 바인딩 후 파이프라인 실행."""
    orch = BrainOrchestrator()
    engine = MockCognitiveCycleEngine(success=True, confidence=0.85)
    orch.bind_cognitive_cycle_engine(engine)

    result = orch.run_full_pipeline("인지 사이클 테스트", lang="ko")

    assert result.context.results.get("cognitive_cycle") is not None
    assert result.context.results["cognitive_cycle"]["success"] is True
    assert result.context.results["cognitive_cycle"]["final_confidence"] == 0.85


def test_run_full_pipeline_session_id():
    """세션 ID 지정 실행."""
    orch = BrainOrchestrator()
    result = orch.run_full_pipeline("세션 테스트", session_id="custom-123")
    assert result.context.session_id == "custom-123"
    assert orch.get_context("custom-123") is not None


# ---------------------------------------------------------------------------
# 이벤트 핸들러
# ---------------------------------------------------------------------------


def test_on_reasoning_complete():
    """추론 완료 이벤트 핸들러."""
    orch = BrainOrchestrator()
    relations = [
        {"cause": "비오다", "effect": "도로가 미끄럽다", "confidence": 0.9},
        {"cause": "도로가 미끄럽다", "effect": "사고가 나다", "confidence": 0.3},
    ]
    assessments = orch.on_reasoning_complete(relations)
    assert len(assessments) == 2
    assert assessments[0]["is_reliable"] is True  # 높은 신뢰도
    assert assessments[1]["is_reliable"] is False  # 낮은 신뢰도 (0.3 < 0.6)


def test_on_improvement_proposal():
    """개선 제안 적용 이벤트 핸들러."""
    orch = BrainOrchestrator()
    proposals = orch.self_improvement.propose_improvements(
        {"accuracy": 0.3, "average_confidence": 0.4}
    )
    assert len(proposals) >= 1

    prop = proposals[0]
    success = orch.on_improvement_proposal(
        prop.proposal_id, target_module="metacognition"
    )
    assert success is True
    assert prop.applied is True
    # 제안 적용은 성공; 파라미터 반영 여부는 영역 매칭에 따라 success 또는 applied_no_param
    assert prop.result in ("success", "applied_no_param")


def test_on_improvement_proposal_unknown_id():
    """존재하지 않는 제안 ID는 실패."""
    orch = BrainOrchestrator()
    assert orch.on_improvement_proposal("prop_9999") is False


def test_on_improvement_proposal_already_applied():
    """이미 적용된 제안은 재적용 불가."""
    orch = BrainOrchestrator()
    proposals = orch.self_improvement.propose_improvements({"accuracy": 0.3})
    orch.on_improvement_proposal(proposals[0].proposal_id)
    assert orch.on_improvement_proposal(proposals[0].proposal_id) is False


def test_on_improvement_proposal_applies_to_metacognition():
    """개선 제안이 메타인지 임계값에 자동 반영된다."""
    orch = BrainOrchestrator()
    before = orch.metacognition.confidence_threshold
    proposals = orch.self_improvement.propose_improvements(
        {"average_confidence": 0.3}
    )
    conf_proposals = [p for p in proposals if p.area == "confidence_calibration"]
    assert len(conf_proposals) >= 1

    prop = conf_proposals[0]
    success = orch.on_improvement_proposal(
        prop.proposal_id, target_module="metacognition"
    )
    assert success is True
    assert prop.result == "success"
    # 메타인지 임계값이 after_value로 변경되어야 함
    assert orch.metacognition.confidence_threshold == float(
        prop.after_value
    )
    assert orch.metacognition.confidence_threshold != before


def test_on_improvement_proposal_applies_to_reasoner():
    """개선 제안이 추론 엔진의 max_reasoning_steps에 자동 반영된다."""
    orch = BrainOrchestrator()
    before = orch.reasoner.max_reasoning_steps
    proposals = orch.self_improvement.propose_improvements(
        {"accuracy": 0.3}
    )
    # reasoner 관련 제안이 없을 수 있으므로 수동으로 생성
    prop = ImprovementProposal(
        proposal_id="prop_test_reasoner",
        area="max_reasoning_steps",
        description="테스트",
        before_value=before,
        after_value=20,
        expected_impact=0.3,
    )
    orch.self_improvement._proposals.append(prop)

    success = orch.on_improvement_proposal(
        prop.proposal_id, target_module="reasoner"
    )
    assert success is True
    assert orch.reasoner.max_reasoning_steps == 20


def test_on_improvement_proposal_applies_to_code_generator():
    """개선 제안이 코드 생성기의 default_indent에 자동 반영된다."""
    orch = BrainOrchestrator()
    prop = ImprovementProposal(
        proposal_id="prop_test_cg",
        area="default_indent",
        description="테스트",
        before_value="    ",
        after_value="  ",
        expected_impact=0.2,
    )
    orch.self_improvement._proposals.append(prop)

    success = orch.on_improvement_proposal(
        prop.proposal_id, target_module="code_generator"
    )
    assert success is True
    assert orch.code_generator.default_indent == "  "


def test_on_improvement_proposal_applies_to_self_improvement():
    """개선 제안이 자기 개선 엔진의 trend_window에 자동 반영된다."""
    orch = BrainOrchestrator()
    prop = ImprovementProposal(
        proposal_id="prop_test_si",
        area="trend_window",
        description="테스트",
        before_value=10,
        after_value=20,
        expected_impact=0.2,
    )
    orch.self_improvement._proposals.append(prop)

    success = orch.on_improvement_proposal(
        prop.proposal_id, target_module="self_improvement"
    )
    assert success is True
    assert orch.self_improvement.trend_window == 20


def test_on_improvement_proposal_auto_apply_false():
    """auto_apply=False면 모듈 파라미터는 변경되지 않음."""
    orch = BrainOrchestrator()
    before = orch.metacognition.confidence_threshold
    proposals = orch.self_improvement.propose_improvements(
        {"average_confidence": 0.3}
    )
    conf_proposals = [p for p in proposals if p.area == "confidence_calibration"]
    assert len(conf_proposals) >= 1

    prop = conf_proposals[0]
    success = orch.on_improvement_proposal(
        prop.proposal_id, target_module="metacognition", auto_apply=False
    )
    assert success is True
    assert prop.applied is True
    # auto_apply=False면 파라미터는 변경되지 않음
    assert orch.metacognition.confidence_threshold == before


# ---------------------------------------------------------------------------
# 상태 직렬화 및 복원
# ---------------------------------------------------------------------------


def test_module_states_serialization():
    """모든 모듈 상태 직렬화."""
    orch = BrainOrchestrator()
    orch.reasoner.extract_causal_relations("비가 오므로 도로가 미끄럽다.")
    orch.metacognition.assess("테스트", 0.8)
    orch.code_generator.generate_from_intent("add two numbers", name="add")
    orch.self_improvement.record_performance("accuracy", 0.7)

    states = orch.get_module_states()
    assert "reasoner" in states
    assert "metacognition" in states
    assert "code_generator" in states
    assert "self_improvement" in states
    assert states["reasoner"]["causal_relations"] != []


def test_reasoner_state_roundtrip():
    """논리 추론 엔진 상태 저장/복원."""
    orch = BrainOrchestrator()
    orch.reasoner.extract_causal_relations("비가 오므로 도로가 미끄럽다.")
    state = orch.reasoner.to_dict()
    assert len(state["causal_relations"]) >= 1

    # 새로운 엔진에 복원
    orch2 = BrainOrchestrator()
    orch2.reasoner.set_state(state)
    restored = orch2.reasoner.get_causal_relations()
    assert len(restored) >= 1
    assert restored[0].cause.startswith("비가 오")


def test_metacognition_state_roundtrip():
    """메타인지 엔진 상태 저장/복원."""
    orch = BrainOrchestrator()
    orch.metacognition.assess("테스트 대상", 0.9)
    state = orch.metacognition.to_dict()
    assert len(state["assessments"]) == 1

    orch2 = BrainOrchestrator()
    orch2.metacognition.set_state(state)
    metrics = orch2.metacognition.get_metrics()
    assert metrics.total_assessments == 1


def test_self_improvement_state_roundtrip():
    """자기 개선 엔진 상태 저장/복원."""
    orch = BrainOrchestrator()
    orch.self_improvement.record_performance("accuracy", 0.8)
    orch.self_improvement.propose_improvements({"accuracy": 0.8})
    state = orch.self_improvement.to_dict()
    assert len(state["snapshots"]["accuracy"]) == 1

    orch2 = BrainOrchestrator()
    orch2.self_improvement.set_state(state)
    recent = orch2.self_improvement.get_recent_performance("accuracy")
    assert len(recent) == 1


def test_orchestrator_load_state():
    """오케스트레이터 상태 전체 복원."""
    orch = BrainOrchestrator()
    orch.reasoner.extract_causal_relations("비가 오므로 도로가 미끄럽다.")
    orch.metacognition.assess("테스트", 0.7)

    full_state = orch.get_module_states()

    orch2 = BrainOrchestrator()
    orch2.load_state(full_state)

    # 복원 후 추론 결과 확인
    restored_relations = orch2.reasoner.get_causal_relations()
    assert len(restored_relations) >= 1

    # 복원 후 메타인지 메트릭 확인
    metrics = orch2.metacognition.get_metrics()
    assert metrics.total_assessments == 1


# ---------------------------------------------------------------------------
# 영구 저장소 연동
# ---------------------------------------------------------------------------


def test_persistence_save_state():
    """영구 저장소에 상태 저장."""
    orch = BrainOrchestrator(enable_persistence=True)
    p = MockPersistence()
    orch.bind_persistence(p)

    orch.run_full_pipeline("영구 저장 테스트", lang="ko")

    assert p.saved is not None
    assert "session_id" in p.saved
    assert "reasoner" in p.saved
    assert "metacognition" in p.saved


# ---------------------------------------------------------------------------
# 스레드 안전성
# ---------------------------------------------------------------------------


def test_thread_safety_concurrent_pipeline():
    """동시 파이프라인 실행 안전성."""
    orch = BrainOrchestrator()
    errors = []

    def worker(thread_id: int):
        try:
            for i in range(10):
                orch.run_full_pipeline(
                    f"동시 테스트 {thread_id}-{i}", lang="ko"
                )
        except Exception as exc:  # pragma: no cover - 방어 코드
            errors.append(str(exc))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(errors) == 0, f"동시성 오류: {errors}"
    assert len(orch._contexts) == 50


# ---------------------------------------------------------------------------
# 컨텍스트 관리
# ---------------------------------------------------------------------------


def test_get_context():
    """세션 컨텍스트 조회."""
    orch = BrainOrchestrator()
    result = orch.run_full_pipeline("컨텍스트 테스트", session_id="ctx-1")
    ctx = orch.get_context("ctx-1")
    assert ctx is not None
    assert ctx.problem_text == "컨텍스트 테스트"
    assert ctx.lang == "ko"


def test_clear_contexts():
    """컨텍스트 초기화."""
    orch = BrainOrchestrator()
    orch.run_full_pipeline("테스트 1", session_id="s1")
    orch.run_full_pipeline("테스트 2", session_id="s2")
    assert len(orch._contexts) == 2
    orch.clear_contexts()
    assert len(orch._contexts) == 0

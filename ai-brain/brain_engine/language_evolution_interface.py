#!/usr/bin/env python3
"""
언어 진화 학습 공방 - 모듈별 인터페이스 구체화 (연구용, 외부 모델 미세조정 없음)

이 모듈은 기존 연구 코드들의 인터페이스를 구체화하고,
모듈 간 데이터 교환을 위한 통합 인터페이스를 정의한다.

제약: 외부 모델 미세조정·운영 설치·승격은 별도 승인 전 금지.
본 모듈은 인터페이스 정의와 시뮬레이션 수준에 한정한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from enum import Enum


# =============================================================================
# 공통 데이터 타입
# =============================================================================

class RelationType(str, Enum):
    """사건 간 관계 유형."""
    BEFORE = "before"
    REVISES = "revises"
    REPORTS = "reports"
    CONTRADICTS = "contradicts"
    UNKNOWN = "unknown"


class RequestedSlot(str, Enum):
    """질문 요청 슬롯."""
    WHO = "who"
    WHEN = "when"
    WHERE = "where"
    WHAT = "what"
    CONDITION = "condition"
    STATUS = "status"
    UNKNOWN = "unknown"


class Modality(str, Enum):
    """사건 양태."""
    ASSERTION = "assertion"
    PLAN = "plan"
    REPORT = "report"
    RUMOR = "rumor"
    UNKNOWN = "unknown"


class ConfidenceLevel(str, Enum):
    """신뢰도 등급."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class FailureMode(str, Enum):
    """실패 모드."""
    NO_EVENTS = "no_events"
    NO_TARGET = "no_target"
    LOW_CONFIDENCE = "low_confidence"
    NONE = "none"


# =============================================================================
# 형태소 분석 인터페이스 (korean_morph 연계)
# =============================================================================

@dataclass
class TimeExpression:
    """시간 표현."""
    expression: str
    normalized: Optional[Tuple[int, int]] = None  # (월, 일)
    is_relative: bool = False


@dataclass
class MorphemeToken:
    """형태소 토큰."""
    surface: str
    pos: str
    lemma: str
    start: int
    end: int


@dataclass
class MorphResult:
    """형태소 분석 결과 (korean_morph.KoreanMorphAnalyzer.analyze 출력)."""
    tokens: List[MorphemeToken] = field(default_factory=list)
    sentence: str = ""
    actor_candidates: List[str] = field(default_factory=list)
    predicate_candidates: List[str] = field(default_factory=list)
    time_expressions: List[TimeExpression] = field(default_factory=list)
    condition_expressions: List[str] = field(default_factory=list)
    negation: bool = False
    modality: str = Modality.UNKNOWN


# =============================================================================
# 사건 추출 인터페이스 (multi_event_context_probe 연계)
# =============================================================================

@dataclass
class EventSpan:
    """사건 스팬."""
    event_id: str
    predicate_span: Optional[str] = None
    actor_span: Optional[str] = None
    time_span: Optional[str] = None
    time_normalized: Optional[Tuple[int, int]] = None
    condition_span: Optional[str] = None
    polarity: str = "unknown"
    modality: str = Modality.UNKNOWN
    source_span: Optional[str] = None
    claim_status: str = "unknown"
    confidence: str = ConfidenceLevel.LOW


@dataclass
class EventRelation:
    """사건 간 관계."""
    from_event: str
    to_event: str
    relation_type: str  # RelationType
    date_shift_days: Optional[int] = None  # 실제 일수 차이
    stated_shift_days: Optional[int] = None  # 주장된 기간
    confidence: str = ConfidenceLevel.LOW


@dataclass
class QuestionTarget:
    """질문 표적."""
    target_event_id: Optional[str] = None
    requested_slot: Optional[str] = None  # RequestedSlot
    target_confidence: str = ConfidenceLevel.LOW


@dataclass
class SpeakerInfo:
    """화자 정보."""
    speaker_id: Optional[str] = None
    is_anonymous: bool = True


@dataclass
class FailureLog:
    """실패 로그."""
    step: str
    reason: str
    timestamp: Optional[str] = None


@dataclass
class ProbeResult:
    """사건 추출 결과 (multi_event_context_probe.MultiEventContextProbe.probe 출력)."""
    events: List[EventSpan] = field(default_factory=list)
    relations: List[EventRelation] = field(default_factory=list)
    question_target: QuestionTarget = field(default_factory=QuestionTarget)
    speakers: SpeakerInfo = field(default_factory=SpeakerInfo)
    abstain: bool = False
    reason: str = ""
    failure_mode: Optional[FailureMode] = None
    failure_log: List[FailureLog] = field(default_factory=list)


# =============================================================================
# 관계 교차 검증 인터페이스 (multi_variant_cross_check 연계)
# =============================================================================

@dataclass
class VariantResult:
    """단일 변형 실행 결과."""
    variant_name: str
    target_event_id: Optional[str] = None
    requested_slot: Optional[str] = None
    target_confidence: str = ConfidenceLevel.LOW
    abstain: bool = False
    abstain_reason: str = ""
    failure_mode: Optional[FailureMode] = None
    events_count: int = 0
    relations_count: int = 0
    error: Optional[str] = None


@dataclass
class CrossCheckResult:
    """다중 변형 교차 검증 결과."""
    item_id: str
    source_text: str
    variants: List[VariantResult] = field(default_factory=list)
    consistency_score: float = 0.0
    agreement: bool = False


# =============================================================================
# 보류 결정 및 측정 인터페이스 (accuracy_measurement 연계)
# =============================================================================

@dataclass
class ReviewerAnnotation:
    """독립 검토자 주석."""
    reviewer_id: str
    review_date: str
    item_id: str
    event_spans: Dict[str, List[int]]  # {event_id: [start, end]}
    event_predicate: Optional[str] = None
    event_actor: Optional[str] = None
    event_time: Optional[str] = None
    event_condition: Optional[str] = None
    event_modality: str = Modality.UNKNOWN
    question_target_event: Optional[str] = None
    question_requested_slot: Optional[str] = None
    relations: List[Tuple[str, str, str, Optional[int], Optional[int]]] = field(default_factory=list)
    abstain: bool = False
    abstain_reason: Optional[str] = None
    confidence: str = ConfidenceLevel.HIGH
    notes: Optional[str] = None


@dataclass
class ProbeOutput:
    """탐침 출력."""
    item_id: str
    source_text: str
    question: str
    events: List[EventSpan] = field(default_factory=list)
    relations: List[EventRelation] = field(default_factory=list)
    question_target: QuestionTarget = field(default_factory=QuestionTarget)
    abstain: bool = False
    abstain_reason: Optional[str] = None
    confidence: str = ConfidenceLevel.LOW


@dataclass
class MeasurementResult:
    """정확도 측정 결과."""
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    false_confirmation_rate: Optional[float] = None
    abstention_rate: Optional[float] = None


@dataclass
class ConsistencyResult:
    """일관성 검사 결과."""
    consistency_score: float = 0.0
    abstain: bool = False
    abstain_reason: Optional[str] = None
    confidence: str = ConfidenceLevel.LOW


# =============================================================================
# 검증 인터페이스 (verified_plan_loop 연계)
# =============================================================================

@dataclass
class StepResult:
    """Step 검증 결과."""
    step_id: str
    passed: bool
    evidence: str
    verifier: Optional[str] = None
    artifact_digest: Optional[str] = None


# =============================================================================
# 통합 인터페이스: 모듈 간 데이터 교환
# =============================================================================

@dataclass
class ModuleInput:
    """모듈 입력 공통 형식."""
    module_name: str
    input_data: Dict[str, Any]
    context: Dict[str, Any]  # 상황·변수 인식 결과
    dependencies: List[str] = field(default_factory=list)


@dataclass
class ModuleOutput:
    """모듈 출력 공통 형식."""
    module_name: str
    output_data: Dict[str, Any]
    verification: Dict[str, Any]  # {정합성, 환각 가능성, 신뢰도}
    context_passed: Dict[str, Any]  # 다음 모듈로 전달할 맥락
    error: Optional[str] = None


@dataclass
class PipelineResult:
    """전체 파이프라인 실행 결과."""
    problem_id: str
    source_text: str
    question: str
    morph_result: Optional[MorphResult] = None
    probe_result: Optional[ProbeResult] = None
    cross_check_result: Optional[CrossCheckResult] = None
    measurement_result: Optional[MeasurementResult] = None
    consistency_result: Optional[ConsistencyResult] = None
    step_result: Optional[StepResult] = None
    final_abstain: bool = False
    final_confidence: str = ConfidenceLevel.LOW
    hallucination_detected: bool = False
    verification_passed: bool = False


# =============================================================================
# 인터페이스 검증 유틸리티
# =============================================================================

class InterfaceValidator:
    """모듈 간 인터페이스 검증."""

    @staticmethod
    def validate_morph_result(result: MorphResult) -> Tuple[bool, str]:
        """형태소 분석 결과 검증."""
        if not result.sentence:
            return False, "원문이 비어 있음"
        if not result.tokens and not result.actor_candidates and not result.predicate_candidates:
            return False, "추출된 형태소 정보 없음"
        return True, "검증 통과"

    @staticmethod
    def validate_probe_result(result: ProbeResult) -> Tuple[bool, str]:
        """사건 추출 결과 검증."""
        if result.abstain and not result.reason:
            return False, "보류 이유가 없음"
        if not result.events and not result.abstain:
            return False, "사건 추출 실패 및 보류 아님"
        return True, "검증 통과"

    @staticmethod
    def validate_cross_check_result(result: CrossCheckResult) -> Tuple[bool, str]:
        """교차 검증 결과 검증."""
        if not result.variants:
            return False, "변형 결과 없음"
        if result.consistency_score < 0.0 or result.consistency_score > 1.0:
            return False, "일관성 점수 범위 오류"
        return True, "검증 통과"

    @staticmethod
    def validate_measurement_result(result: MeasurementResult) -> Tuple[bool, str]:
        """측정 결과 검증."""
        if result.precision is not None and (result.precision < 0.0 or result.precision > 1.0):
            return False, "정밀도 범위 오류"
        if result.recall is not None and (result.recall < 0.0 or result.recall > 1.0):
            return False, "재현율 범위 오류"
        if result.f1 is not None and (result.f1 < 0.0 or result.f1 > 1.0):
            return False, "F1 범위 오류"
        return True, "검증 통과"


# =============================================================================
# 테스트 실행 함수
# =============================================================================

def run_interface_test():
    """인터페이스 테스트 실행."""
    print("=== 모듈별 인터페이스 테스트 ===\n")

    # 1. 형태소 분석 결과 생성
    morph = MorphResult(
        sentence="민수가 공원에서 산책을 했다.",
        actor_candidates=["민수"],
        predicate_candidates=["했다"],
        time_expressions=[],
        condition_expressions=[],
        negation=False,
        modality=Modality.ASSERTION,
    )
    ok, msg = InterfaceValidator.validate_morph_result(morph)
    print(f"[형태소 분석] {'통과' if ok else '실패'}: {msg}")
    print(f"  행위자: {morph.actor_candidates}, 술어: {morph.predicate_candidates}, 양태: {morph.modality}\n")

    # 2. 사건 추출 결과 생성
    probe = ProbeResult(
        events=[
            EventSpan(
                event_id="e0",
                predicate_span="했다",
                actor_span="민수",
                time_span=None,
                condition_span=None,
                modality=Modality.ASSERTION,
                confidence=ConfidenceLevel.HIGH,
            )
        ],
        relations=[],
        question_target=QuestionTarget(
            target_event_id="e0",
            requested_slot=RequestedSlot.WHO,
            target_confidence=ConfidenceLevel.HIGH,
        ),
        abstain=False,
    )
    ok, msg = InterfaceValidator.validate_probe_result(probe)
    print(f"[사건 추출] {'통과' if ok else '실패'}: {msg}")
    print(f"  표적 사건: {probe.question_target.target_event_id}, 슬롯: {probe.question_target.requested_slot}\n")

    # 3. 보류 테스트 (표적 사건 없음)
    probe_abstain = ProbeResult(
        events=[
            EventSpan(
                event_id="e0",
                predicate_span="읽었다",
                actor_span="민수",
                modality=Modality.ASSERTION,
                confidence=ConfidenceLevel.HIGH,
            )
        ],
        relations=[],
        question_target=QuestionTarget(
            target_event_id=None,
            requested_slot=RequestedSlot.WHO,
        ),
        abstain=True,
        reason="질문이 표적하는 사건이 원문에 없음",
    )
    ok, msg = InterfaceValidator.validate_probe_result(probe_abstain)
    print(f"[보류 테스트] {'통과' if ok else '실패'}: {msg}")
    print(f"  보류: {probe_abstain.abstain}, 이유: {probe_abstain.reason}\n")

    # 4. 교차 검증 결과 생성
    cross = CrossCheckResult(
        item_id="A-001",
        source_text="민수가 공원에서 산책을 했다.",
        variants=[
            VariantResult(variant_name="baseline", target_event_id="e0", requested_slot="who", target_confidence="high", abstain=False),
            VariantResult(variant_name="no_synonym", target_event_id="e0", requested_slot="who", target_confidence="high", abstain=False),
            VariantResult(variant_name="strict_threshold", target_event_id="e0", requested_slot="who", target_confidence="high", abstain=False),
            VariantResult(variant_name="loose_threshold", target_event_id="e0", requested_slot="who", target_confidence="medium", abstain=False),
            VariantResult(variant_name="different_base_date_early", target_event_id="e0", requested_slot="who", target_confidence="high", abstain=False),
            VariantResult(variant_name="different_base_date_later", target_event_id="e0", requested_slot="who", target_confidence="high", abstain=False),
        ],
        consistency_score=0.95,
        agreement=True,
    )
    ok, msg = InterfaceValidator.validate_cross_check_result(cross)
    print(f"[교차 검증] {'통과' if ok else '실패'}: {msg}")
    print(f"  일관성 점수: {cross.consistency_score}, 합의: {cross.agreement}\n")

    # 5. 측정 결과 생성
    measurement = MeasurementResult(
        precision=1.0,
        recall=1.0,
        f1=1.0,
        false_confirmation_rate=0.0,
        abstention_rate=0.33,
    )
    ok, msg = InterfaceValidator.validate_measurement_result(measurement)
    print(f"[측정 결과] {'통과' if ok else '실패'}: {msg}")
    print(f"  정밀도: {measurement.precision}, 재현율: {measurement.recall}, F1: {measurement.f1}\n")

    # 6. 일관성 검사 결과 생성
    consistency = ConsistencyResult(
        consistency_score=0.95,
        abstain=False,
        confidence=ConfidenceLevel.HIGH,
    )
    print(f"[일관성 검사] 일관성 점수: {consistency.consistency_score}, 신뢰도: {consistency.confidence}\n")

    # 7. 최종 파이프라인 결과
    pipeline = PipelineResult(
        problem_id="A-001",
        source_text="민수가 공원에서 산책을 했다.",
        question="산책을 한 사람은 누구인가?",
        morph_result=morph,
        probe_result=probe,
        cross_check_result=cross,
        measurement_result=measurement,
        consistency_result=consistency,
        final_abstain=False,
        final_confidence=ConfidenceLevel.HIGH,
        hallucination_detected=False,
        verification_passed=True,
    )
    print(f"[최종 파이프라인] 문항: {pipeline.problem_id}")
    print(f"  보류: {pipeline.final_abstain}, 신뢰도: {pipeline.final_confidence}")
    print(f"  검증 통과: {pipeline.verification_passed}, 환각 탐지: {pipeline.hallucination_detected}")

    return pipeline


if __name__ == "__main__":
    run_interface_test()

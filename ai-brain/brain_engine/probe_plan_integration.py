#!/usr/bin/env python3
"""연구용: MultiEventContextProbe 결과를 verified_plan_loop 계획·위임·검증 루프에 연결.

이 모듈은 **언어 전체 맥락을 이해하는 시스템이 아니다**.
탐침 출력(사건·표적·관계·실패 로그)을 계획 단계의 입력으로 변환하고,
검증 단계는 '독립 검토자'의 외부 확인이 없으면 항상 blocked 상태로 둔다.
실제 진실은 인증하지 않으며, 운영 연결을 금한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from brain_engine.multi_event_context_probe import (
    MultiEventContextProbe,
    ProbeResult,
    EventSpan,
    EventRelation,
    QuestionTarget,
    FailureLog,
)
from brain_engine.verified_plan_loop import Step, digest


@dataclass
class PlanStep:
    """검증 루프의 한 단계. 독립 검토자의 확인 없이는 항상 blocked."""
    step_id: str
    goal: str
    context_digest: str
    question_target: str
    assumptions: tuple[str, ...]
    required_evidence: tuple[str, ...]
    verifier: str = 'independent_reviewer'
    status: str = 'planned'
    failure: str = ''
    probe_event_id: Optional[str] = None
    probe_confidence: str = 'low'
    failure_log: list[FailureLog] = field(default_factory=list)


@dataclass
class ProbePlanResult:
    """탐침 결과를 계획·위임·검증 루프 입력으로 변환한 결과."""
    steps: list[PlanStep] = field(default_factory=list)
    abstain: bool = False
    reason: str = ''
    failure_mode: Optional[str] = None
    failure_log: list[FailureLog] = field(default_factory=list)
    source_text_digest: str = ''


class ProbePlanIntegrator:
    """MultiEventContextProbe 결과를 verified_plan_loop 단계로 변환한다.

    검증 단계는 verifier='independent_reviewer'가 실제 확인을 제공하기 전에는
    항상 'planned' 또는 'blocked' 상태를 유지한다. checker_passed_not_world_truth
    는 세계의 진실을 보증하지 않는다.
    """

    def __init__(self, probe: Optional[MultiEventContextProbe] = None):
        self.probe = probe or MultiEventContextProbe(seed=0)

    def integrate(self, text: str, question: str,
                  conversation_time: Optional[str] = None) -> ProbePlanResult:
        """원문과 질문을 받아 계획·위임·검증 단계 입력과 실패 로그를 반환한다."""
        result = ProbePlanResult()

        if not text or not question:
            result.abstain = True
            result.reason = '빈 원문 또는 질문'
            result.failure_mode = 'empty_input'
            result.failure_log.append(FailureLog(
                step='integrate', event_id=None,
                detail='원문 또는 질문이 비어 있음',
                severity='blocker',
            ))
            return result

        probe_result = self.probe.probe(text, question, conversation_time=conversation_time)
        result.source_text_digest = digest(text)

        # 실패 로그 전달
        result.failure_log.extend(probe_result.failure_log)

        # 보류 조건
        if probe_result.abstain:
            result.abstain = True
            result.reason = probe_result.reason
            result.failure_mode = probe_result.failure_mode
            result.failure_log.extend(probe_result.failure_log)
            return result

        # 1단계 계획: 각 사건을 검증 대상으로, 질문 표적을 위임 대상으로 변환
        for event in probe_result.events:
            step = self._event_to_plan_step(event, probe_result, text)
            result.steps.append(step)

        # 2단계 계획: 질문 표적을 별도 위임 단계로 변환
        target_step = self._target_to_plan_step(probe_result.question_target, probe_result, text)
        result.steps.append(target_step)

        # 3단계: 사건 간 관계를 검증 대상으로 추가
        for relation in probe_result.relations:
            step = self._relation_to_plan_step(relation, probe_result, text)
            result.steps.append(step)

        # 전체 실패 모드: 개별 단계 중 blocker가 있으면 전파
        blocker_count = sum(1 for fl in result.failure_log if fl.severity == 'blocker')
        if blocker_count > 0 and not result.abstain:
            result.failure_mode = 'partial_blocker'

        return result

    def _event_to_plan_step(self, event: EventSpan,
                            probe_result: ProbeResult, text: str) -> PlanStep:
        goal = f"사건 {event.event_id}의 술어·행위자·시간·조건을 원문에서 확인"
        context = f"원문 구간: {event.source_span or ''}"
        assumptions = (
            '문장 분할이 정확함',
            '술어·행위자 휴리스틱이 해당 문장에 적용 가능함',
        )
        required_evidence = (
            '독립 검토자의 사건 경계 확인',
            '독립 검토자의 행위자·시간 확인',
        )
        return PlanStep(
            step_id=f'verify_event_{event.event_id}',
            goal=goal,
            context_digest=digest(context),
            question_target=f'event_{event.event_id}',
            assumptions=assumptions,
            required_evidence=required_evidence,
            probe_event_id=event.event_id,
            probe_confidence=event.confidence,
            failure_log=[
                FailureLog(step='verify_event', event_id=event.event_id,
                           detail=f'신뢰도 {event.confidence}, 주장 상태 {event.claim_status}',
                           severity='warning' if event.confidence == 'low' else 'info'),
            ],
        )

    def _target_to_plan_step(self, target: QuestionTarget,
                             probe_result: ProbeResult, text: str) -> PlanStep:
        goal = f"질문 표적 '{target.target_event_id}'의 슬롯 '{target.requested_slot}' 확인"
        context = f"질문 표적 신뢰도: {target.confidence}"
        assumptions = (
            '질문 표적 분리 휴리스틱이 적용 가능함',
            '표면 중첩과 동의어 정규화가 충분함',
        )
        required_evidence = (
            '독립 검토자의 질문 표적 확인',
            '독립 검토자의 요청 슬롯 확인',
        )
        return PlanStep(
            step_id='verify_question_target',
            goal=goal,
            context_digest=digest(context),
            question_target=str(target.target_event_id),
            assumptions=assumptions,
            required_evidence=required_evidence,
            probe_event_id=target.target_event_id,
            probe_confidence=target.confidence,
            failure_log=[
                FailureLog(step='verify_target', event_id=target.target_event_id,
                           detail=f'표적 신뢰도 {target.confidence}, 슬롯 {target.requested_slot}',
                           severity='warning' if target.confidence == 'low' else 'info'),
            ],
        )

    def _relation_to_plan_step(self, relation: EventRelation,
                               probe_result: ProbeResult, text: str) -> PlanStep:
        goal = f"사건 관계 {relation.from_event} → {relation.to_event} ({relation.relation_type}) 확인"
        context = f"날짜 차이: {relation.date_shift_days}, 주장된 기간: {relation.stated_shift_days}"
        assumptions = (
            '사건 간 관계 휴리스틱이 적용 가능함',
            '날짜 정규화가 정확함',
        )
        required_evidence = (
            '독립 검토자의 관계 유형 확인',
            '독립 검토자의 날짜 차이 확인',
        )
        return PlanStep(
            step_id=f'verify_relation_{relation.from_event}_{relation.to_event}',
            goal=goal,
            context_digest=digest(context),
            question_target=f'relation_{relation.from_event}_{relation.to_event}',
            assumptions=assumptions,
            required_evidence=required_evidence,
            probe_event_id=None,
            probe_confidence=relation.confidence,
            failure_log=[
                FailureLog(step='verify_relation',
                           event_id=f'{relation.from_event}_{relation.to_event}',
                           detail=f'관계 {relation.relation_type}, 신뢰도 {relation.confidence}',
                           severity='warning' if relation.confidence == 'low' else 'info'),
            ],
        )

    def to_plan_loop_steps(self, plan_result: ProbePlanResult) -> list[Step]:
        """ProbePlanResult를 verified_plan_loop.Step 리스트로 변환한다.

        반환된 Step은 모두 'planned' 상태이며, 독립 검토자의 확인(verify 호출)
        없이는 'checked' 상태로 진입하지 않는다.
        """
        steps: list[Step] = []
        for ps in plan_result.steps:
            step = Step(
                goal=ps.goal,
                context_digest=ps.context_digest,
                question_target=ps.question_target,
                assumptions=ps.assumptions,
                required_evidence=ps.required_evidence,
                verifier=ps.verifier,
            )
            steps.append(step)
        return steps


__all__ = [
    'ProbePlanIntegrator', 'ProbePlanResult', 'PlanStep', 'to_plan_loop_steps',
]

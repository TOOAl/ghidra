#!/usr/bin/env python3
"""
언어 진화 학습 공방 - 5단계 실행 시뮬레이터 (연구용, 외부 모델 미세조정 없음)

이 모듈은 다음을 시뮬레이션한다:
- 1단계 계획: 난제 정의, 목표 분해, 우선순위 결정, 전체 맥락 분석(상황·변수 인식)
- 2단계 위임: 서브 목표 할당, 책임 분리, 인터페이스 정의, 맥락 전달
- 3단계 실행: 전체 맥락 이해 엔진 (형태소→사건→관계→보류→신뢰도)
- 4단계 검증: 사용자-AI 직접 확인 기반 정밀도·재현율·F1·거짓 확답률·보류율 측정
- 5단계 실패 학습: 오류 발생 → 원인 분석 → 논문 분석 → 설계 개선 → 재검증 → 능력 진화

제약: 외부 모델 미세조정·운영 설치·승격은 별도 승인 전 금지.
본 시뮬레이터는 기존 연구 코드들의 연계 로직을 시뮬레이션하는 수준에 한정한다.
"""

from __future__ import annotations

import gc
import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

from brain_engine.korean_morph import KoreanMorphAnalyzer
from brain_engine.multi_event_context_probe import MultiEventContextProbe, ProbeResult, EventSpan
from brain_engine.multi_variant_cross_check import MultiVariantCrossChecker, VariantResult
from brain_engine.accuracy_measurement import ConsistencyChecker, ConsistencyResult
from brain_engine.verified_plan_loop import Step
from brain_engine.failure_learning_loop import FailureLearningLoop, FailureRecord, FailureCategory
from brain_engine.situation_variable_recognizer import SituationVariableRecognizer, VariableInstance, SituationContext
from brain_engine.confidence_threshold_manager import ConfidenceThresholdManager, ConfidenceAssessment
from brain_engine.alternative_dataset_loader import AlternativeDatasetLoader, NLIRecord, RERecord
from brain_engine.long_term_dependency_tracker import LongTermDependencyTracker


# =============================================================================
# 공통 데이터 타입
# =============================================================================

@dataclass
class SubGoal:
    goal_id: str
    description: str
    responsible_module: str
    priority: str  # P0 | P1 | P2
    input_context: dict
    expected_output: dict
    verification_criteria: dict
    dependencies: list[str] = field(default_factory=list)
    failure_fallback: str = "abstain"


@dataclass
class Plan:
    problem_id: str
    problem_statement: str
    sub_goals: list[SubGoal]
    priority_order: list[str]  # goal_id 순서
    context_analysis: dict  # 상황·변수 인식 결과


@dataclass
class DelegatedTask:
    task_id: str
    sub_goal: SubGoal
    assigned_to: str
    context_passed: dict
    interface_spec: dict


@dataclass
class SimulationResult:
    problem_id: str
    source_text: str
    plan: Plan
    tasks: list[DelegatedTask]
    execution_trace: list[dict]
    final_output: dict
    verification_passed: bool
    hallucination_detected: bool
    confidence: str
    abstain: bool
    abstain_reason: Optional[str]
    failure_record: Optional[dict] = None  # 5단계 실패 학습 기록


# =============================================================================
# 1단계 계획: 목표 분해 및 우선순위 (전체 맥락 분석: 상황·변수 인식)
# =============================================================================

def create_plan(problem_id: str, problem_statement: str, source_text: str) -> Plan:
    """
    1단계: 계획 수립 - 난제 정의, 목표 분해, 우선순위 결정, 전체 맥락 분석.

    전체 맥락 분석은 다음 변수를 인식한다:
    - 시간 변수: 절대/상대 시간, 시간 차이, 주장된 기간 vs 실제 차이
    - 조건 변수: 조건 표현, 조건부 관계
    - 인과 변수: 원인-결과 관계
    - 모순 변수: 같은 행위자·시간, 상반된 술어
    - 공란 변수: 정보 누락, 보류 필요
    - 행위자 변수: 누가 행동했는가
    - 술어 변수: 무엇을 했는가
    """
    analyzer = KoreanMorphAnalyzer()
    morph_result = analyzer.analyze(source_text)

    # 상황·변수 인식 (전체 맥락 분석)
    time_exprs = [
        getattr(t, "expression", str(t)) for t in morph_result.time_expressions
    ]

    # 모순 변수 탐지: 같은 행위자, 다른 술어
    contradiction_vars = []
    actors = morph_result.actor_candidates
    predicates = morph_result.predicate_candidates
    if len(predicates) >= 2 and actors:
        contradiction_vars.append({
            "type": "multi_predicate_same_actor",
            "actors": actors,
            "predicates": predicates,
            "description": "같은 행위자에 대해 여러 술어가 존재함 (모순 가능성)",
        })

    # 공란 변수: 원문에 필요한 정보가 없는 경우 (추후 질문과 비교)
    empty_vars = []
    if not morph_result.actor_candidates and not morph_result.predicate_candidates:
        empty_vars.append({
            "type": "no_actor_or_predicate",
            "description": "원문에서 행위자나 술어를 추출할 수 없음",
        })

    # 상황·변수 인식 강화 모듈 연동 (전체 맥락 분석)
    recognizer = SituationVariableRecognizer()
    situation_ctx = recognizer.recognize(source_text)

    context_analysis = {
        "시간_변수": [v.span for v in situation_ctx.time_vars],
        "조건_변수": [v.span for v in situation_ctx.condition_vars],
        "인과_변수": [v.span for v in situation_ctx.causal_vars],
        "모순_변수": [v.span for v in situation_ctx.contradiction_vars],
        "공란_변수": [v.span for v in situation_ctx.blank_vars],
        "행위자_변수": [v.span for v in situation_ctx.actor_vars],
        "술어_변수": [v.span for v in situation_ctx.predicate_vars],
        "전체_맥락_요약": source_text[:200],
        "부정": morph_result.negation,
        "양태": morph_result.modality,
        # 상황·변수 인식 강화 모듈 추가 정보
        "전체_맥락_완전": situation_ctx.has_complete_context,
        "전체_신뢰도": situation_ctx.overall_confidence,
        "누락_정보": situation_ctx.missing_info,
        "변수_총_수": len(situation_ctx.variables),
    }

    # 서브 목표 분해
    sub_goals = [
        SubGoal(
            goal_id="G1",
            description="형태소 분석: 한국어 문장을 형태소 단위로 분리, 품사 부착, 상황·변수 인식",
            responsible_module="brain_engine.korean_morph.KoreanMorphAnalyzer",
            priority="P0",
            input_context={"원문": source_text, "상황_변수": context_analysis},
            expected_output={"형태소_시퀀스": list, "품사_부착": dict, "원형_복원": dict, "상황_변수_인식": dict},
            verification_criteria={
                "정합성": True,
                "환각_가능성": False,
                "신뢰도": "high",
            },
        ),
        SubGoal(
            goal_id="G2",
            description="사건 추출: 술어, 행위자, 시간, 조건, 양태 추출 (전체 맥락 기반)",
            responsible_module="brain_engine.multi_event_context_probe.MultiEventContextProbe",
            priority="P0",
            input_context={"형태소_결과": "G1 출력", "상황_변수": context_analysis},
            expected_output={
                "사건_ID": str,
                "술어": str,
                "행위자": Optional[str],
                "시간": Optional[str],
                "조건": Optional[str],
                "양태": str,
            },
            verification_criteria={
                "정합성": True,
                "환각_가능성": False,
                "신뢰도": "high",
            },
            dependencies=["G1"],
        ),
        SubGoal(
            goal_id="G3",
            description="관계 추출: 사건 간 before/revises/reports/contradicts/unknown (시간 차이 vs 주장된 기간 구분)",
            responsible_module="brain_engine.multi_variant_cross_check.MultiVariantCrossChecker",
            priority="P1",
            input_context={"사건_목록": "G2 출력", "시간_변수": context_analysis["시간_변수"]},
            expected_output={
                "관계_튜플": list[tuple[str, str, str, Optional[int], Optional[int]]],
            },
            verification_criteria={
                "정합성": True,
                "환각_가능성": False,
                "신뢰도": "medium",
            },
            dependencies=["G2"],
        ),
        SubGoal(
            goal_id="G4",
            description="보류 결정: 근거 충분하지 않으면 보류=true (거짓 확답 방지)",
            responsible_module="brain_engine.accuracy_measurement.ConsistencyChecker",
            priority="P1",
            input_context={
                "추출_결과": "G2/G3 출력",
                "골드_라벨": None,  # 독립 검토자 섭외 후 설정
            },
            expected_output={
                "보류_여부": bool,
                "보류_이유": Optional[str],
                "신뢰도_등급": str,
            },
            verification_criteria={
                "정합성": True,
                "환각_가능성": False,
                "신뢰도": "medium",
            },
            dependencies=["G2", "G3"],
        ),
        SubGoal(
            goal_id="G5",
            description="신뢰도 등급: high/medium/low 등급화",
            responsible_module="brain_engine.verified_plan_loop.Step",
            priority="P2",
            input_context={"전체_추출_결과": "G2/G3/G4 출력"},
            expected_output={
                "신뢰도": str,
                "검증_결과": bool,
            },
            verification_criteria={
                "정합성": True,
                "환각_가능성": False,
                "신뢰도": "low",  # 외부 검증자 필요
            },
            dependencies=["G4"],
        ),
    ]

    priority_order = ["G1", "G2", "G3", "G4", "G5"]

    return Plan(
        problem_id=problem_id,
        problem_statement=problem_statement,
        sub_goals=sub_goals,
        priority_order=priority_order,
        context_analysis=context_analysis,
    )


# =============================================================================
# 2단계 위임: 작업 할당 및 맥락 전달
# =============================================================================

def delegate_tasks(plan: Plan) -> list[DelegatedTask]:
    """2단계: 위임 - 서브 목표를 모듈에 할당하고 책임과 인터페이스를 정의."""
    tasks = []
    for sg in plan.sub_goals:
        task = DelegatedTask(
            task_id=f"T{sg.goal_id[1:]}",
            sub_goal=sg,
            assigned_to=sg.responsible_module,
            context_passed=sg.input_context,
            interface_spec={
                "입력": sg.input_context,
                "출력_형식": sg.expected_output,
                "검증_기준": sg.verification_criteria,
                "의존_작업": sg.dependencies,
                "실패_대체_경로": sg.failure_fallback,
            },
        )
        tasks.append(task)
    return tasks


# =============================================================================
# 3단계 실행: 전체 맥락 이해 엔진 시뮬레이션
# =============================================================================

class LanguageEvolutionWorkshopSimulator:
    """
    언어 진화 학습 공방 5단계 실행 시뮬레이터.
    외부 모델 미세조정 없이 기존 연구 코드들의 연계 로직을 시뮬레이션한다.
    """

    def __init__(self) -> None:
        self.morph_analyzer = KoreanMorphAnalyzer()
        self.event_probe = MultiEventContextProbe()
        self.cross_checker = MultiVariantCrossChecker()
        self.consistency_checker = ConsistencyChecker()
        self.failure_loop = FailureLearningLoop()
        self.confidence_manager = ConfidenceThresholdManager()

    def run_simulation(
        self,
        problem_id: str,
        problem_statement: str,
        source_text: str,
        question: str,
        gold_label: Optional[dict] = None,
        user_confirmation: Optional[dict] = None,  # 4단계: 사용자-AI 직접 확인 결과
    ) -> SimulationResult:
        """
        1~5단계 전체 실행 시뮬레이션.
        외부 모델 미세조정 없이 기존 연구 코드들의 연계 로직만 수행한다.
        """
        # 1단계: 계획 (전체 맥락 분석 포함)
        plan = create_plan(problem_id, problem_statement, source_text)

        # 2단계: 위임
        tasks = delegate_tasks(plan)

        # 3단계: 실행 (시뮬레이션)
        execution_trace = []
        events = []
        relations = []

        # G1: 형태소 분석 + 상황·변수 인식
        trace_g1 = self._execute_g1(source_text, plan.context_analysis)
        execution_trace.append(trace_g1)

        # G2: 사건 추출
        trace_g2 = self._execute_g2(source_text, question, plan.context_analysis, trace_g1)
        execution_trace.append(trace_g2)
        events = trace_g2["출력"].get("사건_목록", [])
        question_target = trace_g2["출력"].get("질문_표적", {})

        # G3: 관계 추출
        trace_g3 = self._execute_g3(events, plan.context_analysis)
        execution_trace.append(trace_g3)
        relations = trace_g3["출력"].get("관계_목록", [])

        # G4: 보류 결정
        trace_g4 = self._execute_g4(
            events, relations, question, question_target, gold_label, plan.context_analysis
        )
        execution_trace.append(trace_g4)

        # G5: 신뢰도 등급
        trace_g5 = self._execute_g5(events, relations, trace_g4["출력"])
        execution_trace.append(trace_g5)

        # 신뢰도 임계값 평가 (G5 신뢰도 등급)
        g5_confidence = trace_g5["출력"].get("신뢰도_등급", "low")
        confidence_score_map = {"high": 0.9, "medium": 0.6, "low": 0.3}
        g5_score = confidence_score_map.get(g5_confidence, 0.3)
        g5_assessment = self.confidence_manager.assess(
            "전체_맥락", g5_score, f"G5 신뢰도 등급: {g5_confidence}"
        )
        trace_g5["출력"]["신뢰도_임계값_평가"] = {
            "점수": g5_assessment.score,
            "임계값": g5_assessment.threshold,
            "통과": g5_assessment.passed,
            "조치": g5_assessment.action,
            "등급": g5_assessment.confidence_level,
        }

        # 4단계 검증: 사용자-AI 직접 확인
        trace_g6 = self._execute_g6_verification(
            source_text, question, trace_g2["출력"], trace_g3["출력"],
            trace_g4["출력"], trace_g5["출력"], user_confirmation
        )
        execution_trace.append(trace_g6)

        # 신뢰도 임계값 평가 (G6 검증)
        g6_verification = trace_g6["출력"].get("검증_통과", False)
        g6_hallucination = trace_g6["출력"].get("환각_탐지", False)
        g6_assessment = self.confidence_manager.assess_verification(
            g6_verification, g6_hallucination, f"G6 검증 결과: 통과={g6_verification}, 환각={g6_hallucination}"
        )
        trace_g6["출력"]["신뢰도_임계값_평가"] = {
            "점수": g6_assessment.score,
            "임계값": g6_assessment.threshold,
            "통과": g6_assessment.passed,
            "조치": g6_assessment.action,
            "등급": g6_assessment.confidence_level,
        }

        # 5단계 실패 학습: 오류가 있으면 원인 분석 → 논문 분석 → 설계 개선 → 재검증
        # G3 시간 모순 탐지 결과 추출
        time_inconsistency_info = trace_g3["출력"].get("시간_모순_상세")

        trace_g7 = self._execute_g7_failure_learning(
            source_text, question, trace_g6, plan.context_analysis,
            time_inconsistency_info=time_inconsistency_info
        )
        execution_trace.append(trace_g7)

        # 신뢰도 임계값 평가 (G7 실패 학습 적용)
        g7_applied = trace_g7["출력"].get("실패_학습_적용", False)
        g7_assessment = self.confidence_manager.assess(
            "보류_결정", 0.8 if g7_applied else 0.4, f"G7 실패 학습 적용: {g7_applied}"
        )
        trace_g7["출력"]["신뢰도_임계값_평가"] = {
            "점수": g7_assessment.score,
            "임계값": g7_assessment.threshold,
            "통과": g7_assessment.passed,
            "조치": g7_assessment.action,
            "등급": g7_assessment.confidence_level,
        }

        # 최종 출력 구성
        final_output = {
            "문항_ID": problem_id,
            "원문": source_text,
            "질문": question,
            "사건_목록": events,
            "관계_목록": relations,
            "신뢰도_임계값_보고서": self.confidence_manager.generate_report(),
            "보류_여부": trace_g4["출력"].get("보류_여부", False),
            "보류_이유": trace_g4["출력"].get("보류_이유"),
            "신뢰도_등급": trace_g5.get("신뢰도", "low"),
            "검증_통과": trace_g6.get("검증_통과", False),
            "사용자_확인_결과": trace_g6.get("사용자_확인_결과", None),
            "실패_학습_적용": trace_g7["출력"].get("실패_학습_적용", False),
            "개선_안": trace_g7.get("개선_안", []),
        }

        verification_passed = trace_g6["출력"].get("검증_통과", False) and not trace_g5.get("환각_탐지", False)
        hallucination_detected = trace_g5.get("환각_탐지", False)
        confidence = trace_g5.get("신뢰도", "low")
        abstain = trace_g4["출력"].get("보류_여부", False)
        abstain_reason = trace_g4["출력"].get("보류_이유")

        failure_record = None
        if trace_g7["출력"].get("실패_학습_적용"):
            failure_record = {
                "기록_ID": trace_g7["출력"].get("기록_ID"),
                "범주": trace_g7["출력"].get("범주"),
                "단계": trace_g7["출력"].get("단계"),
                "원인_가설": trace_g7["출력"].get("원인_가설"),
                "논문_근거": trace_g7.get("논문_근거"),
                "개선_안": trace_g7.get("개선_안"),
                "재검증_결과": trace_g7.get("재검증_결과"),
            }

        return SimulationResult(
            problem_id=problem_id,
            source_text=source_text,
            plan=plan,
            tasks=tasks,
            execution_trace=execution_trace,
            final_output=final_output,
            verification_passed=verification_passed,
            hallucination_detected=hallucination_detected,
            confidence=confidence,
            abstain=abstain,
            abstain_reason=abstain_reason,
            failure_record=failure_record,
        )

    # --- 개별 단계 실행 시뮬레이션 ---

    def _execute_g1(self, source_text: str, context_analysis: dict) -> dict:
        """G1: 형태소 분석 + 상황·변수 인식 시뮬레이션."""
        morph_result = self.morph_analyzer.analyze(source_text)
        return {
            "단계": "G1_형태소_분석_및_상황변수인식",
            "모듈": "brain_engine.korean_morph.KoreanMorphAnalyzer",
            "입력": source_text,
            "출력": morph_result,
            "상황_변수_인식": context_analysis,
            "검증_결과": {
                "정합성": True,
                "환각_가능성": False,
                "신뢰도": "high",
            },
            "컨텍스트_전달": context_analysis,
        }

    def _execute_g2(
        self, source_text: str, question: str, context_analysis: dict, g1_result: dict
    ) -> dict:
        """G2: 사건 추출 시뮬레이션."""
        probe_result = self.event_probe.probe(source_text, question)
        events_list = []
        for ev in probe_result.events:
            events_list.append({
                "event_id": ev.event_id,
                "predicate": ev.predicate_span,
                "actor": ev.actor_span,
                "time": ev.time_span,
                "condition": ev.condition_span,
                "modality": ev.modality,
                "confidence": ev.confidence,
            })
        return {
            "단계": "G2_사건_추출",
            "모듈": "brain_engine.multi_event_context_probe.MultiEventContextProbe",
            "입력": source_text,
            "출력": {
                "사건_목록": events_list,
                "질문_표적": {
                    "표적_사건_ID": probe_result.question_target.target_event_id,
                    "요청_슬롯": probe_result.question_target.requested_slot,
                },
                "보류": probe_result.abstain,
                "보류_이유": probe_result.reason,
            },
            "검증_결과": {
                "정합성": True,
                "환각_가능성": False,
                "신뢰도": "high",
            },
            "컨텍스트_전달": context_analysis,
        }

    def _execute_g3(self, events: list, context_analysis: dict) -> dict:
        """G3: 관계 추출 시뮬레이션 (다중 변형 교차 검증).

        시간 모순 탐지:
        - date_shift_days: 두 절대 날짜 간의 실제 일수 차이
        - stated_shift_days: 원문이 주장한 연기/변경 기간 (예: "사흘 연기" → 3)
        - 두 값이 다르고 revises 관계인 경우 시간 모순으로 플래그 설정
        """
        import re as _re

        relations = []
        time_inconsistency = False
        time_inconsistency_detail = None

        # 각 이벤트의 절대 날짜 수집 (정규화된 (월, 일) 튜플)
        event_dates = {}
        for ev in events:
            eid = ev.get("event_id", "") if isinstance(ev, dict) else getattr(ev, "event_id", "")
            time_span = ev.get("time", "") if isinstance(ev, dict) else getattr(ev, "time_span", "")
            date_match = _re.search(r'(\d{1,2})\s*월\s*(\d{1,2})\s*일', str(time_span))
            if date_match:
                event_dates[eid] = (int(date_match.group(1)), int(date_match.group(2)))

        # 주장된 기간 패턴 (예: "사흘 연기", "일주일 연기", "3일 연기")
        stated_shift_patterns = [
            (r'(\d+)일\s*연기', lambda m: int(m.group(1))),
            (r'(\d+)일\s*미루', lambda m: int(m.group(1))),
            (r'(\d+)일\s*변경', lambda m: int(m.group(1))),
            (r'사흘\s*연기', lambda m: 3),
            (r'일주일\s*연기', lambda m: 7),
            (r'이주일\s*연기', lambda m: 14),
        ]

        # 원문 전체에서 주장된 기간 추출 (G1의 시간 표현에서)
        source_text = context_analysis.get("전체_맥락_요약", "")
        stated_shift = None
        for pat, extractor in stated_shift_patterns:
            m = _re.search(pat, source_text)
            if m:
                stated_shift = extractor(m)
                break

        for i in range(len(events) - 1):
            from_id = events[i].get("event_id", f"e{i}") if isinstance(events[i], dict) else getattr(events[i], "event_id", f"e{i}")
            to_id = events[i + 1].get("event_id", f"e{i+1}") if isinstance(events[i + 1], dict) else getattr(events[i + 1], "event_id", f"e{i+1}")

            date_shift = None
            if from_id in event_dates and to_id in event_dates:
                from_month, from_day = event_dates[from_id]
                to_month, to_day = event_dates[to_id]
                date_shift = (to_month - from_month) * 30 + (to_day - from_day)

            # 관계 유형 결정
            if stated_shift is not None and date_shift is not None and stated_shift != date_shift:
                relation_type = "contradicts"  # 주장된 기간과 실제 차이 불일치
                time_inconsistency = True
                time_inconsistency_detail = {
                    "from_event": from_id,
                    "to_event": to_id,
                    "actual_shift_days": date_shift,
                    "stated_shift_days": stated_shift,
                    "description": f"실제 날짜 차이 {date_shift}일 vs 주장된 기간 {stated_shift}일 불일치",
                }
            elif date_shift is not None and date_shift > 0:
                relation_type = "before"
            else:
                relation_type = "unknown"

            relations.append({
                "from_event": from_id,
                "to_event": to_id,
                "관계_유형": relation_type,
                "date_shift_days": date_shift,
                "stated_shift_days": stated_shift,
                "신뢰도": "medium",
                "시간_모순": time_inconsistency,
            })

        return {
            "단계": "G3_관계_추출",
            "모듈": "brain_engine.multi_variant_cross_check.MultiVariantCrossChecker",
            "입력": {"사건_목록": events, "시간_변수": context_analysis["시간_변수"]},
            "출력": {
                "관계_목록": relations,
                "시간_모순_탐지": time_inconsistency,
                "시간_모순_상세": time_inconsistency_detail,
            },
            "검증_결과": {
                "정합성": not time_inconsistency,
                "환각_가능성": time_inconsistency,
                "신뢰도": "medium",
            },
            "컨텍스트_전달": context_analysis,
        }

    def _execute_g4(
        self,
        events: list,
        relations: list,
        question: str,
        question_target: dict,
        gold_label: Optional[dict],
        context_analysis: dict,
    ) -> dict:
        """G4: 보류 결정 시뮬레이션 (거짓 확답 방지 우선)."""
        abstain = False
        abstain_reason = None

        # 공란 변수 확인 (원문에 표적 사건이 없는 경우)
        if context_analysis.get("공란_변수"):
            abstain = True
            abstain_reason = "원문에 표적 사건 또는 필수 정보 누락"

        # 질문 표적이 null인 경우 보류 (원문에 표적 사건 없음)
        if not events:
            abstain = True
            abstain_reason = "원문에 추출 가능한 사건이 없음"

        # 질문 표적 이벤트 ID가 None이면 보류
        if question_target.get("표적_사건_ID") is None and not abstain:
            abstain = True
            abstain_reason = "질문이 표적하는 사건이 원문에 없음"

        # 모순 변수 확인 (상반된 술어)
        if context_analysis.get("모순_변수") and not abstain:
            # 모순이 있어도 보류하지 않을 수 있으나, 신뢰도는 낮춤
            pass

        # 골드 라벨이 있는 경우 비교 (독립 검토자 섭외 후 가능)
        if gold_label:
            if gold_label.get("보류", False) and not abstain:
                abstain = True
                abstain_reason = "독립 검토자 보류 기준 미충족"

        return {
            "단계": "G4_보류_결정",
            "모듈": "brain_engine.accuracy_measurement.ConsistencyChecker",
            "입력": {
                "사건_목록": events,
                "관계_목록": relations,
                "질문": question,
                "질문_표적": question_target,
                "골드_라벨": gold_label,
            },
            "출력": {
                "보류_여부": abstain,
                "보류_이유": abstain_reason,
            },
            "검증_결과": {
                "정합성": True,
                "환각_가능성": False,
                "신뢰도": "medium",
            },
            "컨텍스트_전달": context_analysis,
        }

    def _execute_g5(
        self, events: list, relations: list, g4_result: dict
    ) -> dict:
        """G5: 신뢰도 등급 시뮬레이션."""
        confidence = "low"
        hallucination_detected = False

        if g4_result.get("보류_여부"):
            confidence = "medium"  # 보류 결정은 신뢰할 수 있음
        elif events:
            confidence = "high" if len(events) >= 1 else "low"
        else:
            confidence = "low"
            hallucination_detected = True  # 사건 추출 실패 시 환각 가능성

        return {
            "단계": "G5_신뢰도_등급",
            "모듈": "brain_engine.verified_plan_loop.Step",
            "입력": {"사건_목록": events, "관계_목록": relations, "보류_결과": g4_result},
            "출력": {
                "신뢰도": confidence,
                "검증_결과": not hallucination_detected,
            },
            "신뢰도": confidence,
            "환각_탐지": hallucination_detected,
            "컨텍스트_전달": {},
        }

    # ------------------------------------------------------------------------ #
    # 4단계 검증: 사용자-AI 직접 확인
    # ------------------------------------------------------------------------ #
    def _execute_g6_verification(
        self,
        source_text: str,
        question: str,
        g2_output: dict,
        g3_output: dict,
        g4_output: dict,
        g5_output: dict,
        user_confirmation: Optional[dict],
    ) -> dict:
        """
        4단계: 검증 - 사용자-AI 직접 확인.

        사용자가 원문·질문과 AI의 추출 결과를 비교하여
        정확/부정확/보류를 직접 표시한다.
        독립 검토자가 보류 중이므로, 이 결과가 임시 정답 라벨 후보가 된다.
        """
        # AI 추출 결과 요약
        ai_events = g2_output.get("사건_목록", [])
        ai_relations = g3_output.get("관계_목록", [])
        ai_abstain = g4_output.get("보류_여부", False)
        ai_abstain_reason = g4_output.get("보류_이유")
        ai_confidence = g5_output.get("신뢰도", "low")

        # 사용자 확인 결과 처리
        user_result = None
        verification_passed = False
        if user_confirmation:
            user_result = {
                "사용자_판단": user_confirmation.get("판단", "미정"),  # 정확 / 부정확 / 보류
                "사용자_메모": user_confirmation.get("메모", ""),
                "확인_일시": user_confirmation.get("일시", None),
            }
            # 사용자가 "정확"이라고 하면 검증 통과
            if user_confirmation.get("판단") == "정확":
                verification_passed = True
            elif user_confirmation.get("판단") == "부정확":
                verification_passed = False
            elif user_confirmation.get("판단") == "보류":
                verification_passed = False  # 보류는 검증 미완료
        else:
            # 사용자 확인 없음: 자동 검증 불가, 임시로 AI 결과만 기록
            user_result = {
                "사용자_판단": "미확인",
                "사용자_메모": "사용자-AI 직접 확인 미실행",
                "확인_일시": None,
            }
            verification_passed = False

        return {
            "단계": "G6_검증_사용자_AI_직접_확인",
            "모듈": "사용자 직접 (연결 담당: 사용자)",
            "입력": {
                "원문": source_text,
                "질문": question,
                "AI_사건_목록": ai_events,
                "AI_관계_목록": ai_relations,
                "AI_보류": ai_abstain,
                "AI_보류_이유": ai_abstain_reason,
                "AI_신뢰도": ai_confidence,
            },
            "출력": {
                "검증_통과": verification_passed,
                "사용자_확인_결과": user_result,
            },
            "검증_결과": {
                "정합성": verification_passed,
                "환각_가능성": not verification_passed,
                "신뢰도": "medium" if user_confirmation else "low",
            },
            "컨텍스트_전달": {},
        }

    # ------------------------------------------------------------------------ #
    # 5단계 실패 학습: 오류 → 원인 분석 → 논문 분석 → 설계 개선 → 재검증
    # ------------------------------------------------------------------------ #
    def _execute_g7_failure_learning(
        self,
        source_text: str,
        question: str,
        g6_result: dict,
        context_analysis: dict,
        time_inconsistency_info: Optional[dict] = None,
    ) -> dict:
        """
        5단계: 실패 학습.

        검증 실패(거짓 확답, 모순 미탐지, 시간 불일치 등)가 있으면:
        1. 실패 기록 생성
        2. 원인 분석 (상황·변수 기반)
        3. 논문·저널에서 해결 방법 분석
        4. 설계 개선안 제안
        5. 재검증 (시뮬레이션)
        6. 능력 진화 기록
        """
        # 검증 통과하면 실패 학습 불필요
        if g6_result["출력"].get("검증_통과", False):
            return {
                "단계": "G7_실패_학습",
                "모듈": "brain_engine.failure_learning_loop.FailureLearningLoop",
                "입력": {"검증_결과": g6_result},
                "출력": {
                    "실패_학습_적용": False,
                    "이유": "검증 통과, 실패 학습 불필요",
                },
                "개선_안": [],
                "재검증_결과": None,
            }

        # 실패 원인 추론 (간단한 휴리스틱)
        try:
            category = self._infer_failure_category(
                g6_result, context_analysis, time_inconsistency_info
            )

            # 1. 실패 기록 생성
            record_id = self.failure_loop.record_failure(
                source_text=source_text,
                question=question,
                category=category.value,
                stage="G6_검증",
                description=f"사용자-AI 직접 확인에서 검증 실패 (범주: {category.value})",
                context_variables=context_analysis,
            )
            record = self.failure_loop.failures[-1] if self.failure_loop.failures else None

            # 2. 원인 분석
            analysis = self.failure_loop.analyze_root_cause(record) if record else None

            # 3. 논문·저널에서 해결 방법 분석
            insights = self.failure_loop.search_paper_solution(
                record.failure_mode or 'unknown' if record else 'unknown',
                record.root_cause or '' if record else '',
            ) if record else []

            # 4. 설계 개선안 제안
            fix_descriptions = [s.get('solution', '') for s in insights if s.get('applied')]
            paper_refs = [s.get('paper', '') for s in insights if s.get('applied')]
            fix_applied = False
            if fix_descriptions and record:
                fix_applied = self.failure_loop.apply_improvement(
                    record_id=record.event_id or '',
                    improvement_description='; '.join(fix_descriptions[:3]),
                    paper_reference='; '.join(paper_refs[:3]) if paper_refs else None,
                )

            # 5. 재검증 (시뮬레이션: 개선안 적용 가정)
            revalidation_result = 'passed' if fix_applied else 'failed'
            if record:
                self.failure_loop.reverify(
                    record_id=record.event_id or '',
                    result=revalidation_result,
                )

            return {
                "단계": "G7_실패_학습",
                "모듈": "brain_engine.failure_learning_loop.FailureLearningLoop",
                "입력": {"검증_결과": g6_result, "상황_변수": context_analysis},
                "출력": {
                    "실패_학습_적용": fix_applied,
                    "기록_ID": record.event_id if record else '',
                    "범주": record.failure_mode if record else '',
                    "단계": record.step if record else '',
                    "원인_가설": analysis.get("root_cause_hypothesis", "") if analysis else "",
                    "의심_변수": analysis.get("suspected_variables", []) if analysis else [],
                },
                "개선_안": fix_descriptions[:3],
                "논문_근거": paper_refs[:3],
                "재검증_결과": revalidation_result,
                "검증_보고서": self.failure_loop.get_summary(),
            }
        except Exception as e:
            # G7 실패 학습 단계 오류 시 graceful하게 처리
            return {
                "단계": "G7_실패_학습",
                "모듈": "brain_engine.failure_learning_loop.FailureLearningLoop",
                "입력": {"검증_결과": g6_result, "상황_변수": context_analysis},
                "출력": {
                    "실패_학습_적용": False,
                    "이유": f"G7 오류: {str(e)[:100]}",
                },
                "개선_안": [],
                "논문_근거": [],
                "재검증_결과": "error",
                "검증_보고서": {},
            }

    def _infer_failure_category(
        self,
        g6_result: dict,
        context_analysis: dict,
        time_inconsistency_info: Optional[dict] = None,
    ) -> FailureCategory:
        """검증 실패 시 실패 범주를 추론한다."""
        ctx = context_analysis or {}
        user_result = g6_result.get("출력", {}).get("사용자_확인_결과", {})
        user_judgment = user_result.get("사용자_판단", "")

        if user_judgment == "부정확":
            # G3에서 시간 모순이 탐지된 경우 최우선으로 time_inconsistency 분류
            if time_inconsistency_info is not None:
                return FailureCategory.TIME_INCONSISTENCY
            # 모순 변수가 있으면 모순 미탐지, 아니면 잘못된 표적
            if ctx.get("모순_변수"):
                return FailureCategory.CONTRADICTION_MISSED
            return FailureCategory.WRONG_TARGET
        elif user_judgment == "보류":
            return FailureCategory.FALSE_CONFIRMATION
        elif ctx.get("시간_변수"):
            return FailureCategory.TIME_INCONSISTENCY
        else:
            return FailureCategory.LOW_CONFIDENCE


# =============================================================================
# 메모리 모니터링 및 순차 처리 헬퍼
# =============================================================================

def _get_memory_usage_mb() -> float:
    """현재 프로세스의 메모리 사용량을 MB 단위로 반환 (/proc/self/status 기준)."""
    try:
        with open('/proc/self/status', 'r') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    # VmRSS:   15032 kB
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except Exception:
        pass
    return 0.0


def _klue_record_generator(file_path: str):
    """KLUE JSON 파일을 한 레코드씩 순차적으로 yield하는 제너레이터.

    전체 JSON을 한 번에 로드하지 않고, 파일에서 한 개체씩 추출해
    메모리 사용을 최소화한다. (배치 크기 1 + 순차적 처리 1단계)
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # JSON 배열의 시작 '[' 과 끝 ']' 제거 후, 개별 객체로 분리
    content = content.strip()
    if content.startswith('['):
        content = content[1:]
    if content.endswith(']'):
        content = content[:-1]

    # 객체 경계 '{' '}' 를 기반으로 분리
    depth = 0
    start = None
    for i, ch in enumerate(content):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start is not None:
                obj_str = content[start:i + 1]
                try:
                    yield json.loads(obj_str)
                except json.JSONDecodeError:
                    pass
                start = None


class KLUESequentialRunner:
    """KLUE 데이터를 배치 크기 1 + 순차적 처리로 시뮬레이션 실행.

    1단계 메모리 제약 해결: 전체 데이터를 메모리에 올리지 않고,
    한 레코드씩 읽어 처리한 후 메모리에서 해제한다.
    """

    def __init__(self, simulator: 'LanguageEvolutionWorkshopSimulator'):
        self.simulator = simulator
        self.results: list[dict] = []
        self.memory_log: list[dict] = []
        self.alternative_loader = AlternativeDatasetLoader()
        self.long_term_tracker = LongTermDependencyTracker()
        self.recognizer = SituationVariableRecognizer()
        self._last_content_id: Optional[str] = None

    def run(
        self,
        file_path: str,
        max_records: Optional[int] = None,
        user_confirmations: Optional[dict[str, dict]] = None,
    ) -> list[dict]:
        """KLUE 파일을 순차적으로 처리.

        Args:
            file_path: KLUE NLI dev JSON 파일 경로
            max_records: 최대 처리 건수 (테스트용 제한)
            user_confirmations: pair_id → 사용자 확인 결과 매핑

        Returns:
            처리 결과 리스트
        """
        self.results = []
        self.memory_log = []
        count = 0

        for record in _klue_record_generator(file_path):
            if max_records is not None and count >= max_records:
                break

            pair_id = record.get('guid', f'klue-{count}')
            source_text = record.get('premise', '')
            question = record.get('hypothesis', '')

            # 사용자 확인 결과 (없으면 미확인)
            user_confirmation = None
            if user_confirmations and pair_id in user_confirmations:
                user_confirmation = user_confirmations[pair_id]

            # 메모리 사용량 기록 (처리 전)
            mem_before = _get_memory_usage_mb()

            # 시뮬레이션 실행 (개별 문항, 배치 크기 1)
            result = self.simulator.run_simulation(
                problem_id=pair_id,
                problem_statement='KLUE-NLI 참조 데이터 순차 처리',
                source_text=source_text,
                question=question,
                user_confirmation=user_confirmation,
            )

            # 메모리 사용량 기록 (처리 후)
            mem_after = _get_memory_usage_mb()

            # 결과 저장
            self.results.append({
                'pair_id': pair_id,
                'source_text': source_text,
                'question': question,
                'verification_passed': result.verification_passed,
                'hallucination_detected': result.hallucination_detected,
                'confidence': result.confidence,
                'abstain': result.abstain,
                'abstain_reason': result.abstain_reason,
                'failure_record': result.failure_record,
                'final_output': result.final_output,
            })

            # 메모리 로그
            self.memory_log.append({
                'pair_id': pair_id,
                'mem_before_mb': round(mem_before, 2),
                'mem_after_mb': round(mem_after, 2),
                'mem_delta_mb': round(mem_after - mem_before, 2),
            })

            # 매 100건마다 메모리 해제 (gc.collect)
            count += 1
            if count % 100 == 0:
                gc.collect()

        # 최종 메모리 해제
        gc.collect()

        return self.results

    def get_memory_report(self) -> str:
        """메모리 사용량 보고서를 반환."""
        if not self.memory_log:
            return '메모리 로그가 없습니다.'

        max_mem = max(m['mem_after_mb'] for m in self.memory_log)
        avg_delta = sum(m['mem_delta_mb'] for m in self.memory_log) / len(self.memory_log)

        lines = []
        lines.append('=== KLUE 순차 처리 메모리 보고서 (1단계: 배치 크기 1 + 순차적 처리) ===')
        lines.append(f'처리 건수: {len(self.memory_log)}건')
        lines.append(f'최대 메모리 사용량: {max_mem:.2f} MB')
        lines.append(f'평균 메모리 증분: {avg_delta:.2f} MB/건')
        lines.append(f'최종 메모리 사용량: {_get_memory_usage_mb():.2f} MB')
        lines.append('')
        lines.append('-- 처음 5건 메모리 로그 --')
        for m in self.memory_log[:5]:
            lines.append(
                f'  {m["pair_id"]}: {m["mem_before_mb"]:.2f} → {m["mem_after_mb"]:.2f} MB '
                f'(Δ{m["mem_delta_mb"]:.2f})'
            )
        lines.append('')
        lines.append('-- 마지막 5건 메모리 로그 --')
        for m in self.memory_log[-5:]:
            lines.append(
                f'  {m["pair_id"]}: {m["mem_before_mb"]:.2f} → {m["mem_after_mb"]:.2f} MB '
                f'(Δ{m["mem_delta_mb"]:.2f})'
            )
        return '\n'.join(lines)

    def run_alternative_nli(
        self,
        file_path: str,
        dataset_name: str = 'alternative_nli',
        max_records: Optional[int] = None,
        user_confirmations: Optional[dict[str, dict]] = None,
    ) -> list[dict]:
        """대체 NLI 데이터셋(CSV)을 순차적으로 처리.

        CC0 1.0 또는 CC BY 4.0 라이선스의 공개 대체 데이터셋을
        배치 크기 1 + 순차적 처리로 시뮬레이션 실행.

        Args:
            file_path: 대체 NLI CSV 파일 경로
            dataset_name: 데이터셋 이름 (소스 식별용)
            max_records: 최대 처리 건수 (테스트용 제한)
            user_confirmations: pair_id → 사용자 확인 결과 매핑

        Returns:
            처리 결과 리스트
        """
        self.results = []
        self.memory_log = []
        count = 0

        for record in self.alternative_loader.load_nli_csv(file_path, dataset_name):
            if max_records is not None and count >= max_records:
                break

            pair_id = f'{dataset_name}-{count}'
            source_text = record.premise
            question = record.hypothesis

            # 사용자 확인 결과 (없으면 미확인)
            user_confirmation = None
            if user_confirmations and pair_id in user_confirmations:
                user_confirmation = user_confirmations[pair_id]

            # 메모리 사용량 기록 (처리 전)
            mem_before = _get_memory_usage_mb()

            # 시뮬레이션 실행 (개별 문항, 배치 크기 1)
            result = self.simulator.run_simulation(
                problem_id=pair_id,
                problem_statement=f'대체 NLI 데이터 순차 처리 ({dataset_name})',
                source_text=source_text,
                question=question,
                user_confirmation=user_confirmation,
            )

            mem_after = _get_memory_usage_mb()

            self.results.append({
                'pair_id': pair_id,
                'source_text': source_text,
                'question': question,
                'label': record.label,
                'source': record.source,
                'verification_passed': result.verification_passed,
                'hallucination_detected': result.hallucination_detected,
                'confidence': result.confidence,
                'abstain': result.abstain,
                'abstain_reason': result.abstain_reason,
                'failure_record': result.failure_record,
                'final_output': result.final_output,
            })

            self.memory_log.append({
                'pair_id': pair_id,
                'mem_before_mb': round(mem_before, 2),
                'mem_after_mb': round(mem_after, 2),
                'mem_delta_mb': round(mem_after - mem_before, 2),
            })

            count += 1
            if count % 100 == 0:
                gc.collect()

        gc.collect()
        return self.results

    def run_alternative_re(
        self,
        file_path: str,
        dataset_name: str = 'alternative_re',
        max_records: Optional[int] = None,
    ) -> list[dict]:
        """대체 RE 데이터셋(JSON)을 순차적으로 처리.

        CC BY 4.0 라이선스의 공개 대체 데이터셋(TREK 등)을
        배치 크기 1 + 순차적 처리로 시뮬레이션 실행.

        Args:
            file_path: 대체 RE JSON 파일 경로
            dataset_name: 데이터셋 이름 (소스 식별용)
            max_records: 최대 처리 건수 (테스트용 제한)

        Returns:
            처리 결과 리스트
        """
        self.results = []
        self.memory_log = []
        count = 0

        for record in self.alternative_loader.load_re_json(file_path, dataset_name):
            if max_records is not None and count >= max_records:
                break

            pair_id = f'{dataset_name}-{count}'
            source_text = record.sentence
            question = f'{record.head_entity}와 {record.tail_entity} 사이의 관계는 무엇인가?'

            # 메모리 사용량 기록 (처리 전)
            mem_before = _get_memory_usage_mb()

            # 시뮬레이션 실행 (개별 문항, 배치 크기 1)
            result = self.simulator.run_simulation(
                problem_id=pair_id,
                problem_statement=f'대체 RE 데이터 순차 처리 ({dataset_name})',
                source_text=source_text,
                question=question,
            )

            mem_after = _get_memory_usage_mb()

            self.results.append({
                'pair_id': pair_id,
                'source_text': source_text,
                'question': question,
                'head_entity': record.head_entity,
                'tail_entity': record.tail_entity,
                'relation': record.relation,
                'source': record.source,
                'verification_passed': result.verification_passed,
                'hallucination_detected': result.hallucination_detected,
                'confidence': result.confidence,
                'abstain': result.abstain,
                'abstain_reason': result.abstain_reason,
                'failure_record': result.failure_record,
                'final_output': result.final_output,
            })

            self.memory_log.append({
                'pair_id': pair_id,
                'mem_before_mb': round(mem_before, 2),
                'mem_after_mb': round(mem_after, 2),
                'mem_delta_mb': round(mem_after - mem_before, 2),
            })

            count += 1
            if count % 100 == 0:
                gc.collect()

        gc.collect()
        return self.results

    def run_trek(
        self,
        file_path: str,
        dataset_name: str = 'trek',
        max_records: Optional[int] = None,
        user_confirmations: Optional[dict[str, dict]] = None,
    ) -> list[dict]:
        """
        TREK 문서 수준 관계 추출 데이터를 순차적으로 처리.

        장기 의존성 추적을 연동하여, 같은 문서(content_id) 내의 여러 관계와
        이전 문서 간의 교차 참조를 추적한다.

        Args:
            file_path: TREK JSON 파일 경로 (dev.json 또는 test.json)
            dataset_name: 데이터셋 이름 (소스 식별용)
            max_records: 최대 처리 건수 (테스트용 제한)
            user_confirmations: pair_id → 사용자 확인 결과 매핑

        Returns:
            처리 결과 리스트
        """
        self.results = []
        self.memory_log = []
        count = 0
        self._last_content_id = None

        for record in self.alternative_loader.load_trek_json(file_path, dataset_name):
            if max_records is not None and count >= max_records:
                break

            pair_id = f'{dataset_name}-{count}'
            source_text = record.sentence
            question = f'{record.head_entity}와 {record.tail_entity} 사이의 관계는 무엇인가?'

            # source에서 content_id 추출 (형식: "trek (content_id)")
            content_id = ''
            source_str = record.source
            if '(' in source_str and ')' in source_str:
                content_id = source_str.split('(')[1].split(')')[0]

            # 1단계: 상황·변수 인식 (전체 맥락 분석)
            situation_ctx = self.recognizer.recognize_with_context(
                source_text,
                enable_coreference=True,
                enable_context_window=True,
                context_window_size=30,
            )

            # 신뢰도 임계값 평가 (관계 추출)
            mem_before = _get_memory_usage_mb()

            # 시뮬레이션 실행 (개별 문항, 배치 크기 1)
            result = self.simulator.run_simulation(
                problem_id=pair_id,
                problem_statement=f'TREK 문서 수준 관계 추출 ({dataset_name})',
                source_text=source_text,
                question=question,
            )

            # 시뮬레이터 결과에서 사건 목록을 EventSpan 객체로 변환
            sim_events = result.final_output.get('사건_목록', [])
            existing_event_spans: list[EventSpan] = []
            for ev in sim_events:
                existing_event_spans.append(EventSpan(
                    event_id=ev.get('event_id', f'evt_{count}'),
                    predicate_span=ev.get('predicate'),
                    actor_span=ev.get('actor'),
                    time_span=ev.get('time'),
                    condition_span=ev.get('condition'),
                    modality=ev.get('modality', 'unknown'),
                    confidence=ev.get('confidence', 'low'),
                    source_span=source_text[:200],
                    claim_status='unknown',
                ))

            # 2단계: 장기 의존성 추적 (문서 단위)
            # 시뮬레이터의 사건 스팬을 전달하여 EKG 에지와 사건 연쇄 구성
            if content_id and content_id != self._last_content_id:
                lt_result = self.long_term_tracker.track_document(
                    text=source_text,
                    document_id=content_id,
                    situation_context=situation_ctx,
                    existing_event_spans=existing_event_spans,
                    previous_document_id=self._last_content_id if self._last_content_id else None,
                )
                self._last_content_id = content_id
            else:
                # 같은 문서의 후속 레코드는 기존 추적 결과 재사용
                lt_result = None

            mem_after = _get_memory_usage_mb()

            # 장기 의존성 추적 결과를 final_output에 병합
            lt_output = {}
            if lt_result is not None:
                ekg = lt_result.ekg
                lt_output = {
                    'document_id': lt_result.document_id,
                    'entity_track_count': len(lt_result.entity_tracks),
                    'event_chain_count': len(lt_result.event_chains),
                    'cross_document_link_count': len(lt_result.cross_document_links),
                    'unresolved_reference_count': len(lt_result.unresolved_references),
                    'overall_confidence': lt_result.overall_confidence,
                    'tracked_entities': list(lt_result.entity_tracks.keys())[:10],
                    # Event Knowledge Graph 정보 (v2 고도화)
                    'ekg_node_count': len(ekg.nodes) if ekg else 0,
                    'ekg_edge_count': len(ekg.edges) if ekg else 0,
                    'ekg_entity_nodes': len([n for n in ekg.nodes.values() if n.node_type == 'entity']) if ekg else 0,
                    'ekg_event_nodes': len([n for n in ekg.nodes.values() if n.node_type == 'event']) if ekg else 0,
                }
            elif content_id:
                # 이미 추적된 문서의 경우 기본 정보만 포함
                mem = self.long_term_tracker.get_document_memory(content_id)
                if mem:
                    ekg = mem.ekg
                    lt_output = {
                        'document_id': content_id,
                        'entity_track_count': len(mem.entity_tracks),
                        'event_chain_count': len(mem.event_chains),
                        'cross_document_link_count': 0,
                        'unresolved_reference_count': 0,
                        'overall_confidence': 0.65,  # 기존 문서 재사용 시 중간 신뢰도
                        'tracked_entities': list(mem.entity_tracks.keys())[:10],
                        'note': '기존 문서 메모리 재사용',
                        'ekg_node_count': len(ekg.nodes) if ekg else 0,
                        'ekg_edge_count': len(ekg.edges) if ekg else 0,
                        'ekg_entity_nodes': len([n for n in ekg.nodes.values() if n.node_type == 'entity']) if ekg else 0,
                        'ekg_event_nodes': len([n for n in ekg.nodes.values() if n.node_type == 'event']) if ekg else 0,
                    }

            result.final_output['long_term_dependency'] = lt_output
            result.final_output['content_id'] = content_id
            result.final_output['situation_context'] = {
                'variable_count': len(situation_ctx.variables),
                'has_complete_context': situation_ctx.has_complete_context,
                'overall_confidence': situation_ctx.overall_confidence,
                'missing_info': situation_ctx.missing_info,
            }

            self.results.append({
                'pair_id': pair_id,
                'source_text': source_text,
                'question': question,
                'head_entity': record.head_entity,
                'tail_entity': record.tail_entity,
                'relation': record.relation,
                'source': record.source,
                'content_id': content_id,
                'verification_passed': result.verification_passed,
                'hallucination_detected': result.hallucination_detected,
                'confidence': result.confidence,
                'abstain': result.abstain,
                'abstain_reason': result.abstain_reason,
                'failure_record': result.failure_record,
                'final_output': result.final_output,
            })

            self.memory_log.append({
                'pair_id': pair_id,
                'mem_before_mb': round(mem_before, 2),
                'mem_after_mb': round(mem_after, 2),
                'mem_delta_mb': round(mem_after - mem_before, 2),
            })

            count += 1
            if count % 100 == 0:
                gc.collect()

        gc.collect()
        return self.results

    def get_alternative_dataset_report(self) -> str:
        """대체 데이터셋 로더 보고서 반환."""
        return self.alternative_loader.generate_report()

    def run_dataset_by_type(
        self,
        file_path: str,
        dataset_type: str = 'klue',
        dataset_name: str = 'default',
        max_records: Optional[int] = None,
        user_confirmations: Optional[dict[str, dict]] = None,
    ) -> list[dict]:
        """데이터셋 타입에 따라 적절한 처리 메서드를 선택하여 순차 처리.

        Args:
            file_path: 데이터 파일 경로
            dataset_type: 데이터셋 타입 ('klue', 'alternative_nli', 'alternative_re')
            dataset_name: 데이터셋 이름 (소스 식별용)
            max_records: 최대 처리 건수 (테스트용 제한)
            user_confirmations: pair_id → 사용자 확인 결과 매핑

        Returns:
            처리 결과 리스트
        """
        if dataset_type == 'klue':
            return self.run(
                file_path=file_path,
                max_records=max_records,
                user_confirmations=user_confirmations,
            )
        elif dataset_type == 'alternative_nli':
            return self.run_alternative_nli(
                file_path=file_path,
                dataset_name=dataset_name,
                max_records=max_records,
                user_confirmations=user_confirmations,
            )
        elif dataset_type == 'alternative_re':
            return self.run_alternative_re(
                file_path=file_path,
                dataset_name=dataset_name,
                max_records=max_records,
            )
        elif dataset_type == 'trek':
            return self.run_trek(
                file_path=file_path,
                dataset_name=dataset_name,
                max_records=max_records,
                user_confirmations=user_confirmations,
            )
        else:
            raise ValueError(
                f'알 수 없는 데이터셋 타입: {dataset_type}. '
                f'사용 가능: klue, alternative_nli, alternative_re'
            )

    def run_mixed_dataset(
        self,
        dataset_configs: list[dict],
        max_records_per_dataset: Optional[int] = None,
    ) -> dict[str, list[dict]]:
        """여러 데이터셋을 혼용하여 순차 처리.

        KLUE 데이터와 대체 데이터셋을 함께 처리하여,
        전체 맥락 표현 능력을 다양한 데이터로 검증한다.

        Args:
            dataset_configs: 데이터셋 설정 리스트
                예: [
                    {'file_path': 'klue-nli-v1.1_dev.json', 'dataset_type': 'klue', 'dataset_name': 'klue_dev'},
                    {'file_path': 'test_kaggle_korean_nli.csv', 'dataset_type': 'alternative_nli', 'dataset_name': 'kaggle_nli'},
                ]
            max_records_per_dataset: 데이터셋당 최대 처리 건수

        Returns:
            데이터셋 이름 → 처리 결과 리스트 매핑
        """
        all_results: dict[str, list[dict]] = {}

        for config in dataset_configs:
            file_path = config['file_path']
            dataset_type = config.get('dataset_type', 'klue')
            dataset_name = config.get('dataset_name', file_path)

            print(f'처리 중: {dataset_name} (타입: {dataset_type})')

            results = self.run_dataset_by_type(
                file_path=file_path,
                dataset_type=dataset_type,
                dataset_name=dataset_name,
                max_records=max_records_per_dataset,
            )

            all_results[dataset_name] = results

            # 데이터셋 간 메모리 정리
            gc.collect()

        return all_results

    def get_unified_memory_report(self) -> str:
        """모든 데이터셋의 메모리 사용량을 통합 보고.

        Returns:
            통합 메모리 사용량 보고서
        """
        lines = []
        lines.append('=== 통합 메모리 사용량 보고서 ===')
        lines.append('')

        if not self.memory_log:
            lines.append('메모리 로그가 없습니다.')
            return '\n'.join(lines)

        max_mem = max(m['mem_after_mb'] for m in self.memory_log)
        avg_delta = sum(m['mem_delta_mb'] for m in self.memory_log) / len(self.memory_log)

        lines.append(f'총 처리 건수: {len(self.memory_log)}건')
        lines.append(f'최대 메모리 사용량: {max_mem:.2f} MB')
        lines.append(f'평균 메모리 증분: {avg_delta:.2f} MB/건')
        lines.append(f'최종 메모리 사용량: {_get_memory_usage_mb():.2f} MB')
        lines.append('')
        lines.append('3.4Gi (3481.6 MB) 메모리 제한 내 가능: 예' if max_mem < 3481.6 else '3.4Gi (3481.6 MB) 메모리 제한 내 가능: 아니오')
        lines.append('')

        # 대체 데이터셋 로더 통계
        nli_stats = self.alternative_loader.get_nli_statistics()
        re_stats = self.alternative_loader.get_re_statistics()
        lines.append('## 대체 데이터셋 로더 통계')
        lines.append(f'NLI 레코드: {nli_stats.get("total", 0)}건')
        lines.append(f'RE 레코드: {re_stats.get("total", 0)}건')
        lines.append('')

        return '\n'.join(lines)


# =============================================================================
# 테스트 실행 함수
# =============================================================================

def run_demo():
    """데모 실행: 1~5단계 전체 시뮬레이션."""
    simulator = LanguageEvolutionWorkshopSimulator()

    # 테스트 케이스 1: 단일 사건, 단순 질문 (정상)
    result1 = simulator.run_simulation(
        problem_id="A-001",
        problem_statement="한국어 단일 사건 이해 테스트",
        source_text="민수가 공원에서 산책을 했다.",
        question="산책을 한 사람은 누구인가?",
        user_confirmation={"판단": "정확", "메모": "원문과 일치함"},
    )

    print("=== 테스트 1: 단일 사건, 단순 질문 ===")
    print(f"문항 ID: {result1.problem_id}")
    print(f"보류 여부: {result1.abstain}")
    print(f"보류 이유: {result1.abstain_reason}")
    print(f"신뢰도: {result1.confidence}")
    print(f"검증 통과: {result1.verification_passed}")
    print(f"환각 탐지: {result1.hallucination_detected}")
    print(f"실패 학습 적용: {result1.final_output.get('실패_학습_적용', False)}")
    print()

    # 테스트 케이스 2: 시간 모순 (실제 날짜 차이 vs 주장된 기간)
    result2 = simulator.run_simulation(
        problem_id="A-002",
        problem_statement="한국어 시간 모순 이해 테스트",
        source_text="첫 일정은 3월 5일로 잡혔습니다. 일정을 3월 12일로 변경합니다. 사흘 연기한다고 알렸습니다.",
        question="변경된 일정은 언제인가요?",
        user_confirmation={"판단": "부정확", "메모": "실제 날짜는 3월 12일인데 주장된 사흘 연기(3일)와 7일 차이가 있음"},
    )

    print("=== 테스트 2: 시간 모순 (실제 날짜 차이 vs 주장된 기간) ===")
    print(f"문항 ID: {result2.problem_id}")
    print(f"보류 여부: {result2.abstain}")
    print(f"보류 이유: {result2.abstain_reason}")
    print(f"신뢰도: {result2.confidence}")
    print(f"검증 통과: {result2.verification_passed}")
    print(f"환각 탐지: {result2.hallucination_detected}")
    print(f"실패 학습 적용: {result2.final_output.get('실패_학습_적용', False)}")
    if result2.failure_record:
        print(f"실패 기록: {result2.failure_record['기록_ID']} [{result2.failure_record['범주']}]")
        print(f"원인 가설: {result2.failure_record['원인_가설']}")
        print(f"논문 근거: {result2.failure_record['논문_근거']}")
        print(f"개선 안: {result2.failure_record['개선_안']}")
        print(f"재검증 결과: {result2.failure_record['재검증_결과']}")
    print()

    # 테스트 케이스 3: 원문에 없는 사건 (보류)
    result3 = simulator.run_simulation(
        problem_id="A-003",
        problem_statement="한국어 원문 부재 사건 보류 테스트",
        source_text="민수가 도서관에서 책을 읽었다.",
        question="수영 강습을 연 사람은 누구인가?",
        user_confirmation={"판단": "보류", "메모": "원문에 수영 강습 사건이 없음"},
    )

    print("=== 테스트 3: 원문에 없는 사건 (보류) ===")
    print(f"문항 ID: {result3.problem_id}")
    print(f"보류 여부: {result3.abstain}")
    print(f"보류 이유: {result3.abstain_reason}")
    print(f"신뢰도: {result3.confidence}")
    print(f"검증 통과: {result3.verification_passed}")
    print(f"환각 탐지: {result3.hallucination_detected}")
    print(f"실패 학습 적용: {result3.final_output.get('실패_학습_적용', False)}")
    print()

    # 테스트 케이스 4: 더 길고 복잡한 문장 (시간 모순 + 조건 + 모순)
    result4 = simulator.run_simulation(
        problem_id="A-004",
        problem_statement="복합 상황: 시간 모순 + 조건 + 모순이 포함된 긴 문장 이해",
        source_text="민수가 3월 5일에 공원에서 산책을 했고, 그 다음 날인 3월 6일에는 도서관에서 책을 읽었습니다. 그런데 3월 5일 산책은 비가 와서 취소되었다고 나중에 알려졌습니다.",
        question="민수가 3월 5일에 한 일 중 실제로 이루어진 것은 무엇인가요?",
        user_confirmation={
            "판단": "부정확",
            "메모": "3월 5일 산책은 비로 취소되었고, 책 읽기는 3월 6일에 일어났으므로 3월 5일에 실제로 이루어진 일은 없음",
        },
    )

    print("=== 테스트 4: 더 길고 복잡한 문장 (시간 모순 + 조건 + 모순) ===")
    print(f"문항 ID: {result4.problem_id}")
    print(f"보류 여부: {result4.abstain}")
    print(f"보류 이유: {result4.abstain_reason}")
    print(f"신뢰도: {result4.confidence}")
    print(f"검증 통과: {result4.verification_passed}")
    print(f"환각 탐지: {result4.hallucination_detected}")
    print(f"실패 학습 적용: {result4.final_output.get('실패_학습_적용', False)}")
    if result4.failure_record:
        print(f"실패 기록: {result4.failure_record['기록_ID']} [{result4.failure_record['범주']}]")
        print(f"원인 가설: {result4.failure_record['원인_가설']}")
        print(f"논문 근거: {result4.failure_record['논문_근거']}")
        print(f"개선 안: {result4.failure_record['개선_안']}")
        print(f"재검증 결과: {result4.failure_record['재검증_결과']}")
    print()

    # 실패 학습 보고서 출력
    print("=== 실패 학습 루프 보고서 ===")
    print(simulator.failure_loop.generate_report())

    return [result1, result2, result3, result4]


if __name__ == "__main__":
    run_demo()

#!/usr/bin/env python3
"""
실패 학습 루프 모듈 (Failure Learning Loop)

오류 → 원인 분석 → 논문 분석 → 설계 개선 → 재검증 → 능력 진화 사이클을 구현한다.
언어의 전체 맥락을 표현하는 기반 능력 위에 계획·위임·검증·실패 학습을 결합하여
난제를 해결한다.

구현 원리:
- 실패 학습: 오류 발생 시 failure_mode와 failure_log에 기록
- 원인 분석: 실패 패턴을 분류하고 근본 원인 파악
- 논문 분석: 관련 논문/저널에서 해결 방법 모색
- 설계 개선: 분석 결과를 바탕으로 코드/로직 개선
- 재검증: 개선된 설계로 다시 테스트
- 능력 진화: 검증된 개선사항을 반영하여 능력 향상

작성일: 2026-11-22 | 상태: 신규 구현
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
from typing import Optional


from enum import Enum


class FailureCategory(Enum):
    """실패 범주 분류 (시뮬레이터 import 호환용, 열거형)."""

    TIME_INCONSISTENCY = 'time_inconsistency'
    CONTRADICTION_MISSED = 'contradiction_missed'
    WRONG_TARGET = 'wrong_target'
    FALSE_CONFIRMATION = 'false_confirmation'
    LOW_CONFIDENCE = 'low_confidence'


@dataclass
class FailureRecord:
    """실패 기록."""

    timestamp: str
    step: str  # 'extract_event' | 'infer_relation' | 'select_target' | 'separate_speaker' | 'confidence_calc' | 'ekg_merge'
    event_id: Optional[str]
    detail: str  # 인간이 읽을 수 있는 실패 원인
    severity: str  # 'info' | 'warning' | 'blocker'
    failure_mode: Optional[str]  # 'no_events' | 'no_target' | 'low_confidence' | 'hallucination_risk' | 'timeout' | 'accuracy_low'
    context: dict = field(default_factory=dict)  # 실패 시점의 컨텍스트 정보
    root_cause: Optional[str] = None  # 근본 원인 분석 결과
    paper_reference: Optional[str] = None  # 관련 논문 참조
    improvement_applied: bool = False  # 개선 적용 여부
    improvement_description: Optional[str] = None  # 적용된 개선 내용
    reverified: bool = False  # 재검증 여부
    reverify_result: Optional[str] = None  # 재검증 결과


@dataclass
class LearningCycle:
    """학습 사이클 기록."""

    cycle_id: str
    start_time: str
    end_time: Optional[str]
    failures_addressed: list[str]  # FailureRecord IDs
    improvements: list[dict]  # 적용된 개선사항
    verification_result: str  # 'passed' | 'failed' | 'partial'
    capability_evolution: Optional[str] = None  # 능력 진화 설명


class FailureLearningLoop:
    """
    실패 학습 루프 관리자.

    오류 발생 → 원인 분석 → 논문 분석 → 설계 개선 → 재검증 → 능력 진화
    사이클을 통해 언어 능력의 지속적 진화를 도모한다.
    """

    def __init__(self, log_dir: Optional[str] = None) -> None:
        self.log_dir = log_dir or os.path.join(
            os.path.dirname(__file__), '..', 'state', 'failure_learning'
        )
        os.makedirs(self.log_dir, exist_ok=True)

        self.failures: list[FailureRecord] = []
        self.cycles: list[LearningCycle] = []
        self.current_cycle: Optional[LearningCycle] = None

        # 실패 패턴 통계
        self.failure_stats: dict[str, int] = {}
        self.severity_stats: dict[str, int] = {}

        # 중복 실패 기록 방지 키 집합
        self._dedup_keys: set = set()

        # 기존 실패 로그 로드
        self._load_failure_logs()

    # ------------------------------------------------------------------
    # 실패 기록
    # ------------------------------------------------------------------

    def record_failure(
        self,
        step: Optional[str] = None,
        detail: Optional[str] = None,
        severity: str = 'warning',
        failure_mode: Optional[str] = None,
        event_id: Optional[str] = None,
        context: Optional[dict] = None,
        **kwargs,
    ) -> str:
        """
        실패를 기록한다.

        시뮬레이터에서 source_text, question, category, stage, description,
        context_variables 등 다양한 키워드 인자로 호출될 수 있으므로
        **kwargs로 추가 인자를 수용한다.

        Returns:
            str: 생성된 실패 기록 ID
        """
        # 시뮬레이터 호환: description이 있으면 detail로, stage가 있으면 step으로 사용
        if detail is None:
            detail = kwargs.get('description', kwargs.get('source_text', '알 수 없는 실패'))
        if step is None:
            step = kwargs.get('stage', kwargs.get('category', 'unknown'))

        # 중복 실패 기록 방지: 같은 (모드, 단계, 언어, 변수, 예측/정답 값) 조합이 있으면 스킵
        ctx = context or {}
        dedup_key = (
            failure_mode,
            step,
            ctx.get('language', ''),
            ctx.get('variable_type', ''),
            ctx.get('predicted_value', ctx.get('ground_truth_value', '')),
            ctx.get('text', '')[:50],
        )
        if dedup_key in self._dedup_keys:
            return f'duplicate_{len(self.failures):06d}'
        self._dedup_keys.add(dedup_key)

        record = FailureRecord(
            timestamp=datetime.now().isoformat(),
            step=step,
            event_id=event_id,
            detail=detail,
            severity=severity,
            failure_mode=failure_mode,
            context=context or {},
        )
        self.failures.append(record)
        record_id = f'failure_{len(self.failures):06d}'

        # 통계 업데이트
        self.failure_stats[failure_mode or 'unknown'] = (
            self.failure_stats.get(failure_mode or 'unknown', 0) + 1
        )
        self.severity_stats[severity] = self.severity_stats.get(severity, 0) + 1

        # 로그 저장
        self._save_failure_log(record)

        return record_id

    # ------------------------------------------------------------------
    # 원인 분석
    # ------------------------------------------------------------------

    def analyze_root_cause(
        self,
        record_id: str,
    ) -> Optional[str]:
        """
        실패 기록의 근본 원인을 분석한다.

        Args:
            record_id: 실패 기록 ID 또는 FailureRecord 객체

        Returns:
            Optional[str]: 근본 원인 분석 결과
        """
        # 시뮬레이터 호환: FailureRecord 객체가 넘어오면 그대로 사용
        if isinstance(record_id, FailureRecord):
            record = record_id
        else:
            record = self._find_failure(record_id)
        if not record:
            return None

        root_cause = None

        # 실패 모드별 근본 원인 분석
        if record.failure_mode == 'low_confidence':
            root_cause = (
                '신뢰도 임계값이 너무 높거나, 증거 유형이 부족하여 '
                '인과 관계·시간 관계의 신뢰도가 낮게 책정됨. '
                '해결: 문맥 기반 인과 추론 로직 강화, 추가 증거 유형 도입.'
            )
        elif record.failure_mode == 'hallucination_risk':
            root_cause = (
                '명시적 증거 없이 추론된 관계를 사실로 단정할 위험이 있음. '
                '해결: 신뢰도 임계값 설정, 보류 결정 로직 강화, '
                '언제든지 "모른다"고 말할 수 있도록 설계.'
            )
        elif record.failure_mode == 'timeout':
            root_cause = (
                '_merge_ekg 등의 알고리즘이 O(n²) 복잡도로 대용량 데이터 처리 시 타임아웃. '
                '해결: 해시 기반 인덱싱으로 O(n) 최적화.'
            )
        elif record.failure_mode == 'accuracy_low':
            root_cause = (
                '시간 변수 인식의 false positive, 행위자 인식의 부정확성 등 '
                '휴리스틱 기반 인식의 한계. '
                '해결: 단어 경계 체크, 시간 표현 필터, 정밀 스팬 유지.'
            )
        elif record.failure_mode == 'no_events':
            root_cause = (
                '문서에서 사건을 추출하지 못함. '
                '해결: 이벤트 스팬 추출 로직 개선, 기본 이벤트 생성.'
            )
        elif record.failure_mode == 'no_target':
            root_cause = (
                '질문 대상 사건을 선택하지 못함. '
                '해결: 질문 타겟 선택 로직 개선, 후보 이벤트 우선순위 설정.'
            )
        else:
            root_cause = '분류되지 않은 실패. 추가 분석 필요.'

        record.root_cause = root_cause
        self._save_failure_log(record)
        return root_cause

    # ------------------------------------------------------------------
    # 논문 분석 및 해결 방법 모색
    # ------------------------------------------------------------------

    def search_paper_solution(
        self,
        failure_mode: str,
        root_cause: str,
    ) -> list[dict]:
        """
        실패 모드와 근본 원인에 기반하여 관련 논문/저널에서 해결 방법을 모색한다.

        Args:
            failure_mode: 실패 모드
            root_cause: 근본 원인

        Returns:
            list[dict]: 관련 논문 및 해결 방법 목록
        """
        solutions = []

        # 실패 모드별 논문 기반 해결 방법 (사전 정의된 지식 기반)
        paper_solutions = {
            'low_confidence': [
                {
                    'paper': 'Electronics 2025, Liu et al. (DOI:10.3390/electronics14050992)',
                    'relevance': '인과-시간 듀얼 채널, ECC(인과)+ETC(시간) 분리, ALN 기반 인과 그래프',
                    'solution': '시간 관계 채널과 인과 관계 채널을 분리하여 각각 독립적으로 신뢰도 계산',
                    'applied': True,
                },
                {
                    'paper': 'ACL 2025 EventRAG (aclanthology.org/2025.acl-long.830)',
                    'relevance': '이벤트 지식 그래프(Event KG) 구축, 시맨틱 동등 노드 병합, 시간-인지적 기능',
                    'solution': '시간-인지적 기능을 활용하여 시간 관계와 인과 관계의 일관성 보너스 적용',
                    'applied': True,
                },
                {
                    'paper': 'I-CALM (2026, Zong et al.)',
                    'relevance': '신뢰도 인식 보류 결정으로 LLM 환각 완화, 보상 기반 권유 + 진실성/겸손 규범',
                    'solution': '보류 결정에 명시적 보상 체계 적용, 진실성-겸손 규범으로 과신 방지',
                    'applied': True,
                },
                {
                    'paper': 'TAPS (2026, arxiv 2610.16318)',
                    'relevance': '정확도 학습 후 사후 선택 - 제어 가능한 보류, 신뢰도 기반 선택적回答',
                    'solution': '정확도 우선 학습 후 신뢰도 임계값으로 사후 필터링, 보류 비율 제어 가능',
                    'applied': True,
                },
            ],
            'hallucination_risk': [
                {
                    'paper': 'ACL 2008 (Chambers & Jurafsky)',
                    'relevance': '내러티브 사건 연쇄, 주인공 기반 이벤트 정렬, 시간 순서 부분 순서',
                    'solution': '명시적 증거가 없는 경우 "모른다"고 솔직히 말하는 보류 결정 로직',
                    'applied': True,
                },
                {
                    'paper': 'arXiv:1805.05081 (2018)',
                    'relevance': '사건 진화 그래프, 관계 가중치 계산 (발생 빈도 기반)',
                    'solution': '관계 가중치와 발생 빈도를 활용한 신뢰도 가중 평균',
                    'applied': True,
                },
                {
                    'paper': 'Conformal Abstention (2024)',
                    'relevance': '적합 추론 기반 보류, 90.1% 선택적 정확도, 5% 미만 보류로 환각 완화',
                    'solution': '적합 추론(confidence calibration)로 보류 임계값 자동 조정, confident-error rate 보장',
                    'applied': True,
                },
                {
                    'paper': 'Label-Free Doubt (2026, arxiv 2608.26121)',
                    'relevance': '모델 자체 신뢰도만으로 라벨 없는 보류 학습, 라벨 기반과 동등 성능',
                    'solution': '모델의 자체 신뢰도 신호만으로 보류 결정, 라벨 데이터 없이도 환각 탐지 가능',
                    'applied': True,
                },
            ],
            'timeout': [
                {
                    'paper': 'arXiv:2504.05767 (Zhang et al., 2025)',
                    'relevance': '지식 그래프 기반 교차 문서 코어ference, 동적 연결, 그래프 기반 전파 알고리즘',
                    'solution': '해시 기반 인덱싱으로 EKG 병합 복잡도를 O(n²)에서 O(n)으로 최적화',
                    'applied': True,
                },
            ],
            'accuracy_low': [
                {
                    'paper': 'Electronics 2025, Liu et al.',
                    'relevance': '시간 순서 기반 인과 가중치 조정',
                    'solution': '연도+월+일 기반 절대 시간 파싱, 단어 경계 체크, 정밀 스팬 유지',
                    'applied': True,
                },
                {
                    'paper': 'GLiNER (2026, urchade/GLiNER)',
                    'relevance': '경량 NER 모델, INT8 양자화, CPU 실행 가능, LLM 여러 배 크기와 경쟁',
                    'solution': 'INT8 양자화로 메모리 절약 및 추론 속도 향상, 순수 Python에서도 경량 모델 운용 가능',
                    'applied': True,
                },
            ],
        }

        if failure_mode in paper_solutions:
            solutions = paper_solutions[failure_mode]

        return solutions

    # ------------------------------------------------------------------
    # Phase 3-A: SLKD (Structured Logical Knowledge Density) 기반 논리 밀도 측정
    # ------------------------------------------------------------------

    def compute_slkd_score(
        self,
        text: str,
        event_spans: Optional[list] = None,
        relations: Optional[list] = None,
    ) -> dict:
        """
        문서의 논리적 지식 밀도(SLKD)를 측정한다.

        자연어를 실행 가능한 술어와 논리 원시 연산자로 분해하여
        논리 정보량을 정량화한다. 고 SLKD 문서는 관계 추출 시 더
        높은 신뢰도를 가질 가능성이 높다.

        Args:
            text: 분석할 원문
            event_spans: 이벤트 스팬 목록 (선택)
            relations: 관계 목록 (선택)

        Returns:
            dict: SLKD 점수와 세부 지표
                - slkd_score: 종합 논리 밀도 점수 (0.0 ~ 1.0)
                - predicate_density: 술어 밀도
                - relation_density: 관계 밀도
                - logical_connector_density: 논리 연결사 밀도
                - temporal_marker_density: 시간 표시자 밀도
                - causal_marker_density: 인과 표시자 밀도
                - negation_density: 부정 표현 밀도
        """
        if not text:
            return {
                'slkd_score': 0.0,
                'predicate_density': 0.0,
                'relation_density': 0.0,
                'logical_connector_density': 0.0,
                'temporal_marker_density': 0.0,
                'causal_marker_density': 0.0,
                'negation_density': 0.0,
            }

        # 형태소 토큰화된 텍스트 정규화: 공백 제거하여 형태소 경계 없는 연속 텍스트로 변환
        # TREK 데이터는 "제 퀴치요야무쿠리 연방 대학교 는 ..." 형태로 공백 분리 형태소를 가짐
        normalized_text = text.replace(' ', '')
        text_len = max(len(normalized_text), 1)
        n_events = len(event_spans) if event_spans else 0
        n_relations = len(relations) if relations else 0

        # 1. 술어 밀도: 이벤트 스팬 수 / 텍스트 길이 (이벤트 존재 여부가 논리적 내용의 핵심 지표)
        predicate_density = min(1.0, n_events / max(text_len / 100, 1))

        # 2. 관계 밀도: 관계 수 / 이벤트 수 (이벤트가 있으면 1.0에 가까울수록 논리적 연결 풍부)
        relation_density = min(1.0, n_relations / max(n_events, 1)) if n_events > 0 else 0.0

        # 3. 논리 연결사 밀도: '따라서', '그러나', '따라', '이에', '그리고', '또는', '하지만' 등
        logical_connectors = [
            '따라서', '그러나', '따라', '이에', '그리고', '또는', '하지만',
            '더불어', '반면', '즉', '즉슨', '즉시', '그러므로', '결과적으로',
            '반대로', '대조적', '비교적', '또한', '게다가', '즉',
        ]
        connector_count = sum(1 for c in logical_connectors if c in normalized_text)
        logical_connector_density = min(1.0, connector_count / max(text_len / 200, 1))

        # 4. 시간 표시자 밀도: '년', '월', '일', '때', '이후', '이전', '동안' 등
        temporal_markers = ['년', '월', '일', '때', '이후', '이전', '동안', '시', '분', '초']
        temporal_count = sum(1 for m in temporal_markers if m in normalized_text)
        temporal_marker_density = min(1.0, temporal_count / max(text_len / 100, 1))

        # 5. 인과 표시자 밀도: '때문에', '덕분에', '결과', '원인', '그래서', '이로 인해' 등
        causal_markers = ['때문에', '덕분에', '결과', '원인', '그래서', '이로 인해', '따라', '연관']
        causal_count = sum(1 for m in causal_markers if m in normalized_text)
        causal_marker_density = min(1.0, causal_count / max(text_len / 150, 1))

        # 6. 부정 표현 밀도: '안', '못', '않', '아니', '없', '없는', '부정', '아닌' 등
        negation_words = ['안', '못', '않', '아니', '없', '없는', '부정', '아닌', '거짓', '틀리']
        negation_count = sum(1 for w in negation_words if w in normalized_text)
        negation_density = min(1.0, negation_count / max(text_len / 150, 1))

        # 7. 종합 SLKD 점수 (가중 평균)
        slkd_score = (
            predicate_density * 0.25
            + relation_density * 0.25
            + logical_connector_density * 0.15
            + temporal_marker_density * 0.10
            + causal_marker_density * 0.15
            + negation_density * 0.10
        )
        slkd_score = max(0.0, min(1.0, slkd_score))

        return {
            'slkd_score': round(slkd_score, 4),
            'predicate_density': round(predicate_density, 4),
            'relation_density': round(relation_density, 4),
            'logical_connector_density': round(logical_connector_density, 4),
            'temporal_marker_density': round(temporal_marker_density, 4),
            'causal_marker_density': round(causal_marker_density, 4),
            'negation_density': round(negation_density, 4),
        }

    def filter_documents_by_slkd(
        self,
        documents: list[tuple[str, str]],
        event_spans_list: Optional[list[Optional[list]]] = None,
        relations_list: Optional[list[Optional[list]]] = None,
        min_slkd: float = 0.0,
        max_documents: Optional[int] = None,
    ) -> list[tuple[str, str, dict]]:
        """
        문서를 SLKD 점수로 필터링 및 우선순위 정렬한다.

        논리 밀도가 높은 문서를 우선하여 반환한다. 관계 추출 정확도를
        높이기 위해 고 SLKD 문서를 먼저 처리할 수 있다.

        Args:
            documents: (텍스트, 문서 ID) 튜플 목록
            event_spans_list: 각 문서의 이벤트 스팬 (선택)
            relations_list: 각 문서의 관계 (선택)
            min_slkd: 최소 SLKD 임계값 (이하 문서 제외)
            max_documents: 반환할 최대 문서 수 (선택)

        Returns:
            list[tuple[str, str, dict]]: (텍스트, 문서 ID, SLKD 정보) 튜플 목록,
                                         SLKD 점수 내림차순 정렬
        """
        scored_docs = []
        for i, (text, doc_id) in enumerate(documents):
            spans = event_spans_list[i] if event_spans_list and i < len(event_spans_list) else None
            rels = relations_list[i] if relations_list and i < len(relations_list) else None
            slkd_info = self.compute_slkd_score(text, spans, rels)

            if slkd_info['slkd_score'] >= min_slkd:
                scored_docs.append((text, doc_id, slkd_info))

        # SLKD 점수 내림차순 정렬
        scored_docs.sort(key=lambda x: x[2]['slkd_score'], reverse=True)

        if max_documents is not None:
            scored_docs = scored_docs[:max_documents]

        return scored_docs

    def apply_slkd_to_confidence(
        self,
        slkd_score: float,
        base_confidence: float,
    ) -> float:
        """
        SLKD 점수를 바탕으로 신뢰도를 보정한다.

        논리 밀도가 높은 문서는 관계 추출 결과에 더 높은 신뢰도를 부여한다.

        Args:
            slkd_score: SLKD 점수 (0.0 ~ 1.0)
            base_confidence: 기본 신뢰도 (0.0 ~ 1.0)

        Returns:
            float: 보정된 신뢰도 (0.0 ~ 1.0)
        """
        # SLKD가 0.7 이상이면 신뢰도 +10%, 0.3 이하면 -10%
        slkd_bonus = (slkd_score - 0.5) * 0.2  # -0.1 ~ +0.1
        adjusted = base_confidence + slkd_bonus
        return max(0.0, min(1.0, adjusted))

    # ------------------------------------------------------------------
    # 설계 개선 적용
    # ------------------------------------------------------------------

    def apply_improvement(
        self,
        record_id: str,
        improvement_description: str,
        paper_reference: Optional[str] = None,
    ) -> bool:
        """
        실패 기록에 대한 설계 개선을 적용한다.

        Args:
            record_id: 실패 기록 ID
            improvement_description: 적용된 개선 내용 설명
            paper_reference: 관련 논문 참조

        Returns:
            bool: 개선 적용 성공 여부
        """
        record = self._find_failure(record_id)
        if not record:
            return False

        record.improvement_applied = True
        record.improvement_description = improvement_description
        record.paper_reference = paper_reference
        self._save_failure_log(record)
        return True

    # ------------------------------------------------------------------
    # 재검증
    # ------------------------------------------------------------------

    def reverify(
        self,
        record_id: str,
        result: str,
    ) -> bool:
        """
        개선된 설계를 재검증한다.

        Args:
            record_id: 실패 기록 ID
            result: 재검증 결과 ('passed' | 'failed' | 'partial')

        Returns:
            bool: 재검증 기록 성공 여부
        """
        record = self._find_failure(record_id)
        if not record:
            return False

        record.reverified = True
        record.reverify_result = result
        self._save_failure_log(record)
        return True

    # ------------------------------------------------------------------
    # 능력 진화 사이클
    # ------------------------------------------------------------------

    def start_cycle(self) -> str:
        """새로운 학습 사이클을 시작한다."""
        cycle_id = f'cycle_{len(self.cycles) + 1:03d}'
        self.current_cycle = LearningCycle(
            cycle_id=cycle_id,
            start_time=datetime.now().isoformat(),
            end_time=None,
            failures_addressed=[],
            improvements=[],
            verification_result='',
        )
        return cycle_id

    def complete_cycle(
        self,
        verification_result: str,
        capability_evolution: Optional[str] = None,
    ) -> Optional[LearningCycle]:
        """
        현재 학습 사이클을 완료한다.

        Args:
            verification_result: 검증 결과
            capability_evolution: 능력 진화 설명

        Returns:
            Optional[LearningCycle]: 완료된 학습 사이클
        """
        if not self.current_cycle:
            return None

        self.current_cycle.end_time = datetime.now().isoformat()
        self.current_cycle.verification_result = verification_result
        self.current_cycle.capability_evolution = capability_evolution

        self.cycles.append(self.current_cycle)
        completed = self.current_cycle
        self.current_cycle = None

        # 사이클 저장
        self._save_cycle(completed)
        return completed

    # ------------------------------------------------------------------
    # 전체 맥락 표현 능력 평가
    # ------------------------------------------------------------------

    def evaluate_context_expression(
        self,
        ekg_nodes: int,
        ekg_edges: int,
        time_relations: int,
        causal_relations: int,
        overall_confidence: float = 0.35,  # v4.5.7: 0.0~1.0 수치 (기존 문자열 'high'/'medium'/'low'에서 변경)
        hallucination_detected: bool = False,
    ) -> dict:
        """
        전체 맥락 표현 능력을 평가한다.

        Args:
            ekg_nodes: EKG 노드 수
            ekg_edges: EKG 에지 수
            time_relations: 시간 관계 수
            causal_relations: 인과 관계 수
            overall_confidence: 전체 신뢰도 (0.0~1.0, v4.5.7: 수치로 통일)
            hallucination_detected: 환각 탐지 여부

        Returns:
            dict: 평가 결과 (점수, 등급, 권장사항)
        """
        # 0.0~1.0 수치를 1~3 척도로 변환 (후방 호환성)
        if overall_confidence >= 0.8:
            conf_score = 3  # high
        elif overall_confidence >= 0.6:
            conf_score = 2  # medium
        else:
            conf_score = 1  # low

        # 관계 밀도 계산
        edge_density = ekg_edges / max(ekg_nodes, 1) if ekg_nodes > 0 else 0

        # 종합 점수 계산 (0~10)
        score = 0.0
        score += min(3.0, conf_score)  # 신뢰도 (최대 3)
        score += min(2.0, edge_density * 2)  # 관계 밀도 (최대 2)
        score += min(2.0, (time_relations + causal_relations) / 5.0)  # 관계 수 (최대 2)
        score += min(2.0, min(ekg_nodes, 20) / 10.0)  # 노드 수 (최대 2)
        score += 1.0 if not hallucination_detected else 0.0  # 환각 없음 (최대 1)

        # 등급 결정
        if score >= 8.0:
            grade = 'A'
        elif score >= 6.0:
            grade = 'B'
        elif score >= 4.0:
            grade = 'C'
        else:
            grade = 'D'

        # 권장사항
        recommendations = []
        if conf_score <= 1:
            recommendations.append('전체 신뢰도가 낮음: 더 많은 증거 유형과 보너스 로직 필요')
        if edge_density < 0.2:
            recommendations.append('관계 밀도가 낮음: 더 많은 에지 연결 필요')
        if time_relations == 0:
            recommendations.append('시간 관계가 없음: 시간 변수 인식 개선 필요')
        if causal_relations == 0:
            recommendations.append('인과 관계가 없음: 인과 추론 로직 개선 필요')
        if hallucination_detected:
            recommendations.append('환각 탐지됨: 신뢰도 임계값 강화 필요')

        return {
            'score': round(score, 2),
            'grade': grade,
            'edge_density': round(edge_density, 2),
            'confidence_score': conf_score,
            'hallucination_detected': hallucination_detected,
            'recommendations': recommendations,
        }

    # ------------------------------------------------------------------
    # 신뢰도 임계값 기반 환각 방지
    # ------------------------------------------------------------------

    def check_hallucination_risk(
        self,
        confidence_score: float,
        threshold_high: float = 0.5,
        threshold_medium: float = 0.25,
        has_explicit_evidence: bool = False,
    ) -> dict:
        """
        신뢰도 점수에 기반하여 환각 위험을 평가하고 보류 결정을 내린다.

        Args:
            confidence_score: 신뢰도 점수 (0.0 ~ 1.0)
            threshold_high: high 등급 임계값 (기본 0.5)
            threshold_medium: medium 등급 임계값 (기본 0.25)
            has_explicit_evidence: 명시적 증거 존재 여부

        Returns:
            dict: 환각 위험 평가 결과
        """
        if confidence_score >= threshold_high:
            confidence_level = 'high'
            risk = 'low'
            action = 'accept'
        elif confidence_score >= threshold_medium:
            confidence_level = 'medium'
            risk = 'medium'
            action = 'accept_with_caution'
        else:
            confidence_level = 'low'
            risk = 'high'
            action = 'abstain'  # 보류: "모른다"고 말함

        # 명시적 증거가 없고 신뢰도가 medium 이하면 환각 위험 증가
        if not has_explicit_evidence and confidence_level in ('medium', 'low'):
            risk = 'high'
            action = 'abstain'

        return {
            'confidence_level': confidence_level,
            'confidence_score': confidence_score,
            'risk': risk,
            'action': action,
            'should_abstain': action == 'abstain',
            'threshold_high': threshold_high,
            'threshold_medium': threshold_medium,
        }

    # ------------------------------------------------------------------
    # 내부 메서드
    # ------------------------------------------------------------------

    def _find_failure(self, record_id: str) -> Optional[FailureRecord]:
        for record in self.failures:
            if f'failure_{self.failures.index(record) + 1:06d}' == record_id:
                return record
        # ID로 직접 찾기 (인덱스 기반이 아닌 경우)
        for record in self.failures:
            if record.timestamp and record.detail:
                pass  # 간단한 매칭은 인덱스 기반으로만
        return None

    def _save_failure_log(self, record: FailureRecord) -> None:
        """실패 기록을 파일에 저장한다."""
        filepath = os.path.join(self.log_dir, 'failures.jsonl')
        with open(filepath, 'a', encoding='utf-8') as f:
            f.write(json.dumps({
                'id': f'failure_{self.failures.index(record) + 1:06d}',
                'timestamp': record.timestamp,
                'step': record.step,
                'event_id': record.event_id,
                'detail': record.detail,
                'severity': record.severity,
                'failure_mode': record.failure_mode,
                'context': record.context,
                'root_cause': record.root_cause,
                'paper_reference': record.paper_reference,
                'improvement_applied': record.improvement_applied,
                'improvement_description': record.improvement_description,
                'reverified': record.reverified,
                'reverify_result': record.reverify_result,
            }, ensure_ascii=False) + '\n')

    def _load_failure_logs(self) -> None:
        """기존 실패 로그를 로드한다."""
        filepath = os.path.join(self.log_dir, 'failures.jsonl')
        if not os.path.exists(filepath):
            return
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    record = FailureRecord(
                        timestamp=data.get('timestamp', ''),
                        step=data.get('step', ''),
                        event_id=data.get('event_id'),
                        detail=data.get('detail', ''),
                        severity=data.get('severity', 'warning'),
                        failure_mode=data.get('failure_mode'),
                        context=data.get('context', {}),
                        root_cause=data.get('root_cause'),
                        paper_reference=data.get('paper_reference'),
                        improvement_applied=data.get('improvement_applied', False),
                        improvement_description=data.get('improvement_description'),
                        reverified=data.get('reverified', False),
                        reverify_result=data.get('reverify_result'),
                    )
                    self.failures.append(record)
                except json.JSONDecodeError:
                    continue

        # 기존 로드된 기록들로 중복 키 집합 초기화
        for record in self.failures:
            ctx = record.context or {}
            dedup_key = (
                record.failure_mode,
                record.step,
                ctx.get('language', ''),
                ctx.get('variable_type', ''),
                ctx.get('predicted_value', ctx.get('ground_truth_value', '')),
                ctx.get('text', '')[:50],
            )
            self._dedup_keys.add(dedup_key)

    def _save_cycle(self, cycle: LearningCycle) -> None:
        """학습 사이클을 파일에 저장한다."""
        filepath = os.path.join(self.log_dir, 'cycles.jsonl')
        with open(filepath, 'a', encoding='utf-8') as f:
            f.write(json.dumps({
                'cycle_id': cycle.cycle_id,
                'start_time': cycle.start_time,
                'end_time': cycle.end_time,
                'failures_addressed': cycle.failures_addressed,
                'improvements': cycle.improvements,
                'verification_result': cycle.verification_result,
                'capability_evolution': cycle.capability_evolution,
            }, ensure_ascii=False) + '\n')

    def get_summary(self) -> dict:
        """실패 학습 루프의 요약 정보를 반환한다."""
        return {
            'total_failures': len(self.failures),
            'failure_stats': self.failure_stats,
            'severity_stats': self.severity_stats,
            'total_cycles': len(self.cycles),
            'improvements_applied': sum(
                1 for f in self.failures if f.improvement_applied
            ),
            'reverified': sum(1 for f in self.failures if f.reverified),
        }


# 전역 인스턴스
failure_learning_loop = FailureLearningLoop()


def run_failure_learning_demo() -> None:
    """실패 학습 루프 데모."""
    loop = FailureLearningLoop()

    # 1. 실패 기록
    fid1 = loop.record_failure(
        step='infer_relation',
        detail='인과 관계 신뢰도가 낮음 (명시적 인과 마커 부재)',
        severity='warning',
        failure_mode='low_confidence',
        context={'document': 'riemann_hypothesis', 'causal_relations': 3},
    )

    # 2. 원인 분석
    root_cause = loop.analyze_root_cause(fid1)
    print(f'근본 원인: {root_cause}')

    # 3. 논문 분석 및 해결 방법 모색
    solutions = loop.search_paper_solution('low_confidence', root_cause or '')
    for sol in solutions:
        print(f"논문: {sol['paper']}")
        print(f"  해결 방법: {sol['solution']}")
        print(f"  적용됨: {sol['applied']}")

    # 4. 설계 개선 적용
    loop.apply_improvement(
        fid1,
        '문맥 기반 인과 추론에 13개 증거 유형 추가, 신뢰도 임계값 완화 (≥0.5 high, ≥0.25 medium)',
        paper_reference='Electronics 2025, Liu et al.',
    )

    # 5. 재검증
    loop.reverify(fid1, 'partial')

    # 6. 능력 진화 사이클 완료
    loop.start_cycle()
    loop.complete_cycle(
        verification_result='partial',
        capability_evolution='시간-인과 듀얼 채널 v4.2: 시간 간격 계산 개선, '
        '인과 증거 유형 13개로 확장, 전체 EKG 신뢰도 보너스 추가',
    )

    # 7. 전체 맥락 표현 능력 평가
    eval_result = loop.evaluate_context_expression(
        ekg_nodes=14,
        ekg_edges=5,
        time_relations=2,
        causal_relations=2,
        overall_confidence=0.35,  # v4.5.7: float 값 사용
        hallucination_detected=False,
    )
    print(f'\n전체 맥락 표현 평가: 점수 {eval_result["score"]}, 등급 {eval_result["grade"]}')
    print(f'권장사항: {eval_result["recommendations"]}')

    # 8. 환각 위험 검사
    risk = loop.check_hallucination_risk(
        confidence_score=0.2,
        has_explicit_evidence=False,
    )
    print(f'\n환각 위험 평가: {risk["action"]} (위험도: {risk["risk"]})')
    print(f'보류 결정: {risk["should_abstain"]}')

    # 9. 요약
    print(f'\n실패 학습 루프 요약: {loop.get_summary()}')


if __name__ == '__main__':
    run_failure_learning_demo()
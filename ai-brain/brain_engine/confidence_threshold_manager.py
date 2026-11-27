#!/usr/bin/env python3
"""
신뢰도 임계값 설정 모듈 (연구용, 외부 라이브러리 미사용)

오류와 환각 증상을 제거하기 위해 신뢰도 임계값을 관리한다.
임계값 이하의 출력은 "보류" 또는 "불확실"로 처리하여 환각을 방지한다.

변수 인식 신뢰도, 사건 추출 신뢰도, 관계 추출 신뢰도, 검증 신뢰도 등에
각각 다른 임계값을 적용한다.

작성일: 2026-11-21 | 상태: 신규 구현
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ConfidenceThreshold:
    """단일 신뢰도 임계값 설정."""
    name: str                    # 임계값 이름 (예: '사건_추출', '관계_추출')
    threshold: float             # 0.0 ~ 1.0
    action_below: str           # 'abstain' | 'low_confidence' | 'reject'
    description: str            # 임계값 설명


@dataclass
class ConfidenceAssessment:
    """신뢰도 평가 결과."""
    score: float                # 0.0 ~ 1.0
    threshold: float            # 적용된 임계값
    passed: bool                # 임계값 통과 여부
    action: str                 # 'accept' | 'abstain' | 'low_confidence' | 'reject'
    confidence_level: str       # 'high' | 'medium' | 'low'
    notes: str                  # 평가 메모


class ConfidenceThresholdManager:
    """
    신뢰도 임계값 관리자.

    각 모듈의 출력에 대해 신뢰도를 평가하고, 임계값 이하의 출력은
    보류 또는 거부하여 환각 증상을 방지한다.
    """

    # 기본 임계값 설정 (연구용, 조정 가능)
    DEFAULT_THRESHOLDS = {
        '형태소_분석': ConfidenceThreshold(
            name='형태소_분석',
            threshold=0.6,
            action_below='abstain',
            description='형태소 분석 결과 신뢰도 임계값',
        ),
        '사건_추출': ConfidenceThreshold(
            name='사건_추출',
            threshold=0.7,
            action_below='abstain',
            description='사건 추출 결과 신뢰도 임계값',
        ),
        '관계_추출': ConfidenceThreshold(
            name='관계_추출',
            threshold=0.75,
            action_below='low_confidence',
            description='관계 추출 결과 신뢰도 임계값 (모순 탐지 포함)',
        ),
        '보류_결정': ConfidenceThreshold(
            name='보류_결정',
            threshold=0.65,
            action_below='abstain',
            description='보류 결정 신뢰도 임계값',
        ),
        '검증_결과': ConfidenceThreshold(
            name='검증_결과',
            threshold=0.8,
            action_below='reject',
            description='사용자-AI 직접 확인 검증 결과 임계값',
        ),
        '전체_맥락': ConfidenceThreshold(
            name='전체_맥락',
            threshold=0.55,
            action_below='low_confidence',
            description='전체 맥락 완성도 임계값 (0.55로 조정 - 과도한 거부 방지)',
        ),
    }

    def __init__(self, custom_thresholds: Optional[dict] = None) -> None:
        """
        Args:
            custom_thresholds: 사용자 정의 임계값 (기본값 덮어쓰기)
        """
        self.thresholds: dict[str, ConfidenceThreshold] = dict(self.DEFAULT_THRESHOLDS)
        if custom_thresholds:
            for name, threshold in custom_thresholds.items():
                if name in self.thresholds:
                    self.thresholds[name] = threshold
                else:
                    self.thresholds[name] = threshold
        self.assessment_log: list[dict] = []

    def get_threshold(self, name: str) -> Optional[ConfidenceThreshold]:
        """이름으로 임계값 조회."""
        return self.thresholds.get(name)

    def set_threshold(
        self,
        name: str,
        threshold: float,
        action_below: str = 'abstain',
        description: str = '',
    ) -> None:
        """임계값 설정 또는 변경."""
        self.thresholds[name] = ConfidenceThreshold(
            name=name,
            threshold=threshold,
            action_below=action_below,
            description=description or f'{name} 신뢰도 임계값',
        )

    def assess(
        self,
        module_name: str,
        score: float,
        notes: str = '',
    ) -> ConfidenceAssessment:
        """
        모듈별 신뢰도 평가.

        Args:
            module_name: 모듈 이름 (thresholds 키와 일치해야 함)
            score: 신뢰도 점수 (0.0 ~ 1.0)
            notes: 평가 메모

        Returns:
            ConfidenceAssessment: 평가 결과
        """
        threshold = self.get_threshold(module_name)
        if threshold is None:
            # 임계값이 정의되지 않은 모듈은 기본값 사용
            threshold = ConfidenceThreshold(
                name=module_name,
                threshold=0.6,
                action_below='abstain',
                description=f'{module_name} 기본 임계값',
            )

        passed = score >= threshold.threshold

        # 액션 결정
        if passed:
            action = 'accept'
        else:
            if threshold.action_below == 'abstain':
                action = 'abstain'
            elif threshold.action_below == 'low_confidence':
                action = 'low_confidence'
            elif threshold.action_below == 'reject':
                action = 'reject'
            else:
                action = 'abstain'

        # 신뢰도 등급
        if score >= 0.8:
            confidence_level = 'high'
        elif score >= 0.6:
            confidence_level = 'medium'
        else:
            confidence_level = 'low'

        result = ConfidenceAssessment(
            score=round(score, 3),
            threshold=threshold.threshold,
            passed=passed,
            action=action,
            confidence_level=confidence_level,
            notes=notes,
        )

        # 로그 기록
        self.assessment_log.append({
            'module_name': module_name,
            'score': result.score,
            'threshold': result.threshold,
            'passed': result.passed,
            'action': result.action,
            'confidence_level': result.confidence_level,
            'notes': result.notes,
        })

        return result

    def assess_variable_recognition(
        self,
        variable_count: int,
        total_variables: int,
        notes: str = '',
    ) -> ConfidenceAssessment:
        """
        상황·변수 인식 결과 평가.

        인식된 변수 비율을 기반으로 신뢰도를 계산한다.
        """
        if total_variables == 0:
            score = 0.0
        else:
            score = variable_count / total_variables

        return self.assess('전체_맥락', score, notes)

    def assess_event_extraction(
        self,
        event_count: int,
        expected_min: int = 1,
        notes: str = '',
    ) -> ConfidenceAssessment:
        """
        사건 추출 결과 평가.

        추출된 사건 수와 기대 최소 개수를 비교한다.
        """
        if expected_min == 0:
            score = 1.0 if event_count >= 0 else 0.0
        else:
            score = min(1.0, event_count / expected_min)

        return self.assess('사건_추출', score, notes)

    def assess_relation_extraction(
        self,
        relation_count: int,
        has_contradiction: bool = False,
        notes: str = '',
        time_var_count: int = 0,
        actor_predicate_count: int = 0,
        has_explicit_marker: bool = False,
        # v4.5.7: 추가 파라미터 - 전체 맥락 표현 기반 임계값 조정
        context_completeness: float = 0.0,  # 0.0 ~ 1.0, 전체 맥락 완전도
        variable_diversity: int = 0,  # 인식된 변수 유형 수 (0~7)
        abstain_on_low_confidence: bool = True,  # 저신뢰 시 보류 여부
        # v4.5.7 Phase 3-A: SLKD 기반 논리 밀도 보정
        slkd_score: float = 0.0,  # 0.0 ~ 1.0, 논리적 지식 밀도 (FailureLearningLoop.compute_slkd_score)
        # v4.5.7 Phase 3-C: EKG 추론 경로 기반 신뢰도 보정
        path_confidence: float = 0.0,  # 0.0 ~ 1.0, EKG 추론 경로 신뢰도 (find_best_reasoning_path 반환값)
    ) -> ConfidenceAssessment:
        """
        관계 추출 결과 평가 (v4.5.7: 전체 맥락 표현 기반 동적 임계값).

        문서의 특성(시간 변수, 행위자/술어, 명시적 마커, 맥락 완전도, 논리 밀도, EKG 추론 경로)에 따라
        관계 추출 임계값을 동적으로 조정한다. 환각 방지를 위해 저신뢰 시
        보류(abstain) 결정을 강화한다.

        Args:
            relation_count: 추출된 관계 수
            has_contradiction: 모순 감지 여부
            notes: 평가 메모
            time_var_count: 시간 변수 수 (증거 풍부도 지표)
            actor_predicate_count: 행위자+술어 변수 수 (맥락 풍부도 지표)
            has_explicit_marker: 명시적 인과/모순 마커 존재 여부
            context_completeness: 전체 맥락 완전도 (0.0 ~ 1.0)
            variable_diversity: 인식된 변수 유형 수 (0~7)
            abstain_on_low_confidence: 저신뢰 시 보류 여부
            slkd_score: 논리적 지식 밀도 점수 (0.0 ~ 1.0, 높을수록 논리 구조 풍부)
            path_confidence: EKG 추론 경로 신뢰도 (0.0 ~ 1.0, 높을수록 경로가 확실함)

        Returns:
            ConfidenceAssessment: 평가 결과
        """
        # v4.5.4/4.5.7: 동적 임계값 계산
        # 기본 임계값 0.75에서 시작
        base_threshold = 0.75

        # 시간 변수가 많으면 증거가 풍부하므로 임계값 하향
        if time_var_count >= 5:
            base_threshold -= 0.10
        elif time_var_count >= 2:
            base_threshold -= 0.05

        # 행위자+술어가 많으면 맥락이 풍부하므로 임계값 하향
        if actor_predicate_count >= 5:
            base_threshold -= 0.10
        elif actor_predicate_count >= 2:
            base_threshold -= 0.05

        # 명시적 인과/모순 마커가 있으면 임계값 하향
        if has_explicit_marker:
            base_threshold -= 0.10

        # 모순이 있으면 신뢰도를 하향 조정 (보수적)
        if has_contradiction:
            base_threshold += 0.05

        # v4.5.7: 전체 맥락 완전도가 높으면 임계값 하향 (맥락이 풍부하면 더 신뢰할 수 있음)
        if context_completeness >= 0.8:
            base_threshold -= 0.10
        elif context_completeness >= 0.5:
            base_threshold -= 0.05
        elif context_completeness < 0.3:
            base_threshold += 0.10  # 맥락이 부족하면 보수적

        # v4.5.7: 변수 유형이 다양하면 맥락 표현 능력이 높으므로 임계값 하향
        if variable_diversity >= 5:
            base_threshold -= 0.05
        elif variable_diversity <= 2:
            base_threshold += 0.05  # 변수가 적으면 보수적

        # v4.5.7 Phase 3-A: SLKD 논리 밀도가 높으면 임계값 하향 (논리 구조가 풍부한 문서는 더 신뢰할 수 있음)
        if slkd_score >= 0.3:
            base_threshold -= 0.10
        elif slkd_score >= 0.15:
            base_threshold -= 0.05
        elif slkd_score < 0.05:
            base_threshold += 0.05  # 논리 구조가 빈약하면 보수적

        # v4.5.7 Phase 3-C: EKG 추론 경로 신뢰도가 높으면 임계값 하향 (경로가 확실하면 더 신뢰할 수 있음)
        if path_confidence >= 0.8:
            base_threshold -= 0.10
        elif path_confidence >= 0.5:
            base_threshold -= 0.05
        elif path_confidence < 0.3 and path_confidence > 0:
            base_threshold += 0.05  # 경로 신뢰도가 낮으면 보수적

        # 임계값 범위 제한 (0.40 ~ 0.90, v4.5.7: 더 넓은 범위 허용)
        dynamic_threshold = max(0.40, min(0.90, base_threshold))

        base_score = min(1.0, relation_count / 2.0)  # 관계 2개 이상이면 만점
        if has_contradiction:
            base_score = base_score * 0.8  # 모순 있으면 20% 할증

        # v4.5.7: 맥락 완전도 기반 점수 보정
        base_score = base_score * (0.7 + 0.3 * context_completeness)

        # v4.5.7 Phase 3-A: SLKD 논리 밀도 기반 점수 보정 (논리 구조가 풍부하면 점수 상향)
        base_score = base_score * (0.9 + 0.2 * slkd_score)

        # v4.5.7 Phase 3-C: EKG 추론 경로 신뢰도 기반 점수 보정 (경로가 확실하면 점수 상향)
        if path_confidence > 0:
            base_score = base_score * (0.85 + 0.3 * path_confidence)

        # 동적 임계값으로 임시 thresholds 수정 후 평가
        original_threshold = self.get_threshold('관계_추출')
        self.set_threshold(
            '관계_추출',
            dynamic_threshold,
            action_below='abstain' if abstain_on_low_confidence else 'low_confidence',
            description=f'관계 추출 동적 임계값 (시간변수={time_var_count}, 행위자/술어={actor_predicate_count}, 명시적마커={has_explicit_marker}, 맥락완전도={context_completeness:.2f}, 변수다양성={variable_diversity}, SLKD={slkd_score:.2f}, 경로신뢰도={path_confidence:.2f})',
        )

        result = self.assess('관계_추출', base_score, notes)

        # 원래 임계값 복원
        if original_threshold:
            self.set_threshold(
                '관계_추출',
                original_threshold.threshold,
                action_below=original_threshold.action_below,
                description=original_threshold.description,
            )

        return result

    # v4.5.7 Phase 3-A: SLKD 기반 신뢰도 보정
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

    def assess_verification(
        self,
        user_confirmed: bool,
        hallucination_detected: bool,
        notes: str = '',
    ) -> ConfidenceAssessment:
        """
        4단계 검증 결과 평가.

        사용자 확인 결과와 환각 탐지 결과를 종합한다.
        """
        if hallucination_detected:
            score = 0.0
        elif user_confirmed:
            score = 1.0
        else:
            score = 0.5  # 미확인

        return self.assess('검증_결과', score, notes)

    # v4.5.7: 진실성 평가 (환각 방지 핵심)
    def assess_truthfulness(
        self,
        confidence_score: float,
        evidence_count: int,
        has_explicit_evidence: bool,
        contradiction_detected: bool,
        abstain_decision: bool,
        notes: str = '',
    ) -> ConfidenceAssessment:
        """
        진실성 평가 - 출력이 환각이 아닌지 평가한다.

        환각 방지를 위해 다음 기준을 적용한다:
        1. 명시적 증거가 없으면 보류 (abstain)
        2. 모순이 탐지되면 보류
        3. 신뢰도가 낮고 증거도 적으면 보류
        4. 보류 결정이 내려진 경우 진실성 점수 상향 (거짓 확답 방지)

        Args:
            confidence_score: 신뢰도 점수 (0.0 ~ 1.0)
            evidence_count: 증거 개수
            has_explicit_evidence: 명시적 증거 존재 여부
            contradiction_detected: 모순 탐지 여부
            abstain_decision: 보류 결정 여부
            notes: 평가 메모

        Returns:
            ConfidenceAssessment: 진실성 평가 결과
        """
        # 기본 점수: 신뢰도 기반
        base_score = confidence_score

        # 명시적 증거가 없으면 대폭 감점 (환각 위험)
        if not has_explicit_evidence:
            base_score *= 0.5

        # 모순이 탐지되면 대폭 감점
        if contradiction_detected:
            base_score *= 0.6

        # 증거가 적으면 감점
        if evidence_count == 0:
            base_score *= 0.4
        elif evidence_count == 1:
            base_score *= 0.7

        # 보류 결정이 내려지면 진실성 점수 상향 (거짓 확답 방지)
        if abstain_decision:
            base_score = max(base_score, 0.8)  # 보류는 진실한 의사표시

        # 점수 범위 제한
        base_score = max(0.0, min(1.0, base_score))

        # 동적 임계값: 진실성 평가는 더 엄격하게 (기본 0.70)
        dynamic_threshold = 0.70
        if abstain_decision:
            dynamic_threshold = 0.50  # 보류 결정은 더 낮은 임계값 허용

        original_threshold = self.get_threshold('진실성_평가')
        self.set_threshold(
            '진실성_평가',
            dynamic_threshold,
            action_below='abstain',
            description=f'진실성 평가 동적 임계값 (증거={evidence_count}, 명시적증거={has_explicit_evidence}, 모순={contradiction_detected}, 보류={abstain_decision})',
        )

        result = self.assess('진실성_평가', base_score, notes)

        # 원래 임계값 복원
        if original_threshold:
            self.set_threshold(
                '진실성_평가',
                original_threshold.threshold,
                action_below=original_threshold.action_below,
                description=original_threshold.description,
            )

        return result

    # ------------------------------------------------------------------
    # Phase 3-B: SCR (Generate-Verify-Revise) 관계 추출 검증 루프
    # ------------------------------------------------------------------

    def scr_verify_relation(
        self,
        relation: dict,
        evidence_text: str,
        ekg_consistency: bool = True,
        slkd_score: float = 0.0,
        raw_confidence: float = 0.0,
    ) -> dict:
        """
        SCR (Generate-Verify-Revise) 패턴으로 관계 추출 결과를 검증한다.

        1단계 Generate: 추출된 관계 후보
        2단계 Verify: EKG 일관성, 진실성 평가, 동적 임계값 검증
        3단계 Revise: 저신뢰 관계 수정 또는 보류

        Args:
            relation: 추출된 관계 딕셔너리 (head, tail, relation_type 등)
            evidence_text: 관계에 대한 증거 텍스트
            ekg_consistency: EKG와의 논리적 일관성 여부
            slkd_score: 문서의 SLKD 논리 밀도 점수
            raw_confidence: 원시 신뢰도 점수 (0.0 ~ 1.0)

        Returns:
            dict: 검증 결과
                - relation: 원본 관계
                - verified: 검증 통과 여부
                - action: 'accept' | 'abstain' | 'revise' | 'reject'
                - confidence: 보정된 신뢰도
                - slkd_adjusted: SLKD 반영 여부
                - revision_notes: 수정 사유
        """
        revision_notes = []
        action = 'accept'
        confidence = raw_confidence

        # ============================================================
        # 1단계 Generate: 관계 후보 이미 입력으로 제공됨
        # ============================================================

        # ============================================================
        # 2단계 Verify: 다중 검증
        # ============================================================

        # 2-1: EKG 일관성 검증
        if not ekg_consistency:
            confidence *= 0.5  # EKG 불일치 시 50% 감점
            revision_notes.append('EKG 일관성 부족')
            action = 'revise'

        # 2-2: 진실성 평가 (assess_truthfulness 재활용)
        has_explicit_evidence = len(evidence_text.strip()) > 0
        evidence_count = 1 if has_explicit_evidence else 0
        contradiction_detected = False  # 외부에서 주입 가능

        rel_type = relation.get('relation_type', 'unknown')
        truth_result = self.assess_truthfulness(
            confidence_score=confidence,
            evidence_count=evidence_count,
            has_explicit_evidence=has_explicit_evidence,
            contradiction_detected=contradiction_detected,
            abstain_decision=(action == 'abstain'),
            notes=f'SCR Verify: {rel_type}',
        )

        confidence = truth_result.score
        if truth_result.action == 'abstain':
            action = 'abstain'
            revision_notes.append('진실성 평가 보류')

        # 2-3: SLKD 기반 신뢰도 보정
        slkd_adjusted = False
        if slkd_score > 0:
            confidence = self.apply_slkd_to_confidence(slkd_score, confidence)
            slkd_adjusted = True
            revision_notes.append(f'SLKD 보정 적용 (점수={slkd_score:.2f})')

        # 2-4: 최종 신뢰도 범위 제한
        confidence = max(0.0, min(1.0, confidence))

        # ============================================================
        # 3단계 Revise: 최종 액션 결정
        # ============================================================

        if action == 'accept' and confidence < 0.40:
            action = 'abstain'
            revision_notes.append('최종 신뢰도 임계값 미달')
        elif action == 'revise' and confidence >= 0.60:
            action = 'accept'
            revision_notes.append('수정 후 재수용')
        elif action == 'revise' and confidence < 0.40:
            action = 'abstain'
            revision_notes.append('수정 후 보류')

        return {
            'relation': relation,
            'verified': action == 'accept',
            'action': action,
            'confidence': round(confidence, 4),
            'slkd_adjusted': slkd_adjusted,
            'revision_notes': '; '.join(revision_notes) if revision_notes else '검증 통과',
            'truthfulness_score': round(truth_result.score, 4),
            'ekg_consistent': ekg_consistency,
        }

    def should_abstain(self, assessment: ConfidenceAssessment) -> bool:
        """임계값 이하로 보류가 필요한지 판단."""
        return assessment.action in ('abstain', 'reject')

    def generate_report(self) -> str:
        """신뢰도 임계값 관리자 보고서."""
        lines = []
        lines.append('=== 신뢰도 임계값 관리자 보고서 ===')
        lines.append('')

        lines.append('## 현재 임계값 설정')
        for name, threshold in self.thresholds.items():
            lines.append(
                f'- {name}: 임계값={threshold.threshold}, '
                f'미달 시 조치={threshold.action_below}, '
                f'설명={threshold.description}'
            )
        lines.append('')

        lines.append('## 평가 로그 (최근 10건)')
        recent = self.assessment_log[-10:] if self.assessment_log else []
        if not recent:
            lines.append('  평가 로그 없음')
        else:
            for log in recent:
                lines.append(
                    f'  - {log["module_name"]}: 점수={log["score"]}, '
                    f'임계값={log["threshold"]}, 통과={log["passed"]}, '
                    f'조치={log["action"]}, 등급={log["confidence_level"]}'
                )
        lines.append('')

        lines.append('## 환각 방지 정책')
        lines.append('- 신뢰도 임계값 미달 출력은 보류(abstain) 처리')
        lines.append('- 환각 탐지 시 즉시 거부(reject) 처리')
        lines.append('- 낮은 신뢰도는 저신뢰(low_confidence)로 표시')
        lines.append('- 항상 거짓 없이 진실만 말함 (불확실하면 "모른다"고 말함)')

        return '\n'.join(lines)


def run_confidence_demo():
    """신뢰도 임계값 데모."""
    manager = ConfidenceThresholdManager()

    print(manager.generate_report())

    print('\n=== 개별 평가 예시 ===')

    # 형태소 분석 평가 (통과)
    result1 = manager.assess('형태소_분석', 0.85, '형태소 분석 완료')
    print(f'형태소 분석: 점수={result1.score}, 통과={result1.passed}, 조치={result1.action}')

    # 사건 추출 평가 (미달)
    result2 = manager.assess('사건_추출', 0.5, '사건 추출 불완전')
    print(f'사건 추출: 점수={result2.score}, 통과={result2.passed}, 조치={result2.action}')
    print(f'  보류 필요: {manager.should_abstain(result2)}')

    # 관계 추출 평가 (모순 있음)
    result3 = manager.assess_relation_extraction(1, has_contradiction=True)
    print(f'관계 추출(모순): 점수={result3.score}, 통과={result3.passed}, 조치={result3.action}')

    # 검증 평가 (환각 탐지)
    result4 = manager.assess_verification(False, True)
    print(f'검증(환각): 점수={result4.score}, 통과={result4.passed}, 조치={result4.action}')
    print(f'  거부 필요: {manager.should_abstain(result4)}')

    print('\n=== 업데이트된 보고서 ===')
    print(manager.generate_report())


if __name__ == "__main__":
    run_confidence_demo()

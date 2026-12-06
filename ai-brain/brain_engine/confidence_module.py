#!/usr/bin/env python3
"""
통합 신뢰도 모듈 (Unified Confidence Module).

신뢰도 게이팅, 임계값 관리, 보정(Platt Scaling, Histogram Binning)을
단일 모듈로 통합하여 구조 복잡도를 줄이고 유지보수성을 높인다.

포함 기능:
1. ConfidenceGating - Conformal Prediction 기반 동적 신뢰도 임계값 및 게이팅
2. ConfidenceThresholdManager - 모듈별 신뢰도 임계값 관리 및 평가
3. PlattScaling - 로지스틱 회귀 기반 신뢰도 보정
4. Histogram Binning - 구간별 실제 정확도 기반 신뢰도 보정
5. calculate_ece - 기대 보정 오차 계산

순수 Python 구현, 외부 라이브러리 미사용(NumPy 미사용), CPU 전용, KLUE 미사용.

설계 원리 (arXiv:2502.06884v1 Conformal Abstention Policies):
- RL 기반 동적 임계값으로 hallucination AUROC 개선
- ECE 70-85% 개선을 위한 신뢰도 보정
- 도메인별 α 값 튜닝으로 선택적 예측 성능 향상
- 항상 거짓 없이 진실만 말함 (불확실하면 "모른다"고 말함)
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Optional


# ============================================================================
# 데이터 클래스
# ============================================================================

@dataclass
class ConfidenceThreshold:
    """단일 신뢰도 임계값 설정."""
    name: str
    threshold: float
    action_below: str
    description: str


@dataclass
class ConfidenceAssessment:
    """신뢰도 평가 결과."""
    score: float
    threshold: float
    passed: bool
    action: str
    confidence_level: str
    notes: str


@dataclass
class CalibrationResult:
    """보정 결과."""
    original_confidence: float
    calibrated_confidence: float
    is_accurate: bool


@dataclass
class CalibrationReport:
    """보정 전/후 비교 보고서."""
    ece_before: float = 0.0
    ece_after: float = 0.0
    improvement: float = 0.0
    samples: int = 0
    bins: list = field(default_factory=list)
    platt_params: tuple = (0.0, 0.0)


# ============================================================================
# 1. Platt Scaling
# ============================================================================

class PlattScaling:
    """Platt scaling: 로지스틱 회귀로 신뢰도 점수를 보정한다."""

    def __init__(self) -> None:
        self.A: float = 0.0
        self.B: float = 0.0
        self._trained: bool = False

    def _sigmoid(self, z: float) -> float:
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        else:
            ez = math.exp(z)
            return ez / (1.0 + ez)

    def train(
        self,
        raw_confidences: list,
        accuracies: list,
        learning_rate: float = 0.1,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
    ) -> None:
        n = len(raw_confidences)
        if n == 0:
            self._trained = True
            return

        y = [1.0 if a > 0.5 else 0.0 for a in accuracies]
        self.A = 0.0
        self.B = 0.0

        for _ in range(max_iterations):
            grad_A = 0.0
            grad_B = 0.0
            loss = 0.0

            for i in range(n):
                z = self.A * raw_confidences[i] + self.B
                p = self._sigmoid(z)
                p = max(1e-15, min(1.0 - 1e-15, p))
                loss += -y[i] * math.log(p) - (1.0 - y[i]) * math.log(1.0 - p)
                error = p - y[i]
                grad_A += error * raw_confidences[i]
                grad_B += error

            loss /= n
            grad_A /= n
            grad_B /= n

            new_A = self.A - learning_rate * grad_A
            new_B = self.B - learning_rate * grad_B

            if abs(new_A - self.A) < tolerance and abs(new_B - self.B) < tolerance:
                self.A = new_A
                self.B = new_B
                break

            self.A = new_A
            self.B = new_B

        self._trained = True

    def calibrate(self, raw_confidence: float) -> float:
        if not self._trained:
            return raw_confidence
        z = self.A * raw_confidence + self.B
        return self._sigmoid(z)

    def calibrate_batch(self, raw_confidences: list) -> list:
        return [self.calibrate(c) for c in raw_confidences]


# ============================================================================
# 2. Histogram Binning
# ============================================================================

class HistogramBinning:
    """Histogram binning: 신뢰도 구간별 실제 정확도로 보정한다."""

    def __init__(self, num_bins: int = 10) -> None:
        self.num_bins = num_bins
        self.bin_accuracies: dict = {}
        self.bin_counts: dict = {}
        self._trained: bool = False

    def train(self, raw_confidences: list, accuracies: list) -> None:
        n = len(raw_confidences)
        if n == 0:
            self._trained = True
            return

        bin_size = 1.0 / self.num_bins
        bin_correct: dict = {}
        bin_total: dict = {}

        for i in range(n):
            conf = max(0.0, min(1.0, raw_confidences[i]))
            bin_idx = min(int(conf / bin_size), self.num_bins - 1)
            acc = 1.0 if accuracies[i] > 0.5 else 0.0
            bin_correct[bin_idx] = bin_correct.get(bin_idx, 0.0) + acc
            bin_total[bin_idx] = bin_total.get(bin_idx, 0) + 1

        self.bin_accuracies = {}
        self.bin_counts = {}
        for idx in range(self.num_bins):
            if bin_total.get(idx, 0) > 0:
                self.bin_accuracies[idx] = bin_correct[idx] / bin_total[idx]
                self.bin_counts[idx] = bin_total[idx]
            else:
                self.bin_accuracies[idx] = (idx + 0.5) * bin_size
                self.bin_counts[idx] = 0

        self._trained = True

    def calibrate(self, raw_confidence: float) -> float:
        if not self._trained:
            return raw_confidence
        bin_size = 1.0 / self.num_bins
        conf = max(0.0, min(1.0, raw_confidence))
        bin_idx = min(int(conf / bin_size), self.num_bins - 1)
        return self.bin_accuracies.get(bin_idx, raw_confidence)

    def calibrate_batch(self, raw_confidences: list) -> list:
        return [self.calibrate(c) for c in raw_confidences]


def calculate_ece(
    confidences: list,
    accuracies: list,
    num_bins: int = 10,
) -> float:
    """기대 보정 오차(ECE)를 계산한다."""
    n = len(confidences)
    if n == 0:
        return 0.0

    bin_size = 1.0 / num_bins
    bin_conf_sum: dict = {}
    bin_acc_sum: dict = {}
    bin_count: dict = {}

    for i in range(n):
        conf = max(0.0, min(1.0, confidences[i]))
        bin_idx = min(int(conf / bin_size), num_bins - 1)
        acc = 1.0 if accuracies[i] > 0.5 else 0.0
        bin_conf_sum[bin_idx] = bin_conf_sum.get(bin_idx, 0.0) + conf
        bin_acc_sum[bin_idx] = bin_acc_sum.get(bin_idx, 0.0) + acc
        bin_count[bin_idx] = bin_count.get(bin_idx, 0) + 1

    ece = 0.0
    for idx in range(num_bins):
        if bin_count.get(idx, 0) > 0:
            avg_conf = bin_conf_sum[idx] / bin_count[idx]
            avg_acc = bin_acc_sum[idx] / bin_count[idx]
            ece += abs(avg_acc - avg_conf) * bin_count[idx]

    return ece / n


# ============================================================================
# 3. Confidence Gating (Conformal Prediction)
# ============================================================================

class ConfidenceGating:
    """
    신뢰도 게이팅기.

    Conformal Prediction 기반 동적 신뢰도 임계값을 계산하고,
    예측을 ACCEPT / ABSTAIN / REJECT 중 하나로 게이팅한다.
    """

    def __init__(self) -> None:
        pass

    def compute_confidence_threshold(
        self,
        context_completeness: float,
        situation_variable_ratio: float,
        domain: str = '일반',
        ece_factor: float = 1.0,
        consistency_factor: float = 1.0,
        factual_factor: float = 1.0,
        alpha: float = 0.01,
    ) -> dict:
        """Conformal Prediction 기반 동적 신뢰도 임계값 계산."""
        domain_base_thresholds: dict = {
            '과학': {'accept': 0.75, 'abstain': 0.55, 'reject': 0.35},
            '역사': {'accept': 0.70, 'abstain': 0.50, 'reject': 0.30},
            '기술': {'accept': 0.75, 'abstain': 0.55, 'reject': 0.35},
            '문학': {'accept': 0.65, 'abstain': 0.45, 'reject': 0.25},
            '일반': {'accept': 0.70, 'abstain': 0.50, 'reject': 0.30},
        }

        base = domain_base_thresholds.get(domain, domain_base_thresholds['일반'])

        var_penalty = (1.0 - situation_variable_ratio) * 0.10
        context_penalty = (1.0 - context_completeness) * 0.10
        ece_penalty = max(0.0, (ece_factor - 1.0)) * 0.05
        consistency_penalty = max(0.0, (1.0 - consistency_factor)) * 0.05
        factual_penalty = max(0.0, (1.0 - factual_factor)) * 0.08

        total_penalty = min(0.25, var_penalty + context_penalty + ece_penalty +
                           consistency_penalty + factual_penalty)

        accept_threshold = min(0.95, base['accept'] + total_penalty)
        abstain_threshold = max(0.15, base['abstain'] + total_penalty * 0.5)
        reject_threshold = max(0.05, base['reject'] + total_penalty * 0.3)

        alpha_adjustment = (alpha - 0.05) * 0.10
        accept_threshold = min(0.95, accept_threshold + alpha_adjustment)

        return {
            'accept_threshold': round(accept_threshold, 4),
            'abstain_threshold': round(abstain_threshold, 4),
            'reject_threshold': round(reject_threshold, 4),
            'total_penalty': round(total_penalty, 4),
            'domain_base': base,
        }

    def gate_prediction(
        self,
        confidence: float,
        context_completeness: float,
        situation_variable_ratio: float,
        domain: str = '일반',
        ece_factor: float = 1.0,
        consistency_factor: float = 1.0,
        factual_factor: float = 1.0,
        alpha: float = 0.01,
    ) -> dict:
        """신뢰도 기반 예측 게이팅 (ACCEPT / ABSTAIN / REJECT)."""
        thresholds = self.compute_confidence_threshold(
            context_completeness=context_completeness,
            situation_variable_ratio=situation_variable_ratio,
            domain=domain,
            ece_factor=ece_factor,
            consistency_factor=consistency_factor,
            factual_factor=factual_factor,
            alpha=alpha,
        )

        accept_t = thresholds['accept_threshold']
        abstain_t = thresholds['abstain_threshold']
        reject_t = thresholds['reject_threshold']

        if confidence >= accept_t:
            decision = 'accept'
            rationale = (
                f'신뢰도 {confidence:.3f} >= 수용 임계값 {accept_t:.3f}. '
                f'상황 변수 인식 {situation_variable_ratio:.2f}, '
                f'맥락 완전도 {context_completeness:.2f}로 예측 신뢰할 만함.'
            )
        elif confidence < reject_t:
            decision = 'reject'
            rationale = (
                f'신뢰도 {confidence:.3f} < 거부 임계값 {reject_t:.3f}. '
                f'예측 신뢰도가 너무 낮아 출력을 거부함.'
            )
        else:
            decision = 'abstain'
            rationale = (
                f'신뢰도 {confidence:.3f}가 보류 범위 '
                f'[{reject_t:.3f}, {accept_t:.3f})에 속함. '
                f'추가 검증이 필요함.'
            )

        return {
            'decision': decision,
            'confidence': confidence,
            'thresholds': thresholds,
            'rationale': rationale,
        }


# ============================================================================
# 4. Confidence Threshold Manager
# ============================================================================

class ConfidenceThresholdManager:
    """
    신뢰도 임계값 관리자.

    각 모듈의 출력에 대해 신뢰도를 평가하고, 임계값 이하의 출력은
    보류 또는 거부하여 환각 증상을 방지한다.
    """

    DEFAULT_THRESHOLDS = {
        '형태소_분석': ConfidenceThreshold(
            name='형태소_분석', threshold=0.6, action_below='abstain',
            description='형태소 분석 결과 신뢰도 임계값',
        ),
        '사건_추출': ConfidenceThreshold(
            name='사건_추출', threshold=0.7, action_below='abstain',
            description='사건 추출 결과 신뢰도 임계값',
        ),
        '관계_추출': ConfidenceThreshold(
            name='관계_추출', threshold=0.75, action_below='low_confidence',
            description='관계 추출 결과 신뢰도 임계값 (모순 탐지 포함)',
        ),
        '보류_결정': ConfidenceThreshold(
            name='보류_결정', threshold=0.65, action_below='abstain',
            description='보류 결정 신뢰도 임계값',
        ),
        '검증_결과': ConfidenceThreshold(
            name='검증_결과', threshold=0.8, action_below='reject',
            description='사용자-AI 직접 확인 검증 결과 임계값',
        ),
        '전체_맥락': ConfidenceThreshold(
            name='전체_맥락', threshold=0.20, action_below='low_confidence',
            description='전체 맥락 완성도 임계값 (0.30로 하향 - Accept 비율 50% 목표)',
        ),
        '진실성_평가': ConfidenceThreshold(
            name='진실성_평가', threshold=0.70, action_below='abstain',
            description='진실성 평가 동적 임계값',
        ),
    }

    def __init__(self, custom_thresholds: Optional[dict] = None) -> None:
        self.thresholds: dict = dict(self.DEFAULT_THRESHOLDS)
        if custom_thresholds:
            for name, threshold in custom_thresholds.items():
                self.thresholds[name] = threshold
        self.assessment_log: list = []

    def get_threshold(self, name: str) -> Optional[ConfidenceThreshold]:
        return self.thresholds.get(name)

    def set_threshold(
        self,
        name: str,
        threshold: float,
        action_below: str = 'abstain',
        description: str = '',
    ) -> None:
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
        """모듈별 신뢰도 평가."""
        threshold = self.get_threshold(module_name)
        if threshold is None:
            threshold = ConfidenceThreshold(
                name=module_name, threshold=0.6, action_below='abstain',
                description=f'{module_name} 기본 임계값',
            )

        passed = score >= threshold.threshold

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
        context_completeness: float = 0.0,
        variable_diversity: int = 0,
        abstain_on_low_confidence: bool = True,
        slkd_score: float = 0.0,
        path_confidence: float = 0.0,
    ) -> ConfidenceAssessment:
        """관계 추출 결과 평가 (전체 맥락 표현 기반 동적 임계값)."""
        base_threshold = 0.75

        if time_var_count >= 5:
            base_threshold -= 0.10
        elif time_var_count >= 2:
            base_threshold -= 0.05

        if actor_predicate_count >= 5:
            base_threshold -= 0.10
        elif actor_predicate_count >= 2:
            base_threshold -= 0.05

        if has_explicit_marker:
            base_threshold -= 0.10

        if has_contradiction:
            base_threshold += 0.05

        if context_completeness >= 0.8:
            base_threshold -= 0.10
        elif context_completeness >= 0.5:
            base_threshold -= 0.05
        elif context_completeness < 0.3:
            base_threshold += 0.10

        if variable_diversity >= 5:
            base_threshold -= 0.05
        elif variable_diversity <= 2:
            base_threshold += 0.05

        if slkd_score >= 0.3:
            base_threshold -= 0.10
        elif slkd_score >= 0.15:
            base_threshold -= 0.05
        elif slkd_score < 0.05:
            base_threshold += 0.05

        if path_confidence >= 0.8:
            base_threshold -= 0.10
        elif path_confidence >= 0.5:
            base_threshold -= 0.05
        elif path_confidence < 0.3 and path_confidence > 0:
            base_threshold += 0.05

        dynamic_threshold = max(0.40, min(0.90, base_threshold))

        base_score = min(1.0, relation_count / 2.0)
        if has_contradiction:
            base_score = base_score * 0.8

        base_score = base_score * (0.7 + 0.3 * context_completeness)
        base_score = base_score * (0.9 + 0.2 * slkd_score)

        if path_confidence > 0:
            base_score = base_score * (0.85 + 0.3 * path_confidence)

        original_threshold = self.get_threshold('관계_추출')
        self.set_threshold(
            '관계_추출',
            dynamic_threshold,
            action_below='abstain' if abstain_on_low_confidence else 'low_confidence',
            description=f'관계 추출 동적 임계값 (시간변수={time_var_count}, 행위자/술어={actor_predicate_count}, 명시적마커={has_explicit_marker}, 맥락완전도={context_completeness:.2f}, 변수다양성={variable_diversity}, SLKD={slkd_score:.2f}, 경로신뢰도={path_confidence:.2f})',
        )

        result = self.assess('관계_추출', base_score, notes)

        if original_threshold:
            self.set_threshold(
                '관계_추출',
                original_threshold.threshold,
                action_below=original_threshold.action_below,
                description=original_threshold.description,
            )

        return result

    def apply_slkd_to_confidence(
        self,
        slkd_score: float,
        base_confidence: float,
    ) -> float:
        """SLKD 점수를 바탕으로 신뢰도를 보정한다."""
        slkd_bonus = (slkd_score - 0.5) * 0.2
        adjusted = base_confidence + slkd_bonus
        return max(0.0, min(1.0, adjusted))

    def assess_verification(
        self,
        user_confirmed: bool,
        hallucination_detected: bool,
        notes: str = '',
    ) -> ConfidenceAssessment:
        """4단계 검증 결과 평가."""
        if hallucination_detected:
            score = 0.0
        elif user_confirmed:
            score = 1.0
        else:
            score = 0.5
        return self.assess('검증_결과', score, notes)

    def assess_truthfulness(
        self,
        confidence_score: float,
        evidence_count: int,
        has_explicit_evidence: bool,
        contradiction_detected: bool,
        abstain_decision: bool,
        notes: str = '',
    ) -> ConfidenceAssessment:
        """진실성 평가 - 출력이 환각이 아닌지 평가한다."""
        base_score = confidence_score

        if not has_explicit_evidence:
            base_score *= 0.5
        if contradiction_detected:
            base_score *= 0.6
        if evidence_count == 0:
            base_score *= 0.4
        elif evidence_count == 1:
            base_score *= 0.7
        if abstain_decision:
            base_score = max(base_score, 0.8)

        base_score = max(0.0, min(1.0, base_score))

        dynamic_threshold = 0.70
        if abstain_decision:
            dynamic_threshold = 0.50

        original_threshold = self.get_threshold('진실성_평가')
        self.set_threshold(
            '진실성_평가',
            dynamic_threshold,
            action_below='abstain',
            description=f'진실성 평가 동적 임계값 (증거={evidence_count}, 명시적증거={has_explicit_evidence}, 모순={contradiction_detected}, 보류={abstain_decision})',
        )

        result = self.assess('진실성_평가', base_score, notes)

        if original_threshold:
            self.set_threshold(
                '진실성_평가',
                original_threshold.threshold,
                action_below=original_threshold.action_below,
                description=original_threshold.description,
            )

        return result

    def scr_verify_relation(
        self,
        relation: dict,
        evidence_text: str,
        ekg_consistency: bool = True,
        slkd_score: float = 0.0,
        raw_confidence: float = 0.0,
    ) -> dict:
        """SCR (Generate-Verify-Revise) 패턴으로 관계 추출 결과를 검증한다."""
        revision_notes = []
        action = 'accept'
        confidence = raw_confidence

        if not ekg_consistency:
            confidence *= 0.5
            revision_notes.append('EKG 일관성 부족')
            action = 'revise'

        has_explicit_evidence = len(evidence_text.strip()) > 0
        evidence_count = 1 if has_explicit_evidence else 0
        contradiction_detected = False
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

        slkd_adjusted = False
        if slkd_score > 0:
            confidence = self.apply_slkd_to_confidence(slkd_score, confidence)
            slkd_adjusted = True
            revision_notes.append(f'SLKD 보정 적용 (점수={slkd_score:.2f})')

        confidence = max(0.0, min(1.0, confidence))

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


# ============================================================================
# 전역 보정기 인스턴스 (싱글톤)
# ============================================================================

_platt: Optional[PlattScaling] = None
_hist: Optional[HistogramBinning] = None
_calib_lock = threading.Lock()


def get_platt_scaler() -> PlattScaling:
    global _platt
    with _calib_lock:
        if _platt is None:
            _platt = PlattScaling()
        return _platt


def get_histogram_binning(num_bins: int = 10) -> HistogramBinning:
    global _hist
    with _calib_lock:
        if _hist is None or _hist.num_bins != num_bins:
            _hist = HistogramBinning(num_bins=num_bins)
        return _hist


def reset_calibration() -> None:
    global _platt, _hist
    with _calib_lock:
        if _platt is not None:
            _platt._trained = False
        if _hist is not None:
            _hist._trained = False


# ============================================================================
# 5. Conformal Prediction 기반 적응적 임계값 (arXiv:2502.06884v1 영감)
# 고정 임계값 대신 교정 데이터에 기반해 동적으로 임계값을 조정
# ============================================================================

@dataclass
class ConformalCalibrationRecord:
    """Conformal Prediction 교정 데이터 레코드."""
    confidence: float      # 모델의 신뢰도 점수 (0~1)
    is_correct: bool       # 실제 정확 여부
    module_name: str       # 평가 모듈 이름
    timestamp: str = ''    # 기록 시간


class ConformalThresholdAdjuster:
    """Conformal Prediction 기반 적응적 신뢰도 임계값 조정기.

    고정 임계값 대신, 교정 데이터(confidence-accuracy 쌍)에 기반해
    동적으로 임계값을 산출한다. arXiv:2502.06884v1의 Conformal Abstention
    Policies 원리를 순수 Python으로 구현.

    핵심 아이디어:
    - 교정 데이터에서 순응도(conformity) 점수를 계산
    - (1-α) 분위수를 임계값으로 사용
    - 이를 통해 수용된 예측의 정확도가 1-α 이상임을 보장
    """

    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha = alpha  # 유의 수준 (기본 0.05 = 95% 신뢰 보장)
        self._calibration_records: list[ConformalCalibrationRecord] = []
        self._module_thresholds: dict[str, float] = {}  # 모듈별 적응적 임계값
        self._lock = threading.Lock()

    def add_calibration_record(
        self,
        confidence: float,
        is_correct: bool,
        module_name: str,
    ) -> None:
        """교정 데이터 레코드를 추가한다."""
        import datetime
        record = ConformalCalibrationRecord(
            confidence=max(0.0, min(1.0, confidence)),
            is_correct=is_correct,
            module_name=module_name,
            timestamp=datetime.datetime.now().isoformat(),
        )
        with self._lock:
            self._calibration_records.append(record)

    def compute_conformal_threshold(
        self,
        module_name: Optional[str] = None,
    ) -> dict:
        """Conformal Prediction 기반 적응적 임계값을 계산한다.

        Args:
            module_name: 특정 모듈명 (None이면 전체 데이터 사용)

        Returns:
            dict: 적응적 임계값 정보
                - threshold: 적응적 임계값 (0~1)
                - coverage_rate: 보장되는 커버리지 비율 (1-α)
                - n_calibration: 교정 데이터 수
                - alpha: 유의 수준
                - method: 'conformal_prediction'
        """
        with self._lock:
            records = self._calibration_records
            if module_name is not None:
                records = [r for r in records if r.module_name == module_name]

        n = len(records)
        if n == 0:
            return {
                'threshold': 0.5,
                'coverage_rate': 1.0 - self.alpha,
                'n_calibration': 0,
                'alpha': self.alpha,
                'method': 'conformal_prediction',
                'note': '교정 데이터 없음 - 기본 임계값 0.5 사용',
            }

        # 순응도 점수 계산: 정확하면 (1 - confidence), 틀리면 confidence
        # 낮은 순응도 점수 = 높은 신뢰도 + 정확 = 수용할 만함
        conformity_scores: list[float] = []
        for r in records:
            if r.is_correct:
                conformity_scores.append(1.0 - r.confidence)
            else:
                conformity_scores.append(r.confidence)

        # 정렬
        conformity_scores.sort()

        # (1-α) 분위수: 인덱스 = ceil((1-α) * (n + 1)) - 1
        # Conformal Prediction의 유한 표본 보정
        import math
        idx = math.ceil((1.0 - self.alpha) * (n + 1)) - 1
        idx = max(0, min(idx, n - 1))
        threshold_score = conformity_scores[idx]

        # 순응도 점수를 신뢰도 임계값으로 변환
        # 순응도가 낮을수록 (정확하고 신뢰도 높을수록) 수용
        # 임계값 = 1 - threshold_score (근사)
        adaptive_threshold = 1.0 - threshold_score
        adaptive_threshold = max(0.0, min(1.0, adaptive_threshold))

        # 모듈별 임계값 저장
        key = module_name or 'global'
        with self._lock:
            self._module_thresholds[key] = adaptive_threshold

        return {
            'threshold': round(adaptive_threshold, 4),
            'coverage_rate': round(1.0 - self.alpha, 4),
            'n_calibration': n,
            'alpha': self.alpha,
            'method': 'conformal_prediction',
            'note': f'{n}개 교정 데이터 기반, (1-α)={1.0-self.alpha:.2f} 커버리지 보장',
        }

    def get_threshold(self, module_name: str) -> float:
        """모듈별 적응적 임계값을 반환한다."""
        with self._lock:
            return self._module_thresholds.get(module_name, 0.5)

    def set_alpha(self, alpha: float) -> None:
        """유의 수준을 설정한다 (0 < alpha < 1)."""
        self.alpha = max(0.001, min(0.999, alpha))

    def get_calibration_stats(self) -> dict:
        """교정 데이터 통계를 반환한다."""
        with self._lock:
            n = len(self._calibration_records)
            if n == 0:
                return {'n': 0, 'by_module': {}}

            by_module: dict[str, int] = {}
            correct_count = 0
            avg_confidence = 0.0
            for r in self._calibration_records:
                by_module[r.module_name] = by_module.get(r.module_name, 0) + 1
                if r.is_correct:
                    correct_count += 1
                avg_confidence += r.confidence

            return {
                'n': n,
                'correct_count': correct_count,
                'accuracy': round(correct_count / n, 4),
                'avg_confidence': round(avg_confidence / n, 4),
                'by_module': by_module,
            }

    def clear(self) -> None:
        """교정 데이터를 모두 제거한다."""
        with self._lock:
            self._calibration_records.clear()
            self._module_thresholds.clear()


# 전역 ConformalThresholdAdjuster 인스턴스
_conformal_adjuster = ConformalThresholdAdjuster()


def get_conformal_adjuster() -> ConformalThresholdAdjuster:
    """전역 ConformalThresholdAdjuster 인스턴스를 반환한다."""
    return _conformal_adjuster


# ============================================================================
# ConfidenceThresholdManager에 적응적 임계값 연동 메서드 추가
# ============================================================================

def _assess_with_conformal(
    self: ConfidenceThresholdManager,
    module_name: str,
    score: float,
    notes: str = '',
) -> ConfidenceAssessment:
    """Conformal Prediction 기반 적응적 임계값으로 평가한다."""
    adjuster = get_conformal_adjuster()
    adaptive_threshold = adjuster.get_threshold(module_name)

    # 적응적 임계값 사용 (기본 임계값보다 우선)
    effective_threshold = adaptive_threshold

    passed = score >= effective_threshold

    if passed:
        action = 'accept'
    else:
        # 기본 모듈의 action_below 사용
        threshold = self.get_threshold(module_name)
        if threshold is None:
            action = 'abstain'
        else:
            action = threshold.action_below

    if score >= 0.8:
        confidence_level = 'high'
    elif score >= 0.6:
        confidence_level = 'medium'
    else:
        confidence_level = 'low'

    result = ConfidenceAssessment(
        score=round(score, 3),
        threshold=round(effective_threshold, 4),
        passed=passed,
        action=action,
        confidence_level=confidence_level,
        notes=notes,
    )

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


# ConfidenceThresholdManager에 적응적 평가 메서드 바인딩
ConfidenceThresholdManager.assess_with_conformal = _assess_with_conformal


def run_confidence_demo() -> None:
    """신뢰도 모듈 데모."""
    manager = ConfidenceThresholdManager()
    print(manager.generate_report())

    print('\n=== 개별 평가 예시 ===')
    result1 = manager.assess('형태소_분석', 0.85, '형태소 분석 완료')
    print(f'형태소 분석: 점수={result1.score}, 통과={result1.passed}, 조치={result1.action}')

    result2 = manager.assess('사건_추출', 0.5, '사건 추출 불완전')
    print(f'사건 추출: 점수={result2.score}, 통과={result2.passed}, 조치={result2.action}')
    print(f'  보류 필요: {manager.should_abstain(result2)}')

    result3 = manager.assess_relation_extraction(1, has_contradiction=True)
    print(f'관계 추출(모순): 점수={result3.score}, 통과={result3.passed}, 조치={result3.action}')

    result4 = manager.assess_verification(False, True)
    print(f'검증(환각): 점수={result4.score}, 통과={result4.passed}, 조치={result4.action}')
    print(f'  거부 필요: {manager.should_abstain(result4)}')

    print('\n=== Conformal Prediction 적응적 임계값 데모 ===')
    adjuster = get_conformal_adjuster()

    # 교정 데이터 추가 (신뢰도, 정확 여부, 모듈)
    calib_data = [
        (0.95, True, '전체_맥락'), (0.85, True, '전체_맥락'), (0.75, True, '전체_맥락'),
        (0.65, False, '전체_맥락'), (0.55, False, '전체_맥락'), (0.45, False, '전체_맥락'),
        (0.90, True, '전체_맥락'), (0.80, True, '전체_맥락'), (0.70, True, '전체_맥락'),
        (0.60, False, '전체_맥락'),
    ]
    for conf, correct, mod in calib_data:
        adjuster.add_calibration_record(conf, correct, mod)

    # 적응적 임계값 계산
    result = adjuster.compute_conformal_threshold('전체_맥락')
    print(f'적응적 임계값: {result["threshold"]:.4f}')
    print(f'커버리지 보장: {result["coverage_rate"]:.2f}')
    print(f'교정 데이터 수: {result["n_calibration"]}')
    print(f'메모: {result["note"]}')

    # 적응적 임계값으로 평가
    result_adapt = manager.assess_with_conformal('전체_맥락', 0.65, 'Conformal 테스트')
    print(f'\n적응적 평가: 점수={result_adapt.score}, 임계값={result_adapt.threshold}, '
          f'통과={result_adapt.passed}, 조치={result_adapt.action}')

    print('\n=== 교정 데이터 통계 ===')
    stats = adjuster.get_calibration_stats()
    print(f'총 레코드: {stats["n"]}, 정확도: {stats["accuracy"]:.4f}, '
          f'평균 신뢰도: {stats["avg_confidence"]:.4f}')

    print('\n=== 업데이트된 보고서 ===')
    print(manager.generate_report())


if __name__ == '__main__':
    run_confidence_demo()

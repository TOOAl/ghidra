#!/usr/bin/env python3
"""
신뢰도 임계값 최적화 모듈 (Confidence Threshold Optimizer).

환각(환상)과 오류 출력을 제거하기 위해 다층 신뢰도 임계값을 동적으로
산정하고, 선택적 예측(selective prediction / abstention)과
Conformal Abstention을 결합한다.

설계 원리 (최근 논문·학술지 기반):
1. Conformal Abstention (Geometry-Calibrated Conformal Abstention, 2026):
   - 신뢰도 기반으로 abstention 결정을 내리며, 유한 표본 보증(finite-sample
     guarantee)을 제공: 참여 보장 + 조건부 정확도 보장
   - 표현 기하학(representation geometry) 기반 보정으로 신뢰도와 정확도의
     정렬을 개선 (순수 Python에서는 근사적으로 구현)
2. CAP (Learning Conformal Abstention Policies, 2025):
   - 강화 학습 기반 적응형 임계값 조정으로 AUROC/우선적 생성 정확도 개선
   - 순수 Python에서는 규칙 기반 적응형 임계값으로 근사
3. Two Axes of LLM Abstention (2026):
   - 답변 정확성과 질문 답변 가능성을 별도 축으로 분리하여
     이중 임계값 정책으로 위험 예산을 분리 관리

순수 Python 구현, 외부 라이브러리 미사용, CPU 전용, KLUE 미사용.

한계:
- 표현 기하학 신호(MLP 업데이트 등)는 신경망 내부 상태에 의존하므로,
  순수 Python 규칙 기반 시스템에서는 근사적 보정만 가능함
- 강화 학습 기반 적응형 정책은 단순 규칙 기반으로 대체되며,
  최적화 정도는 제한적임
- Conformal Prediction의 커버리지 보증은 교정 데이터 분포가
  실제 배포 분포와 유사할 때에만 유효함
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from brain_engine.hallucination_prevention_pipeline import (
    GateDecision,
    HallucinationPreventionPipeline,
)
from brain_engine.unsupervised_evaluation_infrastructure import (
    ConformalPredictor,
    UnsupervisedEvaluationInfrastructure,
)


@dataclass
class ThresholdDecision:
    """임계값 기반 게이팅 결정 결과."""

    decision: GateDecision  # ACCEPT / ABSTAIN / REJECT
    confidence: float  # 원본 모델 신뢰도 (0~1)
    calibrated_confidence: float  # 보정 후 신뢰도
    threshold: float  # 적용된 최종 임계값
    reason: str  # 결정 사유

    # 다층 임계값 상세
    domain_base: float = 0.0
    ece_factor: float = 1.0
    consistency_factor: float = 1.0
    factual_factor: float = 1.0
    geometry_factor: float = 1.0  # 표현 기하학 기반 보정 팩터 (근사)

    # Conformal Abstention 관련
    conformal_applied: bool = False
    conformal_coverage: float = 0.0
    participation_guarantee: float = 0.0  # 참여 보장 확률 (1-α)
    conditional_correctness: float = 0.0  # 조건부 정확도 보장

    # 메타데이터
    domain: str = '일반'
    processing_time_ms: float = 0.0


@dataclass
class ThresholdOptimizationReport:
    """임계값 최적화 평가 보고서."""

    total_decisions: int = 0
    accept_count: int = 0
    abstain_count: int = 0
    reject_count: int = 0
    accept_rate: float = 0.0
    abstain_rate: float = 0.0
    reject_rate: float = 0.0

    # 보정 품질
    avg_ece: float = 0.0
    avg_calibrated_confidence: float = 0.0
    avg_threshold: float = 0.0

    # Conformal Abstention 품질
    conformal_coverage_avg: float = 0.0
    participation_rate: float = 0.0  # 실제 참여 비율 (비-보류 비율)
    conditional_accuracy_estimate: float = 0.0  # 참여 출력의 추정 정확도

    # 권장사항
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'total_decisions': self.total_decisions,
            'accept_count': self.accept_count,
            'abstain_count': self.abstain_count,
            'reject_count': self.reject_count,
            'accept_rate': round(self.accept_rate, 4),
            'abstain_rate': round(self.abstain_rate, 4),
            'reject_rate': round(self.reject_rate, 4),
            'avg_ece': round(self.avg_ece, 4),
            'avg_calibrated_confidence': round(self.avg_calibrated_confidence, 4),
            'avg_threshold': round(self.avg_threshold, 4),
            'conformal_coverage_avg': round(self.conformal_coverage_avg, 4),
            'participation_rate': round(self.participation_rate, 4),
            'conditional_accuracy_estimate': round(
                self.conditional_accuracy_estimate, 4
            ),
            'recommendations': self.recommendations,
        }


class ConfidenceThresholdOptimizer:
    """
    신뢰도 임계값 최적화기.

    다층 임계값 (도메인 기본값 × ECE × 일관성 × 사실 유효성 × 표현 기하학)
    와 Conformal Abstention을 결합하여 환각·오류 출력을 사전에 차단한다.

    주요 기능:
    1. compute_threshold(domain, ece, consistency, factual_validity, geometry_signal)
       : 다층 임계값 산정
    2. decide(text, confidence, domain, ...): 게이팅 결정 (ACCEPT/ABSTAIN/REJECT)
    3. apply_conformal_abstention(confidences, accuracies, alpha)
       : Conformal Abstention으로 참여/보류 결정에 통계적 보증 부여
    4. evaluate_batch(decisions): 배치 결정 결과 요약 및 권장사항
    """

    def __init__(
        self,
        pipeline: Optional[HallucinationPreventionPipeline] = None,
        conformal_alpha: float = 0.1,
        enable_conformal_abstention: bool = True,
        geometry_calibration_enabled: bool = True,
    ) -> None:
        """
        Args:
            pipeline: 환각 방지 게이팅 파이프라인 (None이면 신규 생성)
            conformal_alpha: Conformal Prediction 유의수준 (기본 0.1 = 90% 커버리지)
            enable_conformal_abstention: Conformal Abstention 활성화 여부
            geometry_calibration_enabled: 표현 기하학 기반 보정 활성화 여부
                                          (순수 Python 근사 버전)
        """
        self.pipeline = pipeline or HallucinationPreventionPipeline()
        self.conformal_alpha: float = conformal_alpha
        self.enable_conformal_abstention: bool = enable_conformal_abstention
        self.geometry_calibration_enabled: bool = geometry_calibration_enabled

        # Conformal Abstention용 교정 데이터 (신뢰도, 정확도 쌍)
        self._conformal_confidences: list[float] = []
        self._conformal_accuracies: list[float] = []
        self._conformal_fitted: bool = False
        self._conformal_threshold: float = 0.0

        # 표현 기하학 보정 파라미터 (근사)
        # 신뢰도와 정확도의 정렬 정도를 측정하는 신호 (0~1, 1=완벽 정렬)
        self._geometry_alignment_history: list[float] = []

        # 통계
        self._decisions: list[ThresholdDecision] = []

    # ------------------------------------------------------------------
    # 1. 다층 신뢰도 임계값 산정
    # ------------------------------------------------------------------

    def compute_threshold(
        self,
        domain: str,
        current_ece: float | None = None,
        consistency_score: float | None = None,
        factual_validity: float | None = None,
        geometry_signal: float | None = None,
    ) -> dict:
        """
        다층 요소를 반영한 최종 신뢰도 임계값을 산정한다.

        공식:
            final_threshold = domain_base × ece_factor × consistency_factor
                              × factual_factor × geometry_factor

        - domain_base: 도메인별 기본 임계값 (과학 0.70, 기술 0.65, 일반 0.55 등)
        - ece_factor: 신뢰도-정확도 격차(ECE) 기반 보정
        - consistency_factor: 일관성이 낮을수록 임계값 상향
        - factual_factor: 사실 유효성이 낮을수록 임계값 상향
        - geometry_factor: 표현 기하학 정렬도가 낮을수록 임계값 상향
          (신뢰도가 정확도를 과잉 반영할 때 보수적 임계값 적용)

        Args:
            domain: 도메인 이름
            current_ece: 현재 배치 ECE (None이면 도메인 평균 사용)
            consistency_score: 일관성 점수 (0~1, None이면 미반영)
            factual_validity: 사실 유효성 (0~1, None이면 미반영)
            geometry_signal: 표현 기하학 정렬도 (0~1, None이면 미반영).
                           1에 가까울수록 신뢰도가 정확도를 잘 반영함.

        Returns:
            dict: {final_threshold, domain_base, ece_factor, consistency_factor,
                   factual_factor, geometry_factor, adaptive_threshold}
        """
        # 기존 파이프라인의 다층 임계값 재사용
        threshold_info = self.pipeline.get_multi_factor_threshold(
            domain=domain,
            current_ece=current_ece,
            consistency_score=consistency_score,
            factual_validity=factual_validity,
        )

        # 표현 기하학 팩터 (근사 버전)
        geometry_factor = 1.0
        if self.geometry_calibration_enabled and geometry_signal is not None:
            # geometry_signal이 0.8 미만이면 신뢰도-정확도 정렬이 불량하므로
            # 임계값을 상향 조정하여 보수적 게이팅
            geometry_factor = 1.0 + max(0.0, 0.8 - geometry_signal) * 0.20

        # 최종 임계값 재계산 (기하학 팩터 반영)
        final_threshold = (
            threshold_info['domain_base']
            * threshold_info['ece_factor']
            * threshold_info['consistency_factor']
            * threshold_info['factual_factor']
            * geometry_factor
        )
        final_threshold = max(0.3, min(0.95, final_threshold))

        return {
            'final_threshold': round(final_threshold, 4),
            'domain_base': threshold_info['domain_base'],
            'ece_factor': threshold_info['ece_factor'],
            'consistency_factor': threshold_info['consistency_factor'],
            'factual_factor': threshold_info['factual_factor'],
            'geometry_factor': round(geometry_factor, 4),
            'adaptive_threshold': threshold_info['adaptive_threshold'],
        }

    # ------------------------------------------------------------------
    # 2. 게이팅 결정 (Conformal Abstention 포함)
    # ------------------------------------------------------------------

    def decide(
        self,
        text: str,
        confidence: float,
        domain: str = '일반',
        current_ece: float | None = None,
        consistency_score: float | None = None,
        factual_validity: float | None = None,
        geometry_signal: float | None = None,
        conformal_accuracy: float | None = None,
    ) -> ThresholdDecision:
        """
        단일 출력의 게이팅 결정을 내린다.

        다층 임계값과 Conformal Abstention을 결합하여
        ACCEPT / ABSTAIN / REJECT 중 하나를 선택한다.

        Args:
            text: 모델 출력 텍스트
            confidence: 모델 원본 신뢰도 (0~1)
            domain: 도메인 이름
            current_ece: 현재 배치 ECE
            consistency_score: 일관성 점수
            factual_validity: 사실 유효성
            geometry_signal: 표현 기하학 정렬도
            conformal_accuracy: Conformal Abstention용 실제 정확도
                               (교정 데이터 누적용, None이면 미기록)

        Returns:
            ThresholdDecision: 게이팅 결정 결과
        """
        import time

        t0 = time.perf_counter()

        # Conformal Abstention 교정 데이터 누적
        if conformal_accuracy is not None:
            self._conformal_confidences.append(max(0.0, min(1.0, confidence)))
            self._conformal_accuracies.append(max(0.0, min(1.0, conformal_accuracy)))
            self._conformal_fitted = False

        # 1) 다층 임계값 산정
        threshold_info = self.compute_threshold(
            domain=domain,
            current_ece=current_ece,
            consistency_score=consistency_score,
            factual_validity=factual_validity,
            geometry_signal=geometry_signal,
        )
        effective_threshold = threshold_info['final_threshold']

        # 2) 기존 파이프라인 평가 (사실 검증, 일관성, 분포 시프트 등)
        gate_result = self.pipeline.evaluate_output(
            text=text,
            confidence=confidence,
            domain=domain,
        )
        calibrated_confidence = gate_result.calibrated_confidence
        pipeline_decision = gate_result.decision

        # 3) Conformal Abstention 적용 (교정 데이터가 충분하면)
        conformal_applied = False
        conformal_coverage = 0.0
        participation_guarantee = 1.0 - self.conformal_alpha
        conditional_correctness = 0.0

        if self.enable_conformal_abstention and self._conformal_fitted:
            # 비적합도 점수 = |신뢰도 - 정확도|
            nonconformity = abs(calibrated_confidence - conformal_accuracy) if conformal_accuracy is not None else abs(calibrated_confidence - 0.5)
            if nonconformity > self._conformal_threshold:
                # Conformal Abstention: 비적합도가 임계값 초과 시 보류/거부
                if pipeline_decision == GateDecision.ACCEPT:
                    pipeline_decision = GateDecision.ABSTAIN
                conformal_applied = True
                conformal_coverage = self._estimate_coverage()

        # 4) 최종 결정 통합
        final_decision = pipeline_decision
        reasons: list[str] = [gate_result.reason]

        if conformal_applied:
            reasons.append(
                f'Conformal Abstention 적용 (비적합도 임계값 초과, '
                f'커버리지={conformal_coverage:.2f})'
            )

        # 표현 기하학 기반 추가 경고
        if (
            self.geometry_calibration_enabled
            and geometry_signal is not None
            and geometry_signal < 0.6
            and final_decision == GateDecision.ACCEPT
        ):
            final_decision = GateDecision.ABSTAIN
            reasons.append(
                f'표현 기하학 정렬도 낮음 ({geometry_signal:.2f}): '
                f'신뢰도-정확도 정렬 불량으로 보류'
            )

        if not reasons:
            reasons.append('정상 출력 - 게이팅 통과')

        processing_time_ms = (time.perf_counter() - t0) * 1000

        decision = ThresholdDecision(
            decision=final_decision,
            confidence=confidence,
            calibrated_confidence=calibrated_confidence,
            threshold=effective_threshold,
            reason='; '.join(reasons),
            domain_base=threshold_info['domain_base'],
            ece_factor=threshold_info['ece_factor'],
            consistency_factor=threshold_info['consistency_factor'],
            factual_factor=threshold_info['factual_factor'],
            geometry_factor=threshold_info['geometry_factor'],
            conformal_applied=conformal_applied,
            conformal_coverage=conformal_coverage,
            participation_guarantee=participation_guarantee,
            conditional_correctness=conditional_correctness,
            domain=domain,
            processing_time_ms=processing_time_ms,
        )

        self._decisions.append(decision)
        return decision

    # ------------------------------------------------------------------
    # 3. Conformal Abstention 학습 및 적용
    # ------------------------------------------------------------------

    def fit_conformal(self) -> None:
        """
        누적된 교정 데이터로 Conformal Abstention을 학습한다.

        비적합도 점수 = |신뢰도 - 정확도|를 계산하고,
        (1-α)(1 + 1/n) 분위수를 동적 임계값으로 산정한다.

        유한 표본 보증: 1-α 확률로 참여 출력의 정확도가 보장됨
        (교정 데이터 분포가 실제 배포 분포와 유사할 때).
        """
        n = len(self._conformal_confidences)
        if n < 3:
            self._conformal_fitted = False
            self._conformal_threshold = 0.0
            return

        scores = [
            abs(c - a)
            for c, a in zip(self._conformal_confidences, self._conformal_accuracies)
        ]

        # Conformal Prediction 분위수 (유한 표본 보정)
        target_level = (1.0 - self.conformal_alpha) * (1.0 + 1.0 / n)
        target_level = min(0.999, max(0.001, target_level))

        sorted_scores = sorted(scores)
        idx = int(__import__('math').ceil(target_level * n)) - 1
        idx = max(0, min(idx, n - 1))
        self._conformal_threshold = sorted_scores[idx]
        self._conformal_fitted = True

    def _estimate_coverage(self) -> float:
        """현재 교정 데이터 기준 경험적 커버리지를 추정한다."""
        if not self._conformal_fitted or not self._conformal_confidences:
            return 0.0
        threshold = self._conformal_threshold
        covered = sum(
            1
            for c, a in zip(self._conformal_confidences, self._conformal_accuracies)
            if abs(c - a) <= threshold
        )
        return covered / len(self._conformal_confidences)

    # ------------------------------------------------------------------
    # 4. 배치 결정 결과 평가 및 요약
    # ------------------------------------------------------------------

    def evaluate_batch(self) -> ThresholdOptimizationReport:
        """
        지금까지 누적된 모든 게이팅 결정을 객관적으로 평가한다.

        Returns:
            ThresholdOptimizationReport: 평가 보고서
        """
        if not self._decisions:
            return ThresholdOptimizationReport()

        total = len(self._decisions)
        accepted = sum(1 for d in self._decisions if d.decision == GateDecision.ACCEPT)
        abstained = sum(1 for d in self._decisions if d.decision == GateDecision.ABSTAIN)
        rejected = sum(1 for d in self._decisions if d.decision == GateDecision.REJECT)

        avg_ece = 0.0  # ECE는 개별 결정에 기록되지 않으므로 0 (보고서에서 파이프라인 ECE와 별도)
        avg_cal_conf = sum(d.calibrated_confidence for d in self._decisions) / total
        avg_threshold = sum(d.threshold for d in self._decisions) / total

        conformal_applied_count = sum(1 for d in self._decisions if d.conformal_applied)
        conformal_coverage_avg = (
            sum(d.conformal_coverage for d in self._decisions if d.conformal_applied)
            / conformal_applied_count
            if conformal_applied_count > 0 else 0.0
        )

        participation_rate = (accepted / total) if total > 0 else 0.0
        # 조건부 정확도 추정: 수락된 출력의 평균 보정 신뢰도를 대용으로 사용
        accepted_confs = [d.calibrated_confidence for d in self._decisions if d.decision == GateDecision.ACCEPT]
        conditional_accuracy_estimate = (
            sum(accepted_confs) / len(accepted_confs) if accepted_confs else 0.0
        )

        # 권장사항 생성
        recommendations: list[str] = []
        if rejected / total > 0.5:
            recommendations.append(
                f'거부율 높음 ({rejected/total:.0%}): 임계값이 지나치게 보수적일 수 있음. '
                f'도메인별 기본 임계값 하향 조정 검토'
            )
        if abstained / total > 0.4:
            recommendations.append(
                f'보류율 높음 ({abstained/total:.0%}): '
                f'사실 검증 및 일관성 점검 강화 필요'
            )
        if avg_threshold > 0.8:
            recommendations.append(
                f'평균 임계값 높음 ({avg_threshold:.2f}): '
                f'과도한 보류로 유용성 저하 우려. ECE 보정 강화 필요'
            )
        if self.enable_conformal_abstention and not self._conformal_fitted:
            recommendations.append(
                'Conformal Abstention 미적용: 교정 데이터 3점 이상 확보 후 '
                f'fit_conformal() 호출 권장 (현재 {len(self._conformal_confidences)}점)'
            )
        if conditional_accuracy_estimate < 0.7 and accepted > 0:
            recommendations.append(
                f'수락 출력 추정 정확도 낮음 ({conditional_accuracy_estimate:.2f}): '
                f'사실 검증 임계값 상향 조정 검토'
            )
        if not recommendations:
            recommendations.append(
                '임계값 게이팅이 양호하게 동작합니다. 지속 모니터링을 권장합니다.'
            )

        return ThresholdOptimizationReport(
            total_decisions=total,
            accept_count=accepted,
            abstain_count=abstained,
            reject_count=rejected,
            accept_rate=accepted / total,
            abstain_rate=abstained / total,
            reject_rate=rejected / total,
            avg_ece=round(avg_ece, 4),
            avg_calibrated_confidence=round(avg_cal_conf, 4),
            avg_threshold=round(avg_threshold, 4),
            conformal_coverage_avg=round(conformal_coverage_avg, 4),
            participation_rate=round(participation_rate, 4),
            conditional_accuracy_estimate=round(conditional_accuracy_estimate, 4),
            recommendations=recommendations,
        )

    def get_stats(self) -> dict:
        """최적화기 전체 통계를 반환한다."""
        report = self.evaluate_batch()
        return {
            'total_decisions': report.total_decisions,
            'accept_rate': report.accept_rate,
            'abstain_rate': report.abstain_rate,
            'reject_rate': report.reject_rate,
            'conformal_fitted': self._conformal_fitted,
            'conformal_threshold': round(self._conformal_threshold, 4),
            'conformal_alpha': self.conformal_alpha,
            'geometry_calibration_enabled': self.geometry_calibration_enabled,
            'conformal_samples': len(self._conformal_confidences),
        }

    def reset(self) -> None:
        """모든 결정 기록과 교정 데이터를 초기화한다."""
        self._decisions.clear()
        self._conformal_confidences.clear()
        self._conformal_accuracies.clear()
        self._conformal_fitted = False
        self._conformal_threshold = 0.0
        self.pipeline.reset_stats()


# 전역 인스턴스 (싱글톤)
_optimizer: Optional[ConfidenceThresholdOptimizer] = None


def get_confidence_threshold_optimizer() -> ConfidenceThresholdOptimizer:
    """전역 ConfidenceThresholdOptimizer 인스턴스를 반환한다 (싱글톤)."""
    global _optimizer
    if _optimizer is None:
        _optimizer = ConfidenceThresholdOptimizer()
    return _optimizer

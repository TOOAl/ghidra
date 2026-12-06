#!/usr/bin/env python3
"""온도 스케일링 신뢰도 보정 모듈 (Temperature Scaling Calibration).

Platt Scaling보다 단순하고 효과적인 신뢰도 보정 기법이다.
검색 결과 (On Calibration of Modern Neural Networks, Guo et al. 2017):
- Temperature Scaling: 단일 스칼라 파라미터 T, ECE 12.67%→0.96% (99.2% 개선)
- 정확도는 변경하지 않으면서 신뢰도만 보정 (argmax 순서 보존)
- NLL(음의 로그 가능도) 최소화로 T 학습

순수 Python 기반, 외부 라이브러리 미사용(NumPy 미사용), CPU 전용, KLUE 미사용.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CalibrationResult:
    """보정 결과."""

    original_confidence: float
    calibrated_confidence: float
    temperature: float
    method: str = 'temperature_scaling'


class TemperatureScalingCalibrator:
    """온도 스케일링 기반 신뢰도 보정기.

    P_calibrated = softmax(logits / T) 형태로 신뢰도를 보정한다.
    이진 분류의 경우 sigmoid(logit / T)로 단순화할 수 있다.

    Temperature Scaling의 특징:
    - 단일 스칼라 파라미터 T만 학습
    - 분류 결정(argmax 순서)은 변경하지 않음 (정확도 보존)
    - 과신(overconfidence) 완화에 효과적
    - NLL 최소화로 T를 검증 세트에서 학습
    """

    def __init__(self) -> None:
        self.temperature: float = 1.0  # T=1이면 보정 없음
        self._trained: bool = False
        self._nll_history: list[float] = []

    def _sigmoid(self, z: float) -> float:
        """수치 안정성을 고려한 시그모이드 함수."""
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        else:
            ez = math.exp(z)
            return ez / (1.0 + ez)

    def _nll_loss(
        self,
        logits: list[float],
        labels: list[int],
        temperature: float,
    ) -> float:
        """온도 스케일링 적용 후 NLL(음의 로그 가능도) 손실을 계산한다.

        이진 분류의 경우:
        P(y=1 | logit) = sigmoid(logit / T)
        NLL = -sum(y * log(p) + (1-y) * log(1-p))
        """
        total_loss = 0.0
        n = len(logits)
        if n == 0:
            return 0.0

        for logit, label in zip(logits, labels):
            scaled_logit = logit / temperature
            p = self._sigmoid(scaled_logit)
            p = max(1e-15, min(1.0 - 1e-15, p))  # 수치 안정성
            if label == 1:
                total_loss -= math.log(p)
            else:
                total_loss -= math.log(1.0 - p)

        return total_loss / n

    def train(
        self,
        logits: list[float],
        labels: list[int],
        learning_rate: float = 0.01,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
    ) -> None:
        """검증 세트에서 온도 파라미터 T를 학습한다.

        Args:
            logits: 모델의 원시 로그릿 (신뢰도 로그)
            labels: 정답 라벨 (0 또는 1)
            learning_rate: 학습률
            max_iterations: 최대 반복 횟수
            tolerance: 수렴 기준
        """
        n = len(logits)
        if n == 0:
            self._trained = True
            return

        # T 초기화 (1.0 = 보정 없음)
        self.temperature = 1.0
        self._nll_history = []

        # 그디언트降하법으로 T 학습
        # d(NLL)/d(T)를 수치 미분으로 근사
        for iteration in range(max_iterations):
            current_nll = self._nll_loss(logits, labels, self.temperature)
            self._nll_history.append(current_nll)

            # 수치 미분으로 그디언트 계산
            eps = 1e-5
            nll_plus = self._nll_loss(logits, labels, self.temperature + eps)
            nll_minus = self._nll_loss(logits, labels, max(self.temperature - eps, 0.001))
            gradient = (nll_plus - nll_minus) / (2 * eps)

            # T 업데이트 (T > 0 유지)
            new_temperature = self.temperature - learning_rate * gradient
            new_temperature = max(new_temperature, 0.001)  # T > 0 constraint

            # 수렴 확인
            if abs(new_temperature - self.temperature) < tolerance:
                self.temperature = new_temperature
                break

            self.temperature = new_temperature

        self._trained = True

    def calibrate(self, raw_confidence: float) -> float:
        """원시 신뢰도를 온도 스케일링으로 보정한다.

        이진 분류의 경우:
        P_calibrated = sigmoid(logit_raw / T)

        여기서 raw_confidence를 로그 odds로 변환하여 적용:
        logit = log(p / (1-p))
        """
        if not self._trained:
            return raw_confidence

        # raw_confidence (0~1)를 로그 odds로 변환
        p = max(1e-15, min(1.0 - 1e-15, raw_confidence))
        logit = math.log(p / (1.0 - p))

        # 온도 스케일링 적용
        scaled_logit = logit / self.temperature
        calibrated_p = self._sigmoid(scaled_logit)

        return calibrated_p

    def calibrate_batch(self, raw_confidences: list[float]) -> list[float]:
        """여러 신뢰도를 일괄 보정한다."""
        return [self.calibrate(c) for c in raw_confidences]

    def get_info(self) -> dict:
        """보정기 정보를 반환한다."""
        return {
            'method': 'temperature_scaling',
            'temperature': self.temperature,
            'trained': self._trained,
            'nll_history_length': len(self._nll_history),
            'final_nll': self._nll_history[-1] if self._nll_history else None,
        }


def calculate_ece(
    confidences: list[float],
    accuracies: list[float],
    num_bins: int = 10,
) -> float:
    """기대 보정 오차(ECE)를 계산한다.

    ECE = sum(|accuracy(bin) - confidence(bin)| * count(bin)) / total

    이 값이 낮을수록 신뢰도 점수가 실제 정확도를 잘 반영한다.
    """
    n = len(confidences)
    if n == 0:
        return 0.0

    bin_size = 1.0 / num_bins
    bin_conf_sum: dict[int, float] = {}
    bin_acc_sum: dict[int, float] = {}
    bin_count: dict[int, int] = {}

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


class MultiClassTemperatureScalingCalibrator:
    """다중 클래스 온도 스케일링 기반 신뢰도 보정기.

    관계 추출과 같은 다중 클래스 과제에 적합.
    softmax(logits / T) 형태로 신뢰도를 보정한다.

    특징:
    - 단일 스칼라 파라미터 T만 학습 (모든 클래스 공유)
    - 분류 결정(argmax 순서)은 변경하지 않음 (정확도 보존)
    - NLL 최소화로 T를 검증 세트에서 학습
    """

    def __init__(self, num_classes: int = 2) -> None:
        self.num_classes: int = num_classes
        self.temperature: float = 1.0
        self._trained: bool = False
        self._nll_history: list[float] = []

    def _softmax(self, logits: list[float], temperature: float) -> list[float]:
        """온도 스케일링이 적용된 소프트맥스를 계산한다."""
        scaled = [logit / temperature for logit in logits]
        # 수치 안정성을 위해 최대값 빼기
        max_logit = max(scaled) if scaled else 0.0
        exp_logits = [math.exp(logit - max_logit) for logit in scaled]
        sum_exp = sum(exp_logits)
        if sum_exp == 0:
            return [1.0 / len(logits)] * len(logits)
        return [exp / sum_exp for exp in exp_logits]

    def _nll_loss(
        self,
        logits_list: list[list[float]],
        labels: list[int],
        temperature: float,
    ) -> float:
        """다중 클래스 NLL 손실을 계산한다."""
        total_loss = 0.0
        n = len(logits_list)
        if n == 0:
            return 0.0

        for logits, label in zip(logits_list, labels):
            probs = self._softmax(logits, temperature)
            # 라벨이 범위를 벗어나면 0으로 클램핑
            label_idx = max(0, min(label, len(probs) - 1))
            p = max(1e-15, min(1.0 - 1e-15, probs[label_idx]))
            total_loss -= math.log(p)

        return total_loss / n

    def train(
        self,
        logits_list: list[list[float]],
        labels: list[int],
        learning_rate: float = 0.01,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
    ) -> None:
        """검증 세트에서 온도 파라미터 T를 학습한다.

        Args:
            logits_list: 각 샘플의 클래스별 로그릿 리스트
            labels: 정답 라벨 (클래스 인덱스)
            learning_rate: 학습률
            max_iterations: 최대 반복 횟수
            tolerance: 수렴 기준
        """
        n = len(logits_list)
        if n == 0:
            self._trained = True
            return

        self.temperature = 1.0
        self._nll_history = []

        for iteration in range(max_iterations):
            current_nll = self._nll_loss(logits_list, labels, self.temperature)
            self._nll_history.append(current_nll)

            eps = 1e-5
            nll_plus = self._nll_loss(
                logits_list, labels, self.temperature + eps
            )
            nll_minus = self._nll_loss(
                logits_list, labels, max(self.temperature - eps, 0.001)
            )
            gradient = (nll_plus - nll_minus) / (2 * eps)

            new_temperature = self.temperature - learning_rate * gradient
            new_temperature = max(new_temperature, 0.001)

            if abs(new_temperature - self.temperature) < tolerance:
                self.temperature = new_temperature
                break

            self.temperature = new_temperature

        self._trained = True

    def calibrate(
        self,
        logits: list[float],
    ) -> list[float]:
        """원시 로그릿을 온도 스케일링으로 보정한다.

        Args:
            logits: 클래스별 원시 로그릿

        Returns:
            list[float]: 보정된 클래스별 확률 (합계=1.0)
        """
        if not self._trained:
            # 학습되지 않으면 소프트맥스만 적용 (T=1.0)
            return self._softmax(logits, 1.0)

        return self._softmax(logits, self.temperature)

    def calibrate_confidence(
        self,
        logits: list[float],
        predicted_class: int,
    ) -> float:
        """예측 클래스에 대한 보정된 신뢰도를 반환한다.

        Args:
            logits: 클래스별 원시 로그릿
            predicted_class: 예측된 클래스 인덱스

        Returns:
            float: 보정된 신뢰도 (0~1)
        """
        probs = self.calibrate(logits)
        class_idx = max(0, min(predicted_class, len(probs) - 1))
        return probs[class_idx]

    def calibrate_batch(
        self,
        logits_list: list[list[float]],
    ) -> list[list[float]]:
        """여러 로그릿 세트를 일괄 보정한다."""
        return [self.calibrate(logits) for logits in logits_list]

    def get_info(self) -> dict:
        """보정기 정보를 반환한다."""
        return {
            'method': 'temperature_scaling_multiclass',
            'num_classes': self.num_classes,
            'temperature': self.temperature,
            'trained': self._trained,
            'nll_history_length': len(self._nll_history),
            'final_nll': self._nll_history[-1] if self._nll_history else None,
        }


def calculate_ece_multiclass(
    confidences: list[float],
    accuracies: list[float],
    num_bins: int = 10,
) -> float:
    """다중 클래스 기대 보정 오차(ECE)를 계산한다.

    단일 클래스 ECE와 동일한 공식을 사용하되,
    confidences는 예측 클래스의 최대 확률, accuracies는 0/1 정답 여부를 사용한다.

    Args:
        confidences: 예측 클래스의 신뢰도 (0~1)
        accuracies: 정답 여부 (0 또는 1)
        num_bins: 빈 개수

    Returns:
        float: ECE 값 (0에 가까울수록 잘 보정됨)
    """
    return calculate_ece(confidences, accuracies, num_bins)


# 전역 보정기 인스턴스 (싱글톤)
_calibrator: Optional[TemperatureScalingCalibrator] = None
_multiclass_calibrator: Optional[MultiClassTemperatureScalingCalibrator] = None
_calibrator_lock = __import__("threading").Lock()


def get_temperature_scaling_calibrator() -> TemperatureScalingCalibrator:
    """전역 TemperatureScalingCalibrator 인스턴스를 반환한다 (싱글톤)."""
    global _calibrator
    with _calibrator_lock:
        if _calibrator is None:
            _calibrator = TemperatureScalingCalibrator()
        return _calibrator


def reset_temperature_scaling_calibrator() -> None:
    """전역 보정기를 재설정한다 (테스트용)."""
    global _calibrator
    with _calibrator_lock:
        _calibrator = None


def get_multiclass_temperature_scaling_calibrator(
    num_classes: int = 2,
) -> MultiClassTemperatureScalingCalibrator:
    """전역 MultiClassTemperatureScalingCalibrator 인스턴스를 반환한다 (싱글톤).

    Args:
        num_classes: 클래스 수

    Returns:
        MultiClassTemperatureScalingCalibrator: 다중 클래스 보정기
    """
    global _multiclass_calibrator
    with _calibrator_lock:
        if _multiclass_calibrator is None or _multiclass_calibrator.num_classes != num_classes:
            _multiclass_calibrator = MultiClassTemperatureScalingCalibrator(
                num_classes=num_classes
            )
        return _multiclass_calibrator


def reset_multiclass_temperature_scaling_calibrator() -> None:
    """전역 다중 클래스 보정기를 재설정한다 (테스트용)."""
    global _multiclass_calibrator
    with _calibrator_lock:
        _multiclass_calibrator = None

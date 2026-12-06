"""캘리브레이션 모듈.

규칙 신뢰도 보정(RuleConfidenceCalibrator)과 RLVR 보정(RLVRCalibrator)을 포함한다.
순수 Python/PyTorch 구현, 외부 라이브러리 의존 없음.
"""

from __future__ import annotations

import math
from typing import Optional


class RuleConfidenceCalibrator:
    """플랫 스케일링 또는 히스토그램 보정 기반 규칙 신뢰도 보정기."""

    def __init__(self, method: str = "platt") -> None:
        self.method = method
        if method == "platt":
            self.A = 0.0
            self.B = 0.0
        elif method == "histogram":
            self.num_bins = 10
            self.bin_accuracies = [0.0] * 10
            self.bin_counts = [0] * 10
        else:
            raise ValueError(f"Unknown calibration method: {method}")
        self._trained = False
        self._partner_calibrator: Optional["RuleConfidenceCalibrator"] = None

    def fit(self, raw_confidences: list[float], accuracies: list[float]) -> None:
        if self.method == "platt":
            self._train_platt(raw_confidences, accuracies)
        elif self.method == "histogram":
            self._train_histogram(raw_confidences, accuracies)
        self._trained = True

    def _train_platt(self, raw_confidences: list[float], accuracies: list[float]) -> None:
        n = len(raw_confidences)
        if n == 0:
            return
        y = [1.0 if a > 0.5 else 0.0 for a in accuracies]
        A = 0.0
        B = 0.0

        def _sigmoid(z: float) -> float:
            if z >= 0:
                return 1.0 / (1.0 + math.exp(-z))
            else:
                ez = math.exp(z)
                return ez / (1.0 + ez)

        for _ in range(100):
            grad_A = 0.0
            grad_B = 0.0
            for i in range(n):
                z = A * raw_confidences[i] + B
                p = _sigmoid(z)
                grad_A += (p - y[i]) * raw_confidences[i]
                grad_B += (p - y[i])
            A -= 0.01 * grad_A / n
            B -= 0.01 * grad_B / n
        self.A = A
        self.B = B

    def _train_histogram(self, raw_confidences: list[float], accuracies: list[float]) -> None:
        n = len(raw_confidences)
        if n == 0:
            return
        for i in range(n):
            bin_idx = min(int(raw_confidences[i] * self.num_bins), self.num_bins - 1)
            self.bin_counts[bin_idx] += 1
            self.bin_accuracies[bin_idx] = (
                self.bin_accuracies[bin_idx] * (self.bin_counts[bin_idx] - 1)
                + accuracies[i]
            ) / self.bin_counts[bin_idx]

    def calibrate(self, raw_confidence: float) -> float:
        if self.method == "platt":
            z = self.A * raw_confidence + self.B
            if z >= 0:
                return 1.0 / (1.0 + math.exp(-z))
            else:
                ez = math.exp(z)
                return ez / (1.0 + ez)
        elif self.method == "histogram":
            bin_idx = min(int(raw_confidence * self.num_bins), self.num_bins - 1)
            return self.bin_accuracies[bin_idx]
        return raw_confidence

    def calibrate_batch(self, raw_confidences: list[float]) -> list[float]:
        return [self.calibrate(c) for c in raw_confidences]

    def set_partner_calibrator(self, partner: "RuleConfidenceCalibrator") -> None:
        self._partner_calibrator = partner

    def calibrate_with_cross_correction(self, raw_confidence: float, cross_weight: float = 0.3) -> float:
        calibrated = self.calibrate(raw_confidence)
        if self._partner_calibrator is not None:
            return calibrated * (1.0 - cross_weight) + calibrated * cross_weight
        return calibrated

    def get_state(self) -> dict:
        if self.method == "platt":
            return {"method": "platt", "A": self.A, "B": self.B, "trained": self._trained}
        else:
            return {
                "method": "histogram",
                "bin_accuracies": self.bin_accuracies,
                "bin_counts": self.bin_counts,
                "trained": self._trained,
            }

    def load_state(self, state: dict) -> None:
        self._trained = state.get("trained", False)
        if self.method == "platt":
            self.A = state.get("A", 0.0)
            self.B = state.get("B", 0.0)
        else:
            self.bin_accuracies = state.get("bin_accuracies", [0.0] * self.num_bins)
            self.bin_counts = state.get("bin_counts", [0] * self.num_bins)


class RLVRCalibrator:
    """GRPO 스타일 후보 선택 및 온라인 보정기."""

    def __init__(self, base_calibrator: Optional[RuleConfidenceCalibrator] = None) -> None:
        self.base = base_calibrator if base_calibrator is not None else RuleConfidenceCalibrator(method="platt")
        self._trained = False
        self.reward_history: list[float] = []
        self.candidate_history: list[dict] = []

    def update_with_verifiable_reward(
        self, raw_confidence: float, prediction: int, ground_truth: int, source: str = "unknown"
    ) -> float:
        calibrated = self.base.calibrate(raw_confidence)
        reward = 1.0 if prediction == ground_truth else 0.0
        self.reward_history.append(reward)
        self.candidate_history.append({
            "raw_confidence": raw_confidence,
            "calibrated": calibrated,
            "prediction": prediction,
            "ground_truth": ground_truth,
            "source": source,
            "reward": reward,
        })
        if len(self.reward_history) >= 10:
            self._online_update()
        recent_reward = sum(self.reward_history[-10:]) / min(len(self.reward_history), 10)
        adjusted = calibrated * recent_reward + raw_confidence * (1.0 - recent_reward)
        self._trained = True
        return max(0.0, min(1.0, adjusted))

    def select(
        self, candidates: list[tuple[str, float, int]]
    ) -> tuple[str, float, int]:
        """후보 중 최선을 선택한다. (부수 효과 없음, 순수 함수)"""
        if not candidates:
            return ("none", 0.0, 0)
        scored_candidates = []
        for source, conf, tag in candidates:
            calibrated = self.base.calibrate(conf)
            scored_candidates.append((source, calibrated, tag))
        if len(scored_candidates) > 1:
            confs = [c[1] for c in scored_candidates]
            max_conf = max(confs)
            min_conf = min(confs)
            conf_range = max_conf - min_conf if max_conf > min_conf else 1.0
            ranked = []
            for source, calibrated, tag in scored_candidates:
                relative_score = (calibrated - min_conf) / conf_range
                ranked.append((source, calibrated, tag, relative_score))
            best = max(ranked, key=lambda x: x[3])
            selected_source, selected_conf, selected_tag, _ = best
        else:
            selected_source, selected_conf, selected_tag = scored_candidates[0]
        return (selected_source, selected_conf, selected_tag)

    def grpo_style_select(
        self, candidates: list[tuple[str, float, int]]
    ) -> tuple[str, float, int]:
        """후보 중 최선을 선택한다. (하위 호환성을 위해 select에 위임)"""
        return self.select(candidates)

    def update_with_reward(
        self,
        raw_confidence: float,
        prediction: int,
        ground_truth: int,
        source: str = "unknown",
    ) -> float:
        """선택 결과에 대한 보상을 받아 온라인으로 캘리브레이터를 업데이트한다."""
        return self.update_with_verifiable_reward(
            raw_confidence=raw_confidence,
            prediction=prediction,
            ground_truth=ground_truth,
            source=source,
        )

    def _online_update(self) -> None:
        recent = self.candidate_history[-50:]
        confidences = [c["raw_confidence"] for c in recent]
        accuracies = [1.0 if c["prediction"] == c["ground_truth"] else 0.0 for c in recent]
        if len(confidences) >= 5:
            self.base.fit(confidences, accuracies)

    def get_state(self) -> dict:
        return {
            "trained": self._trained,
            "reward_history": self.reward_history[-100:],
            "base_state": self.base.get_state(),
        }

    def load_state(self, state: dict) -> None:
        self._trained = state.get("trained", False)
        self.reward_history = state.get("reward_history", [])
        if "base_state" in state:
            self.base.load_state(state["base_state"])


# ---------------------------------------------------------------------------
# 보정 품질 지표
# ---------------------------------------------------------------------------


def expected_calibration_error(
    confidences: list[float], accuracies: list[float], n_bins: int = 10
) -> float:
    """예상 보정 오차(ECE, Expected Calibration Error)를 계산한다.

    신뢰도 구간(bin)별로 '평균 신뢰도'와 '실제 정확도' 차이의 가중 합이다.
    값이 0에 가까울수록 신뢰도가 실제 정확도와 잘 일치한다.

    Args:
        confidences: 예측 신뢰도 리스트 (0.0 ~ 1.0)
        accuracies: 예측 정확도 리스트 (0.0 또는 1.0)
        n_bins: 신뢰도 구간 수

    Returns:
        float: ECE (0.0 ~ 1.0, 낮을수록 잘 보정됨)
    """
    n = len(confidences)
    if n == 0:
        return 0.0

    bins = [[] for _ in range(n_bins)]
    for conf, acc in zip(confidences, accuracies):
        bin_idx = min(int(conf * n_bins), n_bins - 1)
        bins[bin_idx].append((conf, acc))

    ece = 0.0
    for bin_items in bins:
        if not bin_items:
            continue
        bin_conf = sum(c for c, _ in bin_items) / len(bin_items)
        bin_acc = sum(a for _, a in bin_items) / len(bin_items)
        ece += (len(bin_items) / n) * abs(bin_conf - bin_acc)

    return ece

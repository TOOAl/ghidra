"""
숫자 기반 스파이킹 뉴럴 네트워크 (Numeric Spiking Neural Network)

전기 신호가 아닌 순수 숫자로 스파이크를 표현합니다.
우리 프로젝트의 두뇌 모델에 선택적으로 적용할 수 있습니다.

표현 방식:
1. 이진 스파이크 트레인: [0, 1, 0, 1, 0] (시간 단계별 발화 여부)
2. 레이트 코딩: 0.4 (발화 비율)
3. 레이턴시 코딩: 2 (첫 발화까지의 타임스텝)
4. LIF 뉴런: 막전위 누적 → 임계치 도달 시 스파이크

실행 방법:
    python numeric_snn.py
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class SNNConfig:
    """SNN 설정."""
    time_steps: int = 10  # 시뮬레이션 타임스텝 수
    threshold: float = 1.0  # LIF 뉴런 발화 임계치
    tau: float = 0.5  # 막전위 감쇠 상수 (0~1, 작을수록 빠르게 소멸)
    reset_mode: str = "subtract"  # "subtract" 또는 "zero"
    coding_scheme: str = "binary"  # "binary", "rate", "latency", "lif"


@dataclass
class SNNResult:
    """SNN 변환 결과."""
    spike_train: list  # [batch, time_steps, features] 또는 [time_steps, features]
    coding_scheme: str
    firing_rate: float
    avg_latency: float
    total_spikes: int
    energy_score: float  # 스파이크 수 기반 에너지 점수 (낮을수록 효율적)


# ---------------------------------------------------------------------------
# 인코더: 일반 값을 스파이크로 인코딩
# ---------------------------------------------------------------------------


class SpikeEncoder:
    """
    일반 수치 값을 스파이크 트레인으로 인코딩합니다.
    """

    def __init__(self, config: Optional[SNNConfig] = None) -> None:
        self.config = config or SNNConfig()

    def encode_binary(
        self,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """
        이진 스파이크 트레인 인코딩.

        각 값에 대해 time_steps 동안 Bernoulli 확률로 스파이크 발생.
        값이 클수록 스파이크 확률 높음.

        Args:
            values: [batch, features] 입력 값 (0~1 정규화 권장)

        Returns:
            [batch, time_steps, features] 스파이크 트레인 (0 또는 1)
        """
        batch, features = values.shape
        device = values.device

        # 값을 확률로 사용 (0~1 클램프)
        probs = torch.clamp(values, 0.0, 1.0).unsqueeze(1)  # [batch, 1, features]
        probs = probs.expand(-1, self.config.time_steps, -1)  # [batch, T, features]

        # Bernoulli 샘플링
        spikes = torch.bernoulli(probs).to(torch.int8)

        return spikes

    def encode_rate(
        self,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """
        레이트 코딩 인코딩.

        값의 크기에 비례하는 스파이크 수를 time_steps 내에 분배.
        예: 값이 0.8이면 10타임스텝 중 약 8개에 스파이크.

        Returns:
            [batch, time_steps, features] 스파이크 트레인
        """
        batch, features = values.shape
        device = values.device

        probs = torch.clamp(values, 0.0, 1.0).unsqueeze(1)
        probs = probs.expand(-1, self.config.time_steps, -1)

        # 결정적 인코딩: 상위 k개 타임스텝에 스파이크
        k = torch.round(probs * self.config.time_steps).long()  # [batch, T, features]

        spikes = torch.zeros_like(probs, dtype=torch.int8)
        for t in range(self.config.time_steps):
            mask = (torch.arange(self.config.time_steps, device=device).unsqueeze(0).unsqueeze(-1) < k)
            spikes[:, t, :] = mask[:, t, :].to(torch.int8)

        return spikes

    def encode_latency(
        self,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """
        레이턴시 코딩 인코딩.

        값이 클수록 빠른 타임스텝에 첫 스파이크 발생.
        한 뉴런당 하나의 스파이크만 발생.

        Returns:
            [batch, time_steps, features] 스파이크 트레인
        """
        batch, features = values.shape
        device = values.device

        # 값이 클수록 작은 타임스텝 인덱스 (빠른 발화)
        # latency = round((1 - value) * (time_steps - 1))
        latency = torch.round((1.0 - torch.clamp(values, 0.0, 1.0)) * (self.config.time_steps - 1)).long()
        latency = latency.clamp(0, self.config.time_steps - 1)  # [batch, features]

        spikes = torch.zeros(batch, self.config.time_steps, features, dtype=torch.int8, device=device)

        for b in range(batch):
            for f in range(features):
                t = latency[b, f].item()
                spikes[b, t, f] = 1

        return spikes

    def encode_lif(
        self,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """
        LIF (Leaky Integrate-and-Fire) 뉴런 모델 인코딩.

        입력 값을 연속적으로 누적하고, 임계치를 넘으면 스파이크 발생 후 리셋.
        막전위 소멸(tau) 고려.

        Returns:
            [batch, time_steps, features] 스파이크 트레인
        """
        batch, features = values.shape
        device = values.device
        T = self.config.time_steps

        spikes = torch.zeros(batch, T, features, dtype=torch.int8, device=device)
        membrane = torch.zeros(batch, features, device=device)

        inputs = torch.clamp(values, 0.0, 1.0)  # [batch, features]

        for t in range(T):
            # 막전위 업데이트: leaky 통합
            membrane = membrane * self.config.tau + inputs  # 감쇄 + 입력

            # 발화 확인
            fired = membrane >= self.config.threshold  # [batch, features]

            spikes[:, t, :] = fired.to(torch.int8)

            # 리셋
            if self.config.reset_mode == "subtract":
                membrane = membrane - fired.float() * self.config.threshold
            else:  # "zero"
                membrane = torch.where(fired, torch.zeros_like(membrane), membrane)

        return spikes


# ---------------------------------------------------------------------------
# 디코더: 스파이크를 일반 값으로 복원
# ---------------------------------------------------------------------------


class SpikeDecoder:
    """
    스파이크 트레인을 일반 수치 값으로 디코딩합니다.
    """

    def __init__(self, config: Optional[SNNConfig] = None) -> None:
        self.config = config or SNNConfig()

    def decode_rate(
        self,
        spike_train: torch.Tensor,
    ) -> torch.Tensor:
        """
        스파이크 비율로 값 복원.

        Args:
            spike_train: [batch, time_steps, features]

        Returns:
            [batch, features] 복원된 값 (0~1)
        """
        return spike_train.float().mean(dim=1)

    def decode_latency(
        self,
        spike_train: torch.Tensor,
    ) -> torch.Tensor:
        """
        첫 스파이크까지의 시간으로 값 복원.

        빠른 발화 = 높은 값.

        Returns:
            [batch, features] 복원된 값 (0~1)
        """
        batch, T, features = spike_train.shape
        device = spike_train.device

        # 첫 스파이크 인덱스 찾기
        first_spike = torch.full((batch, features), T - 1, dtype=torch.float, device=device)

        for t in range(T):
            has_spike = spike_train[:, t, :] == 1
            not_yet = first_spike == (T - 1)
            first_spike = torch.where(has_spike & not_yet, torch.tensor(float(t), device=device), first_spike)

        # latency가 작을수록 값이 큼
        values = 1.0 - (first_spike / max(T - 1, 1))
        return values.clamp(0.0, 1.0)

    def decode_sum(
        self,
        spike_train: torch.Tensor,
    ) -> torch.Tensor:
        """
        전체 스파이크 수로 값 복원 (간단한 합계).

        Returns:
            [batch, features] 복원된 값
        """
        return spike_train.float().sum(dim=1) / self.config.time_steps


# ---------------------------------------------------------------------------
# 에너지 효율 계산
# ---------------------------------------------------------------------------


def compute_energy_score(
    spike_train: torch.Tensor,
) -> float:
    """
    스파이크 기반 에너지 효율 점수 계산.

    스파이크가 적을수록 에너지 효율이 높음 (점수 낮음).
    실제 neuromorphic 칩에서는 스파이크 발생 시에만 전력 소모.

    Returns:
        에너지 점수 (0~1, 낮을수록 효율적)
    """
    total_elements = spike_train.numel()
    total_spikes = (spike_train == 1).sum().item()
    return total_spikes / total_elements if total_elements > 0 else 0.0


# ---------------------------------------------------------------------------
# 메인 실험
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("⚡ 숫자 기반 스파이킹 뉴럴 네트워크 (Numeric SNN)")
    print("=" * 70)
    print("전기 신호가 아닌 순수 숫자로 스파이크를 표현합니다.")
    print()

    # 테스트 데이터 (0~1 정규화된 값)
    test_values = torch.tensor([
        [0.1, 0.5, 0.9],
        [0.3, 0.7, 0.2],
    ])
    print(f"입력 값:\n{test_values}\n")

    config = SNNConfig(time_steps=10, threshold=1.0, tau=0.5)
    encoder = SpikeEncoder(config)
    decoder = SpikeDecoder(config)

    # 1. 이진 스파이크 트레인
    print("-" * 70)
    print("[1] 이진 스파이크 트레인 (Binary Spike Train)")
    print("-" * 70)
    spikes_bin = encoder.encode_binary(test_values)
    print(f"  shape: {spikes_bin.shape}")
    print(f"  첫 번째 샘플 첫 번째 피처:\n{spikes_bin[0, :, 0]}")
    rate = decoder.decode_rate(spikes_bin)
    print(f"  디코딩된 값: {rate[0]}")
    energy = compute_energy_score(spikes_bin)
    print(f"  에너지 점수: {energy:.4f} (낮을수록 효율적)")

    # 2. 레이트 코딩
    print("\n[2] 레이트 코딩 (Rate Coding)")
    print("-" * 70)
    spikes_rate = encoder.encode_rate(test_values)
    print(f"  shape: {spikes_rate.shape}")
    print(f"  첫 번째 샘플 첫 번째 피처:\n{spikes_rate[0, :, 0]}")
    rate_decoded = decoder.decode_rate(spikes_rate)
    print(f"  디코딩된 값: {rate_decoded[0]}")
    energy = compute_energy_score(spikes_rate)
    print(f"  에너지 점수: {energy:.4f}")

    # 3. 레이턴시 코딩
    print("\n[3] 레이턴시 코딩 (Latency Coding)")
    print("-" * 70)
    spikes_lat = encoder.encode_latency(test_values)
    print(f"  shape: {spikes_lat.shape}")
    print(f"  첫 번째 샘플 첫 번째 피처:\n{spikes_lat[0, :, 0]}")
    lat_decoded = decoder.decode_latency(spikes_lat)
    print(f"  디코딩된 값: {lat_decoded[0]}")
    energy = compute_energy_score(spikes_lat)
    print(f"  에너지 점수: {energy:.4f}")

    # 4. LIF 뉴런
    print("\n[4] LIF 뉴런 (Leaky Integrate-and-Fire)")
    print("-" * 70)
    spikes_lif = encoder.encode_lif(test_values)
    print(f"  shape: {spikes_lif.shape}")
    print(f"  첫 번째 샘플 첫 번째 피처:\n{spikes_lif[0, :, 0]}")
    lif_decoded = decoder.decode_sum(spikes_lif)
    print(f"  디코딩된 값 (합계/타임스텝): {lif_decoded[0]}")
    energy = compute_energy_score(spikes_lif)
    print(f"  에너지 점수: {energy:.4f}")

    # 요약 비교
    print("\n" + "=" * 70)
    print("📊 인코딩 방식 비교")
    print("=" * 70)
    methods = [
        ("이진 스파이크 트레인", spikes_bin, decoder.decode_rate(spikes_bin)),
        ("레이트 코딩", spikes_rate, decoder.decode_rate(spikes_rate)),
        ("레이턴시 코딩", spikes_lat, decoder.decode_latency(spikes_lat)),
        ("LIF 뉴런", spikes_lif, decoder.decode_sum(spikes_lif)),
    ]

    for name, spikes, decoded in methods:
        energy = compute_energy_score(spikes)
        print(f"\n  {name}:")
        print(f"    에너지 점수: {energy:.4f}")
        print(f"    원본 값: {test_values[0].tolist()}")
        print(f"    복원 값: {decoded[0].tolist()}")

    print("\n" + "=" * 70)
    print("⚡ 숫자 기반 SNN 실험 완료!")
    print("=" * 70)
    print()
    print("💡 우리 프로젝트에 적용할 수 있는 점:")
    print("  1. 스파이크를 [0, 1] 숫자 행렬로 표현 가능")
    print("  2. 에너지 효율적: 스파이크가 적을수록 계산 적음")
    print("  3. 시간 정보 보존: 타임스텝별로 어떤 뉴런이 발화했는지 기록")
    print("  4. CPU 친화적: 연산이 단순 덧셈/비교만 필요")


if __name__ == "__main__":
    main()

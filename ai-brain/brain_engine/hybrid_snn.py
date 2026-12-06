"""
이진 스파이크 + LIF 하이브리드 스파이킹 뉴럴 네트워크 (Hybrid SNN)

이진 스파이크 트레인의 확률적 발화와 LIF 뉴런의 막전위 누적을 결합합니다.

구조:
입력 → 이진 스파이크 인코더 → LIF 뉴런 (막전위 누적 + 임계치 발화) → 출력 스파이크

핵심 특징:
1. 이진 스파이크: 각 타임스텝마다 입력 값에 비례한 확률로 스파이크 발생
2. LIF 누적: 입력 스파이크를 막전위에 누적, 감쇠(tau) 적용
3. 임계치 발화: 막전위가 임계치를 넘으면 출력 스파이크 발생, 리셋
4. 에너지 효율: 출력 스파이크가 적을수록 계산 적음

실행 방법:
    python hybrid_snn.py
"""

from __future__ import annotations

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
class HybridSNNConfig:
    """하이브리드 SNN 설정."""
    time_steps: int = 10          # 시뮬레이션 타임스텝 수
    threshold: float = 1.0        # LIF 발화 임계치
    tau: float = 0.5              # 막전위 감쇠 상수 (0~1)
    reset_mode: str = "subtract"  # "subtract" 또는 "zero"
    binary_prob_scale: float = 1.0  # 이진 스파이크 발생 확률 배율
    preserve_subthreshold: bool = False  # 임계치 미만 막전위 보존 여부


@dataclass
class HybridSNNResult:
    """하이브리드 SNN 결과."""
    input_spikes: torch.Tensor      # [batch, time_steps, features]
    output_spikes: torch.Tensor     # [batch, time_steps, features]
    membrane_trace: torch.Tensor    # [batch, time_steps, features]
    firing_rate_input: float
    firing_rate_output: float
    compression_ratio: float        # 입력 대비 출력 스파이크 비율
    energy_score: float             # 출력 스파이크 비율 (낮을수록 효율적)


# ---------------------------------------------------------------------------
# 하이브리드 SNN 레이어
# ---------------------------------------------------------------------------


class HybridSNNLayer(nn.Module):
    """
    이진 스파이크 입력 + LIF 막전위 누적 하이브리드 레이어.
    
    순수 숫자로 구현된 SNN 레이어로, GPU 없이 CPU에서도 효율적으로 동작합니다.
    """

    def __init__(self, config: Optional[HybridSNNConfig] = None) -> None:
        super().__init__()
        self.config = config or HybridSNNConfig()

    def forward(
        self,
        input_values: torch.Tensor,
    ) -> HybridSNNResult:
        """
        Args:
            input_values: [batch, features] 입력 값 (0~1 정규화 권장)

        Returns:
            HybridSNNResult
        """
        batch, features = input_values.shape
        T = self.config.time_steps
        device = input_values.device

        # 1단계: 이진 스파이크 트레인 인코딩
        # 각 타임스텝마다 입력 값에 비례한 확률로 스파이크 발생
        probs = torch.clamp(input_values, 0.0, 1.0).unsqueeze(1)  # [batch, 1, features]
        probs = probs.expand(-1, T, -1) * self.config.binary_prob_scale
        probs = probs.clamp(0.0, 1.0)

        input_spikes = torch.bernoulli(probs).to(torch.float32)  # [batch, T, features]

        # 2단계: LIF 막전위 누적
        membrane = torch.zeros(batch, features, device=device)
        output_spikes = torch.zeros(batch, T, features, device=device)
        membrane_trace = torch.zeros(batch, T, features, device=device)

        for t in range(T):
            # 입력 스파이크를 막전위에 누적 (감쇠 적용)
            membrane = membrane * self.config.tau + input_spikes[:, t, :]

            # 발화 확인
            fired = membrane >= self.config.threshold  # [batch, features]

            # 출력 스파이크 기록
            output_spikes[:, t, :] = fired.to(torch.float32)

            # 막전위 기록 (발화 전 또는 후)
            membrane_trace[:, t, :] = membrane

            # 리셋
            if self.config.reset_mode == "subtract":
                membrane = membrane - fired.to(torch.float32) * self.config.threshold
            else:  # "zero"
                membrane = torch.where(
                    fired,
                    torch.zeros_like(membrane),
                    membrane,
                )

            # 임계치 미만 막전위 보존 옵션 (리셋하지 않고 계속 누적)
            if self.config.preserve_subthreshold:
                pass  # 이미 구현된 대로 동작

        # 통계 계산
        input_total = input_spikes.numel()
        input_spike_count = (input_spikes > 0).sum().item()
        output_total = output_spikes.numel()
        output_spike_count = (output_spikes > 0).sum().item()

        firing_rate_input = input_spike_count / input_total if input_total > 0 else 0.0
        firing_rate_output = output_spike_count / output_total if output_total > 0 else 0.0
        compression_ratio = (
            input_spike_count / output_spike_count if output_spike_count > 0 else float('inf')
        )
        energy_score = firing_rate_output  # 출력 스파이크 비율

        return HybridSNNResult(
            input_spikes=input_spikes,
            output_spikes=output_spikes,
            membrane_trace=membrane_trace,
            firing_rate_input=firing_rate_input,
            firing_rate_output=firing_rate_output,
            compression_ratio=compression_ratio,
            energy_score=energy_score,
        )


# ---------------------------------------------------------------------------
# 하이브리드 SNN 인코더 (독립 실행용)
# ---------------------------------------------------------------------------


class HybridSNNEncoder:
    """
    독립 실행용 하이브리드 SNN 인코더.
    모델 없이도 숫자 기반 스파이크 변환을 테스트할 수 있습니다.
    """

    def __init__(self, config: Optional[HybridSNNConfig] = None) -> None:
        self.config = config or HybridSNNConfig()
        self.layer = HybridSNNLayer(config)

    def encode(
        self,
        values: torch.Tensor,
    ) -> HybridSNNResult:
        """값을 하이브리드 스파이크 트레인으로 인코딩합니다."""
        return self.layer(values)

    def decode_rate(
        self,
        output_spikes: torch.Tensor,
    ) -> torch.Tensor:
        """출력 스파이크 비율로 값 복원."""
        return output_spikes.float().mean(dim=1)

    def decode_first_spike_time(
        self,
        output_spikes: torch.Tensor,
    ) -> torch.Tensor:
        """첫 출력 스파이크까지의 시간 복원."""
        batch, T, features = output_spikes.shape
        device = output_spikes.device
        first_time = torch.full((batch, features), float(T), device=device)

        for t in range(T):
            fired = output_spikes[:, t, :] > 0
            not_yet = first_time == float(T)
            first_time = torch.where(fired & not_yet, torch.tensor(float(t), device=device), first_time)

        # 발화하지 않은 경우는 T로 유지
        return first_time


# ---------------------------------------------------------------------------
# 메인 실험
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("⚡ 이진 스파이크 + LIF 하이브리드 SNN 실험")
    print("=" * 70)
    print("이진 스파이크 트레인의 확률적 발화 + LIF 막전위 누적 결합")
    print()

    # 테스트 데이터 (0~1 정규화된 값)
    test_values = torch.tensor([
        [0.1, 0.3, 0.5, 0.7, 0.9],
        [0.2, 0.4, 0.6, 0.8, 1.0],
    ])
    print(f"입력 값 (2 샘플 × 5 피처):\n{test_values}\n")

    # 여러 설정으로 실험
    configs = [
        HybridSNNConfig(time_steps=10, threshold=1.0, tau=0.5, reset_mode="subtract"),
        HybridSNNConfig(time_steps=10, threshold=1.5, tau=0.5, reset_mode="subtract"),
        HybridSNNConfig(time_steps=10, threshold=1.0, tau=0.3, reset_mode="subtract"),
        HybridSNNConfig(time_steps=10, threshold=1.0, tau=0.7, reset_mode="subtract"),
        HybridSNNConfig(time_steps=10, threshold=1.0, tau=0.5, reset_mode="zero"),
    ]

    config_names = [
        "기본 (th=1.0, tau=0.5, subtract)",
        "높은 임계치 (th=1.5, tau=0.5, subtract)",
        "빠른 감쇠 (th=1.0, tau=0.3, subtract)",
        "느린 감쇠 (th=1.0, tau=0.7, subtract)",
        "제로 리셋 (th=1.0, tau=0.5, zero)",
    ]

    print("-" * 70)
    print("설정별 실험 결과")
    print("-" * 70)

    results = []

    for cfg, name in zip(configs, config_names):
        encoder = HybridSNNEncoder(cfg)
        result = encoder.encode(test_values)
        results.append((name, result, cfg))

        print(f"\n  [{name}]")
        print(f"    입력 발화률: {result.firing_rate_input:.3f}")
        print(f"    출력 발화률: {result.firing_rate_output:.3f}")
        print(f"    압축 비율: {result.compression_ratio:.1f}x")
        print(f"    에너지 점수: {result.energy_score:.4f}")
        print(f"    출력 스파이크 (첫 샘플, 첫 피처): {result.output_spikes[0, :, 0].tolist()}")
        print(f"    막전위 추적 (첫 샘플, 첫 피처): {[round(v, 2) for v in result.membrane_trace[0, :, 0].tolist()]}")

    # 상세 분석: 기본 설정
    print("\n" + "=" * 70)
    print("상세 분석 (기본 설정: th=1.0, tau=0.5, subtract)")
    print("=" * 70)

    basic_result = results[0][1]
    print(f"\n입력 값: {test_values[0].tolist()}")
    print(f"입력 스파이크 트레인 (샘플 0, 피처 0-4):")
    for f in range(5):
        spikes = basic_result.input_spikes[0, :, f].int().tolist()
        print(f"  피처 {f} (값={test_values[0, f].item():.1f}): {spikes}")

    print(f"\n출력 스파이크 트레인 (샘플 0, 피처 0-4):")
    for f in range(5):
        spikes = basic_result.output_spikes[0, :, f].int().tolist()
        print(f"  피처 {f}: {spikes}")

    print(f"\n막전위 추적 (샘플 0, 피처 0):")
    print(f"  {[round(v, 3) for v in basic_result.membrane_trace[0, :, 0].tolist()]}")

    # 디코딩 비교
    print("\n디코딩 (출력 스파이크 비율 → 값):")
    decoded = encoder.decode_rate(basic_result.output_spikes)
    print(f"  원본:  {test_values[0].tolist()}")
    print(f"  복원:  {[round(v.item(), 3) for v in decoded[0]]}")

    # 에너지 효율 요약
    print("\n" + "=" * 70)
    print("에너지 효율 요약 (출력 발화률 기준, 낮을수록 효율적)")
    print("=" * 70)
    for name, result, _ in results:
        print(f"  {name:<35}: {result.energy_score:.4f} (발화률 {result.firing_rate_output:.3f})")

    print("\n" + "=" * 70)
    print("⚡ 하이브리드 SNN 실험 완료!")
    print("=" * 70)
    print()
    print("💡 우리 프로젝트에 적용할 수 있는 점:")
    print("  1. 입력 값을 숫자 스파이크로 변환 (전기 신호 불필요)")
    print("  2. LIF 누적으로 시간 정보 보존 (타임스텝별 상태 유지)")
    print("  3. 출력 스파이크가 적을수록 에너지 효율적 (컴퓨터 연산 적음)")
    print("  4. 임계치와 감쇠 상수로 스파이크 빈도 조절 가능")
    print("  5. 삼진법 가중치와 결합 시 곱셈을 덧셈/뺴기로 대체 가능")


if __name__ == "__main__":
    main()

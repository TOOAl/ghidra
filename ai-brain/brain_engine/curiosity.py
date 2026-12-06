"""
호기심 기반 탐색 모듈 (Curiosity-Driven Exploration)

두뇌가 예측 불확실성이 높은 입력, 미지 표현, 정보 gain이 높은 패턴에
대해 더 적극적으로 탐색하고 학습하도록 하는 메커니즘을 제공한다.

순수 Python/PyTorch 구현, 외부 의존 없음.

주요 기능:
  - 호기심 점수 계산: 예측 엔트로피, 임베딩 유사도, novelty 기반
  - 탐색 우선순위 결정: 호기심이 높은 입력에 우선순위 부여
  - 적응형 임계값: 호기심이 높을수록 매칭 임계값을 낮춰 더 많은 후보 허용
  - 탐색 버퍼: 호기심 자극 입력들을 별도로 관리해 배경 학습 대상으로 활용
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class CuriosityItem:
    """호기심 자극 항목.

    두뇌가 접했지만 충분히 이해하지 못한 입력에 대한 정보.
    """

    text: str
    lang: str
    curiosity_score: float
    timestamp: float = field(default_factory=time.time)
    exploration_count: int = 0
    resolved: bool = False
    source: str = "user_input"  # user_input, system_generated, etc.


class CuriosityEngine:
    """
    호기심 기반 탐색 엔진.

    예측 불확실성, 임베딩 novelty, 정보 gain을 기반으로 호기심 점수를
    계산하고, 두뇌의 탐색 행동을 안내한다.
    """

    def __init__(
        self,
        max_buffer_size: int = 1000,
        curiosity_threshold: float = 0.6,
        novelty_weight: float = 0.4,
        uncertainty_weight: float = 0.4,
        gain_weight: float = 0.2,
    ) -> None:
        self.max_buffer_size = max_buffer_size
        self.curiosity_threshold = curiosity_threshold
        self.novelty_weight = novelty_weight
        self.uncertainty_weight = uncertainty_weight
        self.gain_weight = gain_weight

        # 탐색 버퍼
        self.buffer: list[CuriosityItem] = []
        self.buffer_by_hash: dict[str, CuriosityItem] = {}

        # 통계
        self.stats = {
            "total_items": 0,
            "resolved_items": 0,
            "avg_curiosity": 0.0,
            "explorations_triggered": 0,
        }

        # 언어별 기본 임계값 (호기심 조정용)
        self._base_thresholds = {
            "ko": 0.60,
            "en": 0.75,
            "zh": 0.55,
            "ja": 0.55,
            "ru": 0.70,
        }

    def _text_hash(self, text: str, lang: str) -> str:
        """텍스트와 언어의 해시값을 계산 (중복 방지용)."""
        return hashlib.md5(f"{lang}:{text}".encode("utf-8")).hexdigest()

    def compute_curiosity(
        self,
        text: str,
        lang: str,
        prediction_confidence: float,
        embedding: Optional[torch.Tensor] = None,
        existing_embeddings: Optional[list[torch.Tensor]] = None,
    ) -> float:
        """
        주어진 입력에 대한 호기심 점수를 계산 (0.0~1.0).

        Args:
            text: 입력 텍스트
            lang: 언어 코드
            prediction_confidence: 예측 신뢰도 (낮을수록 호기심 상승)
            embedding: 입력의 임베딩 벡터 (선택)
            existing_embeddings: 기존 임베딩 리스트 (novelty 계산용)

        Returns:
            호기심 점수 (0.0~1.0, 높을수록 탐색 필요)
        """
        # 1. 불확실성: 예측 신뢰도가 낮을수록 호기심 상승
        uncertainty = 1.0 - prediction_confidence

        # 2. Novelty: 기존 임베딩과 유사도가 낮을수록 새로운 정보
        novelty = 0.5  # 기본값
        if embedding is not None and existing_embeddings:
            max_sim = 0.0
            for emb in existing_embeddings:
                sim = torch.dot(embedding, emb) / (
                    embedding.norm() * emb.norm() + 1e-8
                )
                max_sim = max(max_sim, sim.item())
            novelty = 1.0 - max_sim  # 유사도가 낮을수록 novelty 높음

        # 3. 정보 gain: 텍스트 길이, 복잡도 기반 (간단한 휴리스틱)
        gain = min(1.0, len(text) / 50.0)  # 길수록 더 많은 정보 포함 가능성

        # 가중 평균
        curiosity = (
            self.uncertainty_weight * uncertainty
            + self.novelty_weight * novelty
            + self.gain_weight * gain
        )
        return max(0.0, min(1.0, curiosity))

    def add_item(
        self,
        text: str,
        lang: str,
        curiosity_score: float,
        source: str = "user_input",
    ) -> bool:
        """
        호기심 버퍼에 항목을 추가한다.

        Returns:
            추가 성공 여부 (중복이면 False)
        """
        item_hash = self._text_hash(text, lang)
        if item_hash in self.buffer_by_hash:
            # 이미 존재하면 탐색 횟수만 증가
            self.buffer_by_hash[item_hash].exploration_count += 1
            return False

        item = CuriosityItem(
            text=text,
            lang=lang,
            curiosity_score=curiosity_score,
            source=source,
        )
        self.buffer.append(item)
        self.buffer_by_hash[item_hash] = item

        # 버퍼 크기 제한
        if len(self.buffer) > self.max_buffer_size:
            # 가장 오래되고 호기심 점수가 낮은 항목 제거
            self.buffer.sort(key=lambda x: (x.timestamp, -x.curiosity_score))
            removed = self.buffer.pop(0)
            del self.buffer_by_hash[self._text_hash(removed.text, removed.lang)]

        self.stats["total_items"] += 1
        self._update_avg_curiosity()
        return True

    def get_high_curiosity_items(
        self,
        top_k: int = 10,
        min_score: Optional[float] = None,
    ) -> list[CuriosityItem]:
        """
        호기심 점수가 높은 항목들을 반환한다.

        배경 훈련 시 이 항목들을 우선적으로 학습 대상으로 삼을 수 있다.
        """
        threshold = min_score if min_score is not None else self.curiosity_threshold
        candidates = [
            item for item in self.buffer
            if item.curiosity_score >= threshold and not item.resolved
        ]
        candidates.sort(key=lambda x: x.curiosity_score, reverse=True)
        return candidates[:top_k]

    def mark_resolved(self, text: str, lang: str) -> bool:
        """항목을 해결됨으로 표시."""
        item_hash = self._text_hash(text, lang)
        if item_hash in self.buffer_by_hash:
            self.buffer_by_hash[item_hash].resolved = True
            self.stats["resolved_items"] += 1
            return True
        return False

    def get_adaptive_threshold(
        self,
        lang: str,
        base_threshold: float,
        curiosity_score: float,
    ) -> float:
        """
        호기심 점수에 따른 적응형 임계값을 반환.

        호기심이 높을수록 임계값을 낮춰 더 많은 후보를 허용 (리콜 우선).
        """
        base = self._base_thresholds.get(lang, base_threshold)
        # 호기심이 0.8 이상이면 임계값을 0.05 낮춤
        adjustment = 0.0
        if curiosity_score >= 0.8:
            adjustment = -0.05
        elif curiosity_score >= 0.6:
            adjustment = -0.02
        elif curiosity_score <= 0.3:
            adjustment = +0.02
        return max(0.3, min(0.9, base + adjustment))

    def _update_avg_curiosity(self) -> None:
        if self.buffer:
            self.stats["avg_curiosity"] = sum(
                i.curiosity_score for i in self.buffer
            ) / len(self.buffer)

    def trigger_exploration(self) -> int:
        """
        탐색을 트리거: 높은 호기심 항목들의 수를 반환.

        호출 측에서 이 수만큼 배경 학습을 수행할 수 있다.
        """
        high = self.get_high_curiosity_items(top_k=5)
        self.stats["explorations_triggered"] += len(high)
        return len(high)

    def get_stats(self) -> dict:
        """호기심 엔진 통계를 반환."""
        return {
            **self.stats,
            "buffer_size": len(self.buffer),
            "curiosity_threshold": self.curiosity_threshold,
            "high_curiosity_count": len(
                [i for i in self.buffer if i.curiosity_score >= 0.7]
            ),
        }


# ---------------------------------------------------------------------------
# 전역 호기심 엔진 인스턴스 (싱글톤 패턴)
# ---------------------------------------------------------------------------

_global_curiosity_engine: Optional[CuriosityEngine] = None


def get_global_curiosity_engine() -> CuriosityEngine:
    """전역 호기심 엔진 인스턴스를 반환 (싱글톤)."""
    global _global_curiosity_engine
    if _global_curiosity_engine is None:
        _global_curiosity_engine = CuriosityEngine()
    return _global_curiosity_engine
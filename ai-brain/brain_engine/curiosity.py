"""
호기심 기반 탐색 모듈 (Curiosity-Driven Exploration)

두뇌가 예측 불확실성이 높은 입력, 미지 표현, 정보 gain이 높은 패턴에
대해 더 적극적으로 탐색하고 학습하도록 하는 메커니즘을 제공한다.

순수 Python/PyTorch 구현, 외부 의존 없음.

BrainState 기반 인스턴스 모듈: 더 이상 전역 싱글톤을 사용하지 않으며,
BrainEngine이 생성한 CuriosityEngine 인스턴스를 주입받아 사용한다.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Optional

import torch

from brain_engine.config_loader import ConfigLoader
from brain_engine.state import BrainState, CuriosityItemRecord


@dataclass
class CuriosityItem:
    """호기심 자극 항목 (런타임용)."""

    text: str
    lang: str
    curiosity_score: float
    timestamp: float
    exploration_count: int = 0
    resolved: bool = False
    source: str = "user_input"

    def to_record(self) -> CuriosityItemRecord:
        return CuriosityItemRecord(
            text=self.text,
            lang=self.lang,
            curiosity_score=self.curiosity_score,
            timestamp=self.timestamp,
            exploration_count=self.exploration_count,
            resolved=self.resolved,
            source=self.source,
        )


class CuriosityEngine:
    """
    호기심 기반 탐색 엔진.

    BrainState를 참조해 호기심 버퍼와 통계를 관리한다.
    전역 싱글톤이 아니므로, 여러 엔진 인스턴스가 독립적으로 동작할 수 있다.
    """

    def __init__(
        self,
        brain_state: BrainState,
        config_loader=None,
        max_buffer_size: Optional[int] = None,
        curiosity_threshold: Optional[float] = None,
        novelty_weight: Optional[float] = None,
        uncertainty_weight: Optional[float] = None,
        gain_weight: Optional[float] = None,
    ) -> None:
        self.brain_state = brain_state
        if config_loader is None:
            raise ValueError(
                "CuriosityEngine requires a config_loader instance. "
                "Pass config_loader=ConfigLoader(...) or inject it from the model."
            )
        self.config_loader = config_loader

        # 설정 파일에서 기본값 로드 (명시적 인자가 우선)
        self.max_buffer_size = (
            max_buffer_size
            if max_buffer_size is not None
            else self.config_loader.get_int("curiosity", "max_buffer_size", 1000)
        )
        self.curiosity_threshold = (
            curiosity_threshold
            if curiosity_threshold is not None
            else self.config_loader.get_float("curiosity", "curiosity_threshold", 0.6)
        )
        self.novelty_weight = (
            novelty_weight
            if novelty_weight is not None
            else self.config_loader.get_float("curiosity", "novelty_weight", 0.4)
        )
        self.uncertainty_weight = (
            uncertainty_weight
            if uncertainty_weight is not None
            else self.config_loader.get_float("curiosity", "uncertainty_weight", 0.4)
        )
        self.gain_weight = (
            gain_weight
            if gain_weight is not None
            else self.config_loader.get_float("curiosity", "gain_weight", 0.2)
        )

        # BrainState에서 임계값 동기화
        brain_state.curiosity_threshold = self.curiosity_threshold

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

        # 중복 확인 (BrainState.lock 보호 하에)
        with self.brain_state._lock:
            for existing in self.brain_state.curiosity_buffer:
                if hashlib.md5(
                    f"{existing.lang}:{existing.text}".encode("utf-8")
                ).hexdigest() == item_hash:
                    # 이미 존재하면 탐색 횟수만 증가
                    existing.exploration_count += 1
                    return False

            item = CuriosityItem(
                text=text,
                lang=lang,
                curiosity_score=curiosity_score,
                timestamp=time.time(),
                source=source,
            )
            record = item.to_record()
            self.brain_state.add_curiosity_item(record)

            # 버퍼 크기 제한
            if len(self.brain_state.curiosity_buffer) > self.max_buffer_size:
                self.brain_state.curiosity_buffer.sort(
                    key=lambda x: (x.timestamp, -x.curiosity_score)
                )
                self.brain_state.curiosity_buffer.pop(0)

        return True

    def get_high_curiosity_items(
        self,
        top_k: int = 10,
        min_score: Optional[float] = None,
    ) -> list[CuriosityItemRecord]:
        """
        호기심 점수가 높은 항목들을 반환한다.

        배경 훈련 시 이 항목들을 우선적으로 학습 대상으로 삼을 수 있다.
        """
        with self.brain_state._lock:
            threshold = (
                min_score if min_score is not None else self.curiosity_threshold
            )
            candidates = [
                i
                for i in self.brain_state.curiosity_buffer
                if i.curiosity_score >= threshold and not i.resolved
            ]
            candidates.sort(key=lambda x: x.curiosity_score, reverse=True)
            return candidates[:top_k]

    def mark_resolved(self, text: str, lang: str) -> bool:
        """항목을 해결됨으로 표시."""
        item_hash = self._text_hash(text, lang)
        with self.brain_state._lock:
            for i, item in enumerate(self.brain_state.curiosity_buffer):
                if hashlib.md5(
                    f"{item.lang}:{item.text}".encode("utf-8")
                ).hexdigest() == item_hash:
                    self.brain_state.mark_curiosity_resolved(i)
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
        base = base_threshold
        adjustment = 0.0
        if curiosity_score >= 0.8:
            adjustment = -0.05
        elif curiosity_score >= 0.6:
            adjustment = -0.02
        elif curiosity_score <= 0.3:
            adjustment = +0.02
        return max(0.3, min(0.9, base + adjustment))

    def trigger_exploration(self) -> int:
        """
        탐색을 트리거: 높은 호기심 항목들의 수를 반환.

        호출 측에서 이 수만큼 배경 학습을 수행할 수 있다.
        """
        high = self.get_high_curiosity_items(top_k=5)
        with self.brain_state._lock:
            self.brain_state.curiosity_stats[
                "explorations_triggered"
            ] = self.brain_state.curiosity_stats.get("explorations_triggered", 0) + len(
                high
            )
        return len(high)

    def get_stats(self) -> dict:
        """호기심 엔진 통계를 반환."""
        with self.brain_state._lock:
            return {
                "total_items": self.brain_state.curiosity_stats.get(
                    "total_items", 0
                ),
                "resolved_items": self.brain_state.curiosity_stats.get(
                    "resolved_items", 0
                ),
                "avg_curiosity": round(
                    self.brain_state.curiosity_stats.get("avg_curiosity", 0.0), 3
                ),
                "explorations_triggered": self.brain_state.curiosity_stats.get(
                    "explorations_triggered", 0
                ),
                "buffer_size": len(self.brain_state.curiosity_buffer),
                "curiosity_threshold": self.curiosity_threshold,
                "high_curiosity_count": len(
                    [
                        i
                        for i in self.brain_state.curiosity_buffer
                        if i.curiosity_score >= 0.7 and not i.resolved
                    ]
                ),
            }
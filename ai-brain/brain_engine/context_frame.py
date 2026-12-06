#!/usr/bin/env python3
"""
맥락 프레임 데이터 클래스 (Context Frame Data Classes).

단일 문서/구문의 전체 맥락 프레임과 전체 맥락 평가 결과를 정의한다.

순수 Python 구현, 외부 라이브러리 미사용, CPU 전용.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ContextFrame:
    """단일 문서/구문의 전체 맥락 프레임.

    상황 변수, 코레퍼런스, 인과 관계, 담화 세그먼트,
    EKG 노드/에지 정보를 통합하여 하나의 맥락 단위로 표현한다.
    """

    frame_id: str
    text: str
    language: str = 'ko'

    # 상황 변수 바인딩 (시간, 장소, 행위자, 목적, 수단, 조건, 결과)
    situation_binding: Optional[object] = None
    situation_variable_ratio: float = 0.0  # 감지된 변수 비율 (0~1)

    # 코레퍼런스 연결 (대명사 → 선행 명사)
    coreference_links: list[dict] = field(default_factory=list)
    coreference_confidence_avg: float = 0.0

    # 인과 체인 (A→B→C)
    causal_chains: list[dict] = field(default_factory=list)
    causal_chain_max_depth: int = 0

    # 담화 세그먼트 (문단/문장)
    discourse_segments: list[dict] = field(default_factory=list)
    discourse_connectivity: float = 0.0

    # EKG 연동 정보
    ekg_node_ids: list[str] = field(default_factory=list)
    ekg_context_coherence: float = 0.0

    # 전체 맥락 완전도 (0~1, 높을수록 맥락 표현이 풍부함)
    context_completeness: float = 0.0

    # 신뢰도 평가 결과 (환각 방지, 오류 탐지)
    variable_confidence: float = 0.0        # 상황 변수 인식 신뢰도
    coref_confidence: float = 0.0           # 코레퍼런스 신뢰도
    causal_confidence: float = 0.0          # 인과 체인 신뢰도
    discourse_confidence: float = 0.0       # 담화 연결성 신뢰도
    ekg_confidence: float = 0.0             # EKG 일관성 신뢰도
    overall_confidence: float = 0.0         # 전체 맥락 신뢰도 (가중 평균)
    confidence_action: str = 'accept'       # 'accept' | 'abstain' | 'low_confidence' | 'reject'
    confidence_passed: bool = True          # 임계값 통과 여부
    calibrated_confidence: float = 0.0      # Platt scaling 보정 후 신뢰도
    conformal_decision: str = 'accept'      # Conformal Abstention 결정 (accept/abstain/reject)

    def to_dict(self) -> dict:
        return {
            'frame_id': self.frame_id,
            'language': self.language,
            'situation_binding': (
                self.situation_binding.to_dict() if self.situation_binding else {}
            ),
            'situation_variable_ratio': self.situation_variable_ratio,
            'coreference_links': self.coreference_links,
            'coreference_confidence_avg': self.coreference_confidence_avg,
            'causal_chains': self.causal_chains,
            'causal_chain_max_depth': self.causal_chain_max_depth,
            'discourse_segments': self.discourse_segments,
            'discourse_connectivity': self.discourse_connectivity,
            'ekg_node_ids': self.ekg_node_ids,
            'ekg_context_coherence': self.ekg_context_coherence,
            'context_completeness': self.context_completeness,
            # 신뢰도 평가 결과
            'variable_confidence': self.variable_confidence,
            'coref_confidence': self.coref_confidence,
            'causal_confidence': self.causal_confidence,
            'discourse_confidence': self.discourse_confidence,
            'ekg_confidence': self.ekg_confidence,
            'overall_confidence': self.overall_confidence,
            'confidence_action': self.confidence_action,
            'calibrated_confidence': self.calibrated_confidence,
            'conformal_decision': self.conformal_decision,
            'confidence_passed': self.confidence_passed,
        }


@dataclass
class WholeContextAssessment:
    """전체 맥락 평가 결과.

    개별 맥락 프레임들을 종합하여 문서 전체의 맥락 일관성과
    상황·변수 인식 수준을 정량적으로 평가한다.
    """

    total_frames: int = 0
    avg_situation_variable_ratio: float = 0.0
    avg_coreference_confidence: float = 0.0
    avg_causal_depth: float = 0.0
    avg_discourse_connectivity: float = 0.0
    avg_ekg_coherence: float = 0.0
    overall_context_completeness: float = 0.0

    # 신뢰도 평가 결과 (전체 프레임 기준)
    avg_variable_confidence: float = 0.0
    avg_coref_confidence: float = 0.0
    avg_causal_confidence: float = 0.0
    avg_discourse_confidence: float = 0.0
    avg_ekg_confidence: float = 0.0
    avg_overall_confidence: float = 0.0
    confidence_action_distribution: dict[str, int] = field(default_factory=dict)
    frames_below_threshold: int = 0

    # 맥락 기반 위험 신호
    missing_context_indicators: list[str] = field(default_factory=list)
    contradiction_indicators: list[dict] = field(default_factory=list)

    # 권장사항
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'total_frames': self.total_frames,
            'avg_situation_variable_ratio': round(self.avg_situation_variable_ratio, 4),
            'avg_coreference_confidence': round(self.avg_coreference_confidence, 4),
            'avg_causal_depth': round(self.avg_causal_depth, 4),
            'avg_discourse_connectivity': round(self.avg_discourse_connectivity, 4),
            'avg_ekg_coherence': round(self.avg_ekg_coherence, 4),
            'overall_context_completeness': round(
                self.overall_context_completeness, 4
            ),
            # 신뢰도 평가 결과
            'avg_variable_confidence': round(self.avg_variable_confidence, 4),
            'avg_coref_confidence': round(self.avg_coref_confidence, 4),
            'avg_causal_confidence': round(self.avg_causal_confidence, 4),
            'avg_discourse_confidence': round(self.avg_discourse_confidence, 4),
            'avg_ekg_confidence': round(self.avg_ekg_confidence, 4),
            'avg_overall_confidence': round(self.avg_overall_confidence, 4),
            'confidence_action_distribution': self.confidence_action_distribution,
            'frames_below_threshold': self.frames_below_threshold,
            # 위험 신호 및 권장사항
            'missing_context_indicators': self.missing_context_indicators,
            'contradiction_indicators': self.contradiction_indicators,
            'recommendations': self.recommendations,
        }

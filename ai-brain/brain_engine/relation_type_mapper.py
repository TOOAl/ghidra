#!/usr/bin/env python3
"""관계 유형 매핑 모듈 (한계 해결 1).

EKG 관계 유형(temporal/causal/argument)과 TREK 관계 라벨(org:member_of,
per:place_of_birth 등)을 의미적으로 매핑하여 교차 비교를 가능하게 한다.

순수 Python 기반, 외부 라이브러리 미사용, CPU 전용, KLUE 미사용.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RelationMapping:
    """단일 관계 유형 매핑."""

    ekg_type: str          # EKG 관계 유형 (temporal, causal, argument)
    trek_type: str         # TREK 관계 라벨 (org:member_of, per:employee_of 등)
    confidence_weight: float = 1.0  # 매핑 신뢰도 가중치 (0.0~1.0)


class RelationTypeMapper:
    """EKG 관계 유형과 TREK 관계 라벨을 의미적으로 매핑한다.

    EKG는 문맥적 관계(시간, 인과, 논증)를 다루고, TREK은 시맨틱 관계(소속,
    출생지, 본사 등)를 다룬다. 이 매퍼는 두 체계 간의 의미적 대응 관계를
    정의하여 정밀도/재현율 계산을 가능하게 한다.
    """

    # EKG → TREK 매핑 테이블
    # argument 관계는 개체 간 연관성을 나타내므로 TREK의 다양한 시맨틱 관계와 매핑 가능
    # temporal 관계는 시간 관련 라벨과 매핑
    # causal 관계는 인과/설립 관련 라벨과 매핑
    EKG_TO_TREK: dict[str, list[RelationMapping]] = {
        "temporal": [
            RelationMapping("temporal", "per:place_of_birth", 0.6),
            RelationMapping("temporal", "per:place_of_residence", 0.6),
            RelationMapping("temporal", "org:place_of_headquarters", 0.5),
            RelationMapping("temporal", "org:founded", 0.4),
        ],
        "causal": [
            RelationMapping("causal", "org:founded_by", 0.8),
            RelationMapping("causal", "org:dissolved", 0.7),
            RelationMapping("causal", "per:employee_of", 0.6),
            RelationMapping("causal", "per:founder", 0.7),
        ],
        "argument": [
            RelationMapping("argument", "org:member_of", 0.8),
            RelationMapping("argument", "org:members", 0.8),
            RelationMapping("argument", "per:employee_of", 0.7),
            RelationMapping("argument", "org:product", 0.6),
            RelationMapping("argument", "per:place_of_birth", 0.3),
            RelationMapping("argument", "per:place_of_residence", 0.3),
        ],
    }

    # TREK → EKG 역매핑 (빠른 조회용)
    TREK_TO_EKG: dict[str, list[RelationMapping]] = {}

    def __init__(self) -> None:
        self._build_reverse_map()

    def _build_reverse_map(self) -> None:
        """TREK → EKG 역매핑 테이블을 구축한다."""
        for ekg_type, mappings in self.EKG_TO_TREK.items():
            for m in mappings:
                if m.trek_type not in self.TREK_TO_EKG:
                    self.TREK_TO_EKG[m.trek_type] = []
                self.TREK_TO_EKG[m.trek_type].append(
                    RelationMapping(ekg_type, m.trek_type, m.confidence_weight)
                )

    def map_ekg_to_trek(self, ekg_type: str) -> list[RelationMapping]:
        """EKG 관계 유형을 해당하는 TREK 라벨 목록으로 매핑한다.

        Args:
            ekg_type: EKG 관계 유형 ('temporal', 'causal', 'argument')

        Returns:
            list[RelationMapping]: 매핑된 TREK 관계 목록 (신뢰도 가중치 순 정렬)
        """
        return sorted(
            self.EKG_TO_TREK.get(ekg_type, []),
            key=lambda m: m.confidence_weight,
            reverse=True,
        )

    def map_trek_to_ekg(self, trek_type: str) -> list[RelationMapping]:
        """TREK 관계 라벨을 해당하는 EKG 유형 목록으로 매핑한다.

        Args:
            trek_type: TREK 관계 라벨 ('org:member_of', 'per:employee_of' 등)

        Returns:
            list[RelationMapping]: 매핑된 EKG 관계 목록
        """
        return sorted(
            self.TREK_TO_EKG.get(trek_type, []),
            key=lambda m: m.confidence_weight,
            reverse=True,
        )

    def is_compatible(self, ekg_type: str, trek_type: str) -> bool:
        """EKG 유형과 TREK 라벨이 의미적으로 호환되는지 확인한다.

        Args:
            ekg_type: EKG 관계 유형
            trek_type: TREK 관계 라벨

        Returns:
            bool: 호환 가능하면 True
        """
        for m in self.map_ekg_to_trek(ekg_type):
            if m.trek_type == trek_type:
                return True
        return False

    def get_mapping_weight(self, ekg_type: str, trek_type: str) -> float:
        """EKG-TREK 매핑의 신뢰도 가중치를 반환한다.

        매핑이 없으면 0.0을 반환한다.
        """
        for m in self.map_ekg_to_trek(ekg_type):
            if m.trek_type == trek_type:
                return m.confidence_weight
        return 0.0

    def get_supported_trek_types(self) -> list[str]:
        """매핑을 지원하는 TREK 관계 라벨 목록을 반환한다."""
        return sorted(self.TREK_TO_EKG.keys())

    def get_supported_ekg_types(self) -> list[str]:
        """매핑을 지원하는 EKG 관계 유형 목록을 반환한다."""
        return sorted(self.EKG_TO_TREK.keys())


# 전역 매퍼 인스턴스 (싱글톤)
_mapper: Optional[RelationTypeMapper] = None
_mapper_lock = __import__("threading").Lock()


def get_relation_mapper() -> RelationTypeMapper:
    """전역 RelationTypeMapper 인스턴스를 반환한다 (싱글톤)."""
    global _mapper
    with _mapper_lock:
        if _mapper is None:
            _mapper = RelationTypeMapper()
        return _mapper

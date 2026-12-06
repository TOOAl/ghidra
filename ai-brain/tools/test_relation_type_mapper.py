#!/usr/bin/env python3
"""관계 유형 매핑(RelationTypeMapper) 단위 테스트 (한계 해결 1).

순수 Python 기반, 외부 라이브러리 미사용.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.relation_type_mapper import (
    RelationTypeMapper,
    RelationMapping,
    get_relation_mapper,
)


class RelationMappingTests(unittest.TestCase):
    """RelationMapping 데이터 클래스 테스트"""

    def test_creation(self):
        """매핑 생성"""
        m = RelationMapping("temporal", "per:place_of_birth", 0.6)
        self.assertEqual(m.ekg_type, "temporal")
        self.assertEqual(m.trek_type, "per:place_of_birth")
        self.assertEqual(m.confidence_weight, 0.6)


class RelationTypeMapperTests(unittest.TestCase):
    """RelationTypeMapper 클래스 테스트"""

    def setUp(self):
        self.mapper = RelationTypeMapper()

    def test_map_ekg_to_trek_temporal(self):
        """temporal → TREK 매핑"""
        mappings = self.mapper.map_ekg_to_trek("temporal")
        self.assertGreater(len(mappings), 0)
        trek_types = [m.trek_type for m in mappings]
        self.assertIn("per:place_of_birth", trek_types)
        self.assertIn("per:place_of_residence", trek_types)

    def test_map_ekg_to_trek_causal(self):
        """causal → TREK 매핑"""
        mappings = self.mapper.map_ekg_to_trek("causal")
        self.assertGreater(len(mappings), 0)
        trek_types = [m.trek_type for m in mappings]
        self.assertIn("org:founded_by", trek_types)
        self.assertIn("org:dissolved", trek_types)

    def test_map_ekg_to_trek_argument(self):
        """argument → TREK 매핑"""
        mappings = self.mapper.map_ekg_to_trek("argument")
        self.assertGreater(len(mappings), 0)
        trek_types = [m.trek_type for m in mappings]
        self.assertIn("org:member_of", trek_types)
        self.assertIn("org:members", trek_types)

    def test_map_unknown_ekg_type(self):
        """알 수 없는 EKG 유형은 빈 목록"""
        mappings = self.mapper.map_ekg_to_trek("unknown_type")
        self.assertEqual(len(mappings), 0)

    def test_map_trek_to_ekg(self):
        """TREK → EKG 역매핑"""
        mappings = self.mapper.map_trek_to_ekg("org:member_of")
        self.assertGreater(len(mappings), 0)
        ekg_types = [m.ekg_type for m in mappings]
        self.assertIn("argument", ekg_types)

    def test_is_compatible_true(self):
        """호환되는 관계"""
        self.assertTrue(self.mapper.is_compatible("argument", "org:member_of"))
        self.assertTrue(self.mapper.is_compatible("causal", "org:founded_by"))

    def test_is_compatible_false(self):
        """호환되지 않는 관계"""
        self.assertFalse(self.mapper.is_compatible("temporal", "org:member_of"))
        self.assertFalse(self.mapper.is_compatible("unknown", "org:member_of"))

    def test_get_mapping_weight(self):
        """매핑 가중치 반환"""
        w = self.mapper.get_mapping_weight("argument", "org:member_of")
        self.assertGreater(w, 0.0)
        self.assertLessEqual(w, 1.0)

        w_none = self.mapper.get_mapping_weight("temporal", "org:member_of")
        self.assertEqual(w_none, 0.0)

    def test_get_supported_types(self):
        """지원하는 타입 목록"""
        trek_types = self.mapper.get_supported_trek_types()
        self.assertGreater(len(trek_types), 0)
        self.assertIn("org:member_of", trek_types)

        ekg_types = self.mapper.get_supported_ekg_types()
        self.assertIn("temporal", ekg_types)
        self.assertIn("causal", ekg_types)
        self.assertIn("argument", ekg_types)

    def test_mapping_sorted_by_weight(self):
        """매핑이 가중치 내림차순으로 정렬됨"""
        mappings = self.mapper.map_ekg_to_trek("argument")
        weights = [m.confidence_weight for m in mappings]
        self.assertEqual(weights, sorted(weights, reverse=True))

    def test_singleton(self):
        """싱글톤 인스턴스"""
        m1 = get_relation_mapper()
        m2 = get_relation_mapper()
        self.assertIs(m1, m2)


if __name__ == "__main__":
    unittest.main()
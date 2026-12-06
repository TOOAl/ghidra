#!/usr/bin/env python3
"""교차언어 관계 매핑기(CrossLingualRelationMapper) 단위 테스트.

순수 Python 기반, 외부 라이브러리 미사용.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.cross_lingual_relation_mapper import (
    CrossLingualRelationMapper,
    CrossLingualRelationMapping,
    RelationCluster,
    get_cross_lingual_relation_mapper,
)


class CrossLingualRelationMappingTests(unittest.TestCase):
    """CrossLingualRelationMapping 데이터 클래스 테스트"""

    def test_creation(self):
        """매핑 생성"""
        m = CrossLingualRelationMapping(
            source_language='ko',
            source_relation='temporal',
            target_language='en',
            target_relation='per:place_of_birth',
            semantic_similarity=0.5,
            confidence_weight=0.5,
        )
        self.assertEqual(m.source_language, 'ko')
        self.assertEqual(m.source_relation, 'temporal')
        self.assertEqual(m.target_relation, 'per:place_of_birth')
        self.assertEqual(m.semantic_similarity, 0.5)


class RelationClusterTests(unittest.TestCase):
    """RelationCluster 데이터 클래스 테스트"""

    def test_creation(self):
        """클러스터 생성"""
        cluster = RelationCluster(
            cluster_id='membership',
            canonical_relation='org:member_of',
            member_relations=['org:member_of', 'org:members'],
            languages=['ko', 'en'],
        )
        self.assertEqual(cluster.cluster_id, 'membership')
        self.assertEqual(cluster.canonical_relation, 'org:member_of')


class CrossLingualRelationMapperTests(unittest.TestCase):
    """CrossLingualRelationMapper 클래스 테스트"""

    def setUp(self):
        self.mapper = CrossLingualRelationMapper()

    def test_initialization(self):
        """초기화"""
        self.assertGreater(len(self.mapper._clusters), 0)
        self.assertGreater(len(self.mapper._mappings), 0)

    def test_map_ekg_to_trek_temporal(self):
        """temporal → TREK 매핑"""
        mappings = self.mapper.map_ekg_to_trek('temporal')
        self.assertGreater(len(mappings), 0)
        trek_types = [m.target_relation for m in mappings]
        self.assertIn('per:place_of_birth', trek_types)

    def test_map_ekg_to_trek_causal(self):
        """causal → TREK 매핑"""
        mappings = self.mapper.map_ekg_to_trek('causal')
        self.assertGreater(len(mappings), 0)
        trek_types = [m.target_relation for m in mappings]
        self.assertIn('org:founded_by', trek_types)

    def test_map_ekg_to_trek_argument(self):
        """argument → TREK 매핑"""
        mappings = self.mapper.map_ekg_to_trek('argument')
        self.assertGreater(len(mappings), 0)
        trek_types = [m.target_relation for m in mappings]
        self.assertIn('org:member_of', trek_types)

    def test_map_unknown_ekg_type(self):
        """알 수 없는 EKG 유형은 빈 목록"""
        mappings = self.mapper.map_ekg_to_trek('unknown_type')
        self.assertEqual(len(mappings), 0)

    def test_find_cluster(self):
        """클러스터 찾기"""
        cluster = self.mapper.find_cluster('org:member_of')
        self.assertIsNotNone(cluster)
        self.assertEqual(cluster.canonical_relation, 'org:member_of')

    def test_find_cluster_unknown(self):
        """알 수 없는 관계는 None"""
        cluster = self.mapper.find_cluster('unknown_relation')
        self.assertIsNone(cluster)

    def test_get_canonical_relation(self):
        """대표 관계명 반환"""
        canon = self.mapper.get_canonical_relation('org:member_of')
        self.assertEqual(canon, 'org:member_of')

        canon_unknown = self.mapper.get_canonical_relation('unknown_relation')
        self.assertEqual(canon_unknown, 'unknown_relation')

    def test_are_semantically_related(self):
        """의미적 관계 여부"""
        self.assertTrue(
            self.mapper.are_semantically_related('org:member_of', 'org:members')
        )
        self.assertTrue(
            self.mapper.are_semantically_related('org:member_of', 'per:employee_of')
        )
        self.assertFalse(
            self.mapper.are_semantically_related('temporal', 'org:member_of')
        )

    def test_get_semantic_similarity(self):
        """의미적 유사도"""
        self.assertEqual(
            self.mapper.get_semantic_similarity('org:member_of', 'org:member_of'),
            1.0,
        )
        sim = self.mapper.get_semantic_similarity('org:member_of', 'org:members')
        self.assertGreater(sim, 0.0)
        sim_unknown = self.mapper.get_semantic_similarity('temporal', 'org:member_of')
        self.assertEqual(sim_unknown, 0.0)

    def test_get_supported_types(self):
        """지원하는 타입 목록"""
        ekg_types = self.mapper.get_supported_ekg_types()
        self.assertIn('temporal', ekg_types)
        self.assertIn('causal', ekg_types)
        self.assertIn('argument', ekg_types)

        trek_types = self.mapper.get_supported_trek_types()
        self.assertIn('org:member_of', trek_types)
        self.assertIn('org:founded_by', trek_types)

    def test_mapping_sorted_by_weight(self):
        """매핑이 가중치 내림차순 정렬"""
        mappings = self.mapper.map_ekg_to_trek('argument')
        weights = [m.confidence_weight for m in mappings]
        self.assertEqual(weights, sorted(weights, reverse=True))

    def test_singleton(self):
        """싱글톤"""
        m1 = get_cross_lingual_relation_mapper()
        m2 = get_cross_lingual_relation_mapper()
        self.assertIs(m1, m2)


if __name__ == '__main__':
    unittest.main()
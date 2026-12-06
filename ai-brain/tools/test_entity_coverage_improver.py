#!/usr/bin/env python3
"""엔티티 커버리지 개선(EntityCoverageImprover) 단위 테스트 (한계 해결 3).

순수 Python 기반, 외부 라이브러리 미사용.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.entity_coverage_improver import (
    EntityCoverageImprover,
    CoverageReport,
    get_entity_coverage_improver,
)
from brain_engine.long_term_dependency_tracker import get_entity_normalizer


class CoverageReportTests(unittest.TestCase):
    """CoverageReport 데이터 클래스 테스트"""

    def setUp(self):
        self.improver = EntityCoverageImprover()

    def test_default(self):
        """기본 보고서"""
        r = CoverageReport()
        self.assertEqual(r.total_trek_entities, 0)
        self.assertEqual(r.total_ekg_entities, 0)
        self.assertEqual(r.matched_entities, 0)
        self.assertEqual(r.coverage_rate, 0.0)
        self.assertEqual(len(r.unmatched_trek_entities), 0)

    def test_coverage_rate_zero(self):
        """0개 매칭 시 커버리지 0"""
        r = CoverageReport(total_trek_entities=10, matched_entities=0)
        self.assertEqual(r.coverage_rate, 0.0)

    def test_coverage_rate_full(self):
        """전체 매칭 시 커버리지 1.0 (calculate_coverage를 통해)"""
        trek = {"삼성", "LG"}
        ekg = {"삼성", "LG"}
        report = self.improver.calculate_coverage(trek, ekg)
        self.assertEqual(report.coverage_rate, 1.0)


class EntityCoverageImproverTests(unittest.TestCase):
    """EntityCoverageImprover 클래스 테스트"""

    def setUp(self):
        self.improver = EntityCoverageImprover()
        self.normalizer = get_entity_normalizer()

    def test_extract_trek_entities(self):
        """TREK 문서에서 엔티티 추출"""
        doc = {
            "vertexSet": [
                [{"id": 0, "name": "삼성전자"}],
                [{"id": 1, "name": "서울대학교"}],
            ]
        }
        entities = self.improver.extract_trek_entities(doc)
        self.assertIn(self.normalizer.normalize("삼성전자"), entities)
        self.assertIn(self.normalizer.normalize("서울대학교"), entities)

    def test_extract_trek_entities_empty(self):
        """빈 vertexSet"""
        doc = {"vertexSet": []}
        entities = self.improver.extract_trek_entities(doc)
        self.assertEqual(len(entities), 0)

    def test_calculate_coverage_partial(self):
        """부분 매칭 시 커버리지 계산"""
        trek = {"삼성", "LG", "현대"}
        ekg = {"삼성", "SK"}
        report = self.improver.calculate_coverage(trek, ekg)
        self.assertEqual(report.total_trek_entities, 3)
        self.assertEqual(report.matched_entities, 1)
        self.assertAlmostEqual(report.coverage_rate, 1 / 3)

    def test_calculate_coverage_full(self):
        """전체 매칭 시 커버리지 1.0"""
        trek = {"삼성", "LG"}
        ekg = {"삼성", "LG"}
        report = self.improver.calculate_coverage(trek, ekg)
        self.assertEqual(report.total_trek_entities, 2)
        self.assertEqual(report.matched_entities, 2)
        self.assertEqual(report.coverage_rate, 1.0)

    def test_improve_coverage_strategy_low(self):
        """낮은 커버리지에 대한 개선 전략"""
        report = CoverageReport(coverage_rate=0.02, total_trek_entities=1000)
        strategies = self.improver.improve_coverage_strategy(report)
        self.assertGreater(len(strategies), 0)
        self.assertIn("모든 노드 타입으로 확대", strategies[0])

    def test_improve_coverage_strategy_good(self):
        """양호한 커버리지에 대한 개선 전략"""
        report = CoverageReport(coverage_rate=0.5, total_trek_entities=100)
        strategies = self.improver.improve_coverage_strategy(report)
        self.assertIn("양호함", strategies[0])

    def test_singleton(self):
        """싱글톤"""
        i1 = get_entity_coverage_improver()
        i2 = get_entity_coverage_improver()
        self.assertIs(i1, i2)


if __name__ == "__main__":
    unittest.main()
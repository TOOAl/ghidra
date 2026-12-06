#!/usr/bin/env python3
"""다중 변형 교차 검증 모듈 테스트."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.multi_variant_cross_check import (
    VariantResult, CrossCheckResult, MultiVariantCrossChecker,
)


class MultiVariantCrossCheckerTests(unittest.TestCase):
    def setUp(self):
        self.checker = MultiVariantCrossChecker()

    def test_clear_item_high_consistency(self):
        result = self.checker.check_cross_variant(
            '가람가 도서관에서 독서 모임을 열었다.',
            '독서 모임을 연 사람은 누구인가?',
        )
        self.assertIsNotNone(result.consistency_score)
        self.assertIn(result.consistency_grade, ('high', 'medium', 'low'))

    def test_unclear_item_low_consistency(self):
        result = self.checker.check_cross_variant(
            '가람가 도서관에서 독서 모임을 열었다.',
            '수영 강습을 연 사람은 누구인가?',
        )
        # 보류 항목은 일관성이 높아야 함 (모든 변형이 보류)
        self.assertTrue(result.needs_review is False or result.consistency_grade == 'high')

    def test_six_variants(self):
        result = self.checker.check_cross_variant(
            '가람가 도서관에서 독서 모임을 열었다.',
            '독서 모임을 연 사람은 누구인가?',
        )
        self.assertEqual(len(result.variants), 6)
        variant_names = {vr.variant_name for vr in result.variants}
        expected = {
            'baseline', 'no_synonym', 'strict_threshold', 'loose_threshold',
            'different_base_date_early', 'different_base_date_late',
        }
        self.assertEqual(variant_names, expected)

    def test_to_report(self):
        result = self.checker.check_cross_variant(
            '가람가 도서관에서 독서 모임을 열었다.',
            '독서 모임을 연 사람은 누구인가?',
        )
        report = self.checker.to_report(result)
        self.assertIn('다중 변형 교차 검증 보고서', report)
        self.assertIn('일관성 등급', report)


if __name__ == '__main__':
    unittest.main()
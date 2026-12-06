#!/usr/bin/env python3
"""불확실성 기반 Active Learning 모듈 테스트."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.active_learning import (
    ActiveLearningItem, ActiveLearningResult, ActiveLearningSelector,
)
from brain_engine.multi_event_context_probe import MultiEventContextProbe


class ActiveLearningSelectorTests(unittest.TestCase):
    def setUp(self):
        self.selector = ActiveLearningSelector()

    def test_abstain_item_gets_high_priority(self):
        # 원문에 없는 사건이 묻는 질문 -> 보류 -> critical/high 우선순위
        result = self.selector.select([
            ('item1', '가람가 도서관에서 책을 읽었다.', '수영 강습을 연 사람은 누구인가?'),
        ])
        self.assertEqual(len(result.items), 1)
        item = result.items[0]
        self.assertTrue(item.probe_result.abstain)
        self.assertIn(item.priority_grade, ('critical', 'high'))

    def test_clear_item_gets_low_priority(self):
        # 명확한 질문 -> 낮은 우선순위
        result = self.selector.select([
            ('item1', '가람가 도서관에서 독서 모임을 열었다.', '독서 모임을 연 사람은 누구인가?'),
        ])
        self.assertEqual(len(result.items), 1)
        item = result.items[0]
        self.assertFalse(item.probe_result.abstain)
        self.assertIn(item.priority_grade, ('low', 'medium'))

    def test_sorting_by_priority(self):
        items = [
            ('clear', '가람가 도서관에서 책을 읽었다.', '독서 모임을 연 사람은 누구인가?'),
            ('unclear', '가람가 도서관에서 독서 모임을 열었다.', '수영 강습을 연 사람은 누구인가?'),
        ]
        result = self.selector.select(items)
        self.assertEqual(len(result.items), 2)
        # 불확실한 항목이 먼저 나와야 함
        self.assertGreaterEqual(
            result.items[0].priority_score, result.items[1].priority_score
        )

    def test_confidence_to_uncertainty(self):
        s = ActiveLearningSelector()
        self.assertEqual(s._confidence_to_uncertainty('high'), 0.2)
        self.assertEqual(s._confidence_to_uncertainty('medium'), 0.5)
        self.assertEqual(s._confidence_to_uncertainty('low'), 0.8)
        self.assertEqual(s._confidence_to_uncertainty('none'), 1.0)

    def test_to_report(self):
        result = self.selector.select([
            ('item1', '가람가 도서관에서 책을 읽었다.', '수영 강습을 연 사람은 누구인가?'),
        ])
        report = self.selector.to_report(result)
        self.assertIn('Active Learning 우선순위 보고서', report)
        self.assertIn('우선순위 분포', report)


if __name__ == '__main__':
    unittest.main()
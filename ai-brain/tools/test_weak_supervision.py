#!/usr/bin/env python3
"""약한 감독 학습 모듈 테스트."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.weak_supervision import (
    LFResult, WeakSupervisionResult, WeakSupervisionLabeler,
)


class WeakSupervisionLabelerTests(unittest.TestCase):
    def setUp(self):
        self.labeler = WeakSupervisionLabeler()

    def test_abstain_label(self):
        # 원문에 없는 사건이 묻는 질문 -> 보류 -> abstain 라벨
        result = self.labeler.label(
            'item1', '가람가 도서관에서 책을 읽었다.', '수영 강습을 연 사람은 누구인가?',
        )
        self.assertEqual(result.combined_label, 'abstain')

    def test_confirmed_label(self):
        # 명확한 질문 -> confirmed 또는 uncertain
        result = self.labeler.label(
            'item1', '가람가 도서관에서 독서 모임을 열었다.', '독서 모임을 연 사람은 누구인가?',
        )
        self.assertIn(result.combined_label, ('confirmed', 'uncertain', 'unknown'))

    def test_label_distribution(self):
        result = self.labeler.label(
            'item1', '가람가 도서관에서 독서 모임을 열었다.', '독서 모임을 연 사람은 누구인가?',
        )
        self.assertGreaterEqual(len(result.label_distribution), 1)
        total = sum(result.label_distribution.values())
        self.assertEqual(total, 6)  # 6개 LF

    def test_lf_count(self):
        result = self.labeler.label(
            'item1', '가람가 도서관에서 독서 모임을 열었다.', '독서 모임을 연 사람은 누구인가?',
        )
        self.assertEqual(len(result.lf_results), 6)

    def test_to_report(self):
        result = self.labeler.label(
            'item1', '가람가 도서관에서 독서 모임을 열었다.', '독서 모임을 연 사람은 누구인가?',
        )
        report = self.labeler.to_report(result)
        self.assertIn('약한 감독 학습 라벨링 보고서', report)
        self.assertIn('결합 라벨', report)


if __name__ == '__main__':
    unittest.main()
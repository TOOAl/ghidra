#!/usr/bin/env python3
"""신뢰도 임계값 관리자(ConfidenceThresholdManager) 단위 테스트 (P3-3: 코어 모듈 테스트).

외부 라이브러리 미사용. 순수 Python 기반 임계값 관리 로직을 검증한다.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.confidence_threshold_manager import (
    ConfidenceThreshold,
    ConfidenceAssessment,
    ConfidenceThresholdManager,
)


class ConfidenceThresholdTests(unittest.TestCase):
    """ConfidenceThreshold 데이터 클래스 테스트"""

    def test_creation(self):
        """임계값 생성"""
        threshold = ConfidenceThreshold(
            name='high',
            threshold=0.8,
            action_below='abstain',
            description='높은 신뢰도 임계값',
        )
        self.assertEqual(threshold.name, 'high')
        self.assertEqual(threshold.threshold, 0.8)
        self.assertEqual(threshold.action_below, 'abstain')
        self.assertEqual(threshold.description, '높은 신뢰도 임계값')


class ConfidenceAssessmentTests(unittest.TestCase):
    """ConfidenceAssessment 데이터 클래스 테스트"""

    def test_creation(self):
        """평가 생성"""
        assessment = ConfidenceAssessment(
            score=0.75,
            threshold=0.6,
            passed=True,
            action='accept',
            confidence_level='medium',
            notes='테스트',
        )
        self.assertEqual(assessment.score, 0.75)
        self.assertEqual(assessment.threshold, 0.6)
        self.assertTrue(assessment.passed)
        self.assertEqual(assessment.action, 'accept')
        self.assertEqual(assessment.confidence_level, 'medium')
        self.assertEqual(assessment.notes, '테스트')


class ConfidenceThresholdManagerTests(unittest.TestCase):
    """ConfidenceThresholdManager 클래스 테스트"""

    def setUp(self):
        self.manager = ConfidenceThresholdManager()

    def test_initialization(self):
        """초기화"""
        self.assertIsInstance(self.manager.thresholds, dict)
        self.assertGreater(len(self.manager.thresholds), 0)
        self.assertIsInstance(self.manager.assessment_log, list)

    def test_get_threshold(self):
        """임계값 조회"""
        threshold = self.manager.get_threshold('형태소_분석')
        self.assertIsNotNone(threshold)
        self.assertEqual(threshold.name, '형태소_분석')
        self.assertEqual(threshold.threshold, 0.6)

    def test_get_threshold_unknown(self):
        """알 수 없는 임계값 조회"""
        threshold = self.manager.get_threshold('unknown_module')
        self.assertIsNone(threshold)

    def test_set_threshold(self):
        """임계값 설정"""
        self.manager.set_threshold(
            name='테스트_모듈',
            threshold=0.7,
            action_below='low_confidence',
            description='테스트 설명',
        )
        threshold = self.manager.get_threshold('테스트_모듈')
        self.assertIsNotNone(threshold)
        self.assertEqual(threshold.threshold, 0.7)
        self.assertEqual(threshold.action_below, 'low_confidence')

    def test_assess_passed(self):
        """임계값 통과"""
        result = self.manager.assess('형태소_분석', 0.8, '테스트')
        self.assertIsInstance(result, ConfidenceAssessment)
        self.assertTrue(result.passed)
        self.assertEqual(result.action, 'accept')
        self.assertEqual(result.score, 0.8)

    def test_assess_not_passed(self):
        """임계값 미달"""
        result = self.manager.assess('형태소_분석', 0.3, '테스트')
        self.assertFalse(result.passed)
        self.assertEqual(result.action, 'abstain')

    def test_assess_high_confidence(self):
        """높은 신뢰도 등급"""
        result = self.manager.assess('검증_결과', 0.9, '테스트')
        self.assertEqual(result.confidence_level, 'high')

    def test_assess_medium_confidence(self):
        """중간 신뢰도 등급"""
        result = self.manager.assess('검증_결과', 0.7, '테스트')
        self.assertEqual(result.confidence_level, 'medium')

    def test_assess_low_confidence(self):
        """낮은 신뢰도 등급"""
        result = self.manager.assess('검증_결과', 0.3, '테스트')
        self.assertEqual(result.confidence_level, 'low')

    def test_assess_unknown_module(self):
        """정의되지 않은 모듈 평가 (기본 임계값 사용)"""
        result = self.manager.assess('새로운_모듈', 0.7, '테스트')
        self.assertIsInstance(result, ConfidenceAssessment)
        # 기본 임계값 0.6 사용
        self.assertEqual(result.threshold, 0.6)

    def test_assessment_logged(self):
        """평가 결과가 로그에 기록됨"""
        before = len(self.manager.assessment_log)
        self.manager.assess('형태소_분석', 0.8, '테스트')
        self.assertEqual(len(self.manager.assessment_log), before + 1)

    def test_is_reliable_high(self):
        """높은 신뢰도는 신뢰할 수 있음"""
        result = self.manager.assess('형태소_분석', 0.9, '테스트')
        self.assertTrue(result.passed)
        self.assertEqual(result.action, 'accept')

    def test_is_reliable_low(self):
        """낮은 신뢰도는 신뢰할 수 없음"""
        result = self.manager.assess('형태소_분석', 0.3, '테스트')
        self.assertFalse(result.passed)
        self.assertEqual(result.action, 'abstain')


if __name__ == '__main__':
    unittest.main()
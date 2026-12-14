#!/usr/bin/env python3
"""실패 학습ループ(FailureLearningLoop) 단위 테스트 (P3-3: 코어 모듈 테스트).

외부 라이브러리 미사용. 순수 Python 기반 실패 학습 로직을 검증한다.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.failure_learning_loop import (
    FailureCategory,
    FailureLearningLoop,
    FailureRecord,
    LearningCycle,
)


class FailureCategoryTests(unittest.TestCase):
    """FailureCategory 열거형 테스트"""

    def test_category_values(self):
        """열거형 값 존재 확인"""
        self.assertIsNotNone(FailureCategory.TIME_INCONSISTENCY)
        self.assertIsNotNone(FailureCategory.CONTRADICTION_MISSED)
        self.assertIsNotNone(FailureCategory.WRONG_TARGET)
        self.assertIsNotNone(FailureCategory.FALSE_CONFIRMATION)
        self.assertIsNotNone(FailureCategory.LOW_CONFIDENCE)


class FailureRecordTests(unittest.TestCase):
    """FailureRecord 데이터 클래스 테스트"""

    def test_creation(self):
        """레코드 생성"""
        record = FailureRecord(
            timestamp='2026-11-23T00:00:00',
            step='extract_event',
            event_id=None,
            detail='테스트 실패',
            severity='warning',
            failure_mode='test_mode',
        )
        self.assertEqual(record.step, 'extract_event')
        self.assertEqual(record.detail, '테스트 실패')
        self.assertEqual(record.severity, 'warning')
        self.assertEqual(record.failure_mode, 'test_mode')
        self.assertEqual(record.context, {})


class LearningCycleTests(unittest.TestCase):
    """LearningCycle 데이터 클래스 테스트"""

    def test_creation(self):
        """사이클 생성"""
        cycle = LearningCycle(
            cycle_id='cycle_001',
            start_time='2026-11-23T00:00:00',
            end_time='2026-11-23T00:01:00',
            failures_addressed=[],
            improvements=[],
            verification_result='passed',
        )
        self.assertEqual(cycle.cycle_id, 'cycle_001')
        self.assertEqual(cycle.verification_result, 'passed')


class FailureLearningLoopTests(unittest.TestCase):
    """FailureLearningLoop 클래스 테스트"""

    def setUp(self):
        self._log_dir = tempfile.TemporaryDirectory(prefix='failure-learning-test-')
        self.addCleanup(self._log_dir.cleanup)
        self.loop = FailureLearningLoop(log_dir=self._log_dir.name)
        self.initial_failure_count = len(self.loop.failures)
        self.initial_warning_count = self.loop.severity_stats.get('warning', 0)

    def test_initialization(self):
        """초기화"""
        self.assertIsInstance(self.loop.failures, list)
        self.assertIsInstance(self.loop.cycles, list)
        self.assertIsInstance(self.loop.failure_stats, dict)
        self.assertIsInstance(self.loop.severity_stats, dict)

    def test_record_failure_increases_count(self):
        """실패 기록 시 실패 수가 증가함"""
        before = len(self.loop.failures)
        record_id = self.loop.record_failure(
            step='extract_event',
            detail='엔티티 추출 실패',
            severity='warning',
            failure_mode='extraction_error',
        )
        self.assertIsInstance(record_id, str)
        self.assertTrue(record_id.startswith('failure_'))
        self.assertEqual(len(self.loop.failures), before + 1)
        self.assertEqual(self.loop.failure_stats.get('extraction_error'), 1)
        self.assertEqual(self.loop.severity_stats.get('warning'), self.initial_warning_count + 1)

    def test_record_failure_description_as_detail(self):
        """description이 detail로 사용되는 경우 (시뮬레이터 호환)"""
        before = len(self.loop.failures)
        # detail 없이 description만 전달
        record_id = self.loop.record_failure(
            step='test',
            description='추가 설명',
            source_text='원본 텍스트',
        )
        self.assertIsInstance(record_id, str)
        self.assertEqual(len(self.loop.failures), before + 1)
        self.assertEqual(self.loop.failures[-1].detail, '추가 설명')

    def test_record_failure_detail_takes_precedence(self):
        """detail이 있으면 description보다 detail이 우선"""
        before = len(self.loop.failures)
        self.loop.record_failure(
            step='test',
            detail='상세 내용',
            description='추가 설명',
        )
        self.assertEqual(len(self.loop.failures), before + 1)
        self.assertEqual(self.loop.failures[-1].detail, '상세 내용')

    def test_record_failure_default_severity(self):
        """기본 심각도는 warning"""
        before_severity = self.loop.severity_stats.get('warning', 0)
        self.loop.record_failure(
            step='test',
            detail='테스트',
        )
        self.assertEqual(
            self.loop.severity_stats.get('warning', 0),
            before_severity + 1,
        )

    def test_evaluate_context_expression(self):
        """컨텍스트 표현 평가"""
        result = self.loop.evaluate_context_expression(
            ekg_nodes=14,
            ekg_edges=5,
            time_relations=2,
            causal_relations=2,
            overall_confidence=0.65,
            hallucination_detected=False,
        )
        self.assertIn('score', result)
        self.assertIn('grade', result)
        self.assertIn('recommendations', result)
        self.assertIsInstance(result['score'], (int, float))
        self.assertIsInstance(result['grade'], str)

    def test_evaluate_context_expression_high_confidence(self):
        """높은 신뢰도 평가"""
        result = self.loop.evaluate_context_expression(
            ekg_nodes=50,
            ekg_edges=30,
            time_relations=10,
            causal_relations=10,
            overall_confidence=0.9,
            hallucination_detected=False,
        )
        self.assertGreaterEqual(result['score'], 7.0)

    def test_evaluate_context_expression_low_confidence(self):
        """낮은 신뢰도 평가"""
        result = self.loop.evaluate_context_expression(
            ekg_nodes=5,
            ekg_edges=2,
            time_relations=1,
            causal_relations=0,
            overall_confidence=0.2,
            hallucination_detected=True,
        )
        self.assertLess(result['score'], 5.0)

    def test_check_hallucination_risk(self):
        """환각 위험 검사 (낮은 신뢰도)"""
        risk = self.loop.check_hallucination_risk(
            confidence_score=0.2,
        )
        self.assertIn('risk', risk)
        self.assertIn('confidence_score', risk)

    def test_check_hallucination_risk_high_confidence(self):
        """높은 신뢰도로 환각 위험 검사"""
        risk = self.loop.check_hallucination_risk(
            confidence_score=0.9,
        )
        self.assertEqual(risk['risk'], 'low')
        self.assertEqual(risk['confidence_level'], 'high')


if __name__ == '__main__':
    unittest.main()
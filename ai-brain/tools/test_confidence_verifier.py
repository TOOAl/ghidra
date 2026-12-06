#!/usr/bin/env python3
"""신뢰도 실증 검증(ConfidenceEmpiricalVerifier) 단위 테스트 (P3-2).

외부 라이브러리 미사용. 순수 Python 기반 신뢰도 검증 로직을 검증한다.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.confidence_empirical_verifier import (
    ConfidenceEmpiricalVerifier,
    ConfidenceBucket,
    ConfidenceVerificationReport,
)


class ConfidenceBucketTests(unittest.TestCase):
    """ConfidenceBucket 데이터 클래스 테스트"""

    def test_creation(self):
        """버킷 생성"""
        b = ConfidenceBucket(min_conf=0.0, max_conf=0.1)
        self.assertEqual(b.min_conf, 0.0)
        self.assertEqual(b.max_conf, 0.1)
        self.assertEqual(b.sample_count, 0)
        self.assertEqual(b.correct_count, 0)
        self.assertEqual(b.precision, 0.0)

    def test_precision_zero_samples(self):
        """샘플이 0개일 때 정밀도는 0"""
        b = ConfidenceBucket(min_conf=0.0, max_conf=0.1)
        self.assertEqual(b.precision, 0.0)

    def test_precision_with_samples(self):
        """샘플이 있을 때 정밀도 계산"""
        b = ConfidenceBucket(min_conf=0.0, max_conf=0.1)
        b.sample_count = 10
        b.correct_count = 7
        b.precision = b.correct_count / b.sample_count
        self.assertEqual(b.precision, 0.7)


class ConfidenceVerificationReportTests(unittest.TestCase):
    """ConfidenceVerificationReport 데이터 클래스 테스트"""

    def test_default(self):
        """기본 보고서"""
        r = ConfidenceVerificationReport()
        self.assertEqual(r.total_documents, 0)
        self.assertEqual(r.total_gt_relations, 0)
        self.assertEqual(r.total_extracted_relations, 0)
        self.assertEqual(r.overall_precision, 0.0)
        self.assertEqual(r.overall_recall, 0.0)
        self.assertEqual(r.overall_f1, 0.0)
        self.assertEqual(len(r.confidence_buckets), 0)
        self.assertEqual(r.correlation_coefficient, 0.0)
        self.assertEqual(r.calibration_error, 0.0)


class ConfidenceEmpiricalVerifierTests(unittest.TestCase):
    """ConfidenceEmpiricalVerifier 클래스 테스트"""

    def setUp(self):
        self.verifier = ConfidenceEmpiricalVerifier()

    def test_pearson_correlation_identical(self):
        """동일한 두 리스트의 상관계수는 1.0"""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [1.0, 2.0, 3.0, 4.0, 5.0]
        r = self.verifier._pearson_correlation(x, y)
        self.assertAlmostEqual(r, 1.0, places=5)

    def test_pearson_correlation_inverse(self):
        """반비례하는 두 리스트의 상관계수는 -1.0"""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [5.0, 4.0, 3.0, 2.0, 1.0]
        r = self.verifier._pearson_correlation(x, y)
        self.assertAlmostEqual(r, -1.0, places=5)

    def test_pearson_correlation_constant(self):
        """상수 리스트의 상관계수는 0.0"""
        x = [1.0, 1.0, 1.0, 1.0]
        y = [1.0, 2.0, 3.0, 4.0]
        r = self.verifier._pearson_correlation(x, y)
        self.assertEqual(r, 0.0)

    def test_pearson_correlation_insufficient(self):
        """요소가 1개 미만인 경우 0.0"""
        r = self.verifier._pearson_correlation([1.0], [2.0])
        self.assertEqual(r, 0.0)

    def test_expected_calibration_error_empty(self):
        """빈 버킷 리스트의 ECE는 0.0"""
        ece = self.verifier._expected_calibration_error([])
        self.assertEqual(ece, 0.0)

    def test_expected_calibration_error_perfect(self):
        """완벽한 보정의 ECE는 0.0 (정밀도 = 평균 신뢰도)"""
        buckets = [
            # 구간 0.0-0.1: 평균 신뢰도 0.05, 정밀도 0.05 (1/20)
            ConfidenceBucket(min_conf=0.0, max_conf=0.1, sample_count=20, correct_count=1, precision=0.05),
            # 구간 0.1-0.2: 평균 신뢰도 0.15, 정밀도 0.15 (3/20)
            ConfidenceBucket(min_conf=0.1, max_conf=0.2, sample_count=20, correct_count=3, precision=0.15),
        ]
        ece = self.verifier._expected_calibration_error(buckets)
        self.assertAlmostEqual(ece, 0.0, places=5)

    def test_expected_calibration_error_imperfect(self):
        """불완전한 보정의 ECE는 양수"""
        buckets = [
            ConfidenceBucket(min_conf=0.8, max_conf=0.9, sample_count=10, correct_count=1, precision=0.1),
        ]
        ece = self.verifier._expected_calibration_error(buckets)
        self.assertGreater(ece, 0.0)

    def test_to_report_text(self):
        """보고서 텍스트 생성"""
        r = ConfidenceVerificationReport(
            total_documents=10,
            total_gt_relations=100,
            total_extracted_relations=80,
            overall_precision=0.5,
            overall_recall=0.4,
            overall_f1=0.44,
            correlation_coefficient=0.3,
            calibration_error=0.15,
            notes=["테스트 메모"],
        )
        text = self.verifier.to_report(r)
        self.assertIn("신뢰도 실증 검증 보고서", text)
        self.assertIn("10건", text)
        self.assertIn("0.5000", text)
        self.assertIn("테스트 메모", text)


if __name__ == '__main__':
    unittest.main()
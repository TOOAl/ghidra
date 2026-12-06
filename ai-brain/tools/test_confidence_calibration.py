#!/usr/bin/env python3
"""신뢰도 보정(ConfidenceCalibration) 단위 테스트 (한계 해결 2).

순수 Python 기반, 외부 라이브러리 미사용(NumPy 미사용).
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.confidence_calibration import (
    PlattScaling,
    HistogramBinning,
    calculate_ece,
    get_platt_scaler,
    get_histogram_binning,
    reset_calibration,
)


class PlattScalingTests(unittest.TestCase):
    """PlattScaling 클래스 테스트"""

    def setUp(self):
        self.scaler = PlattScaling()

    def test_untrained_calibrate_returns_original(self):
        """학습되지 않으면 원본 값 반환"""
        result = self.scaler.calibrate(0.7)
        self.assertEqual(result, 0.7)

    def test_train_and_calibrate(self):
        """학습 후 보정"""
        raw_confs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        # 낮은 신뢰도는 부정확, 높은 신뢰도는 정확
        accs = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        self.scaler.train(raw_confs, accs)
        self.assertTrue(self.scaler._trained)

        # 0.5 근처의 신뢰도는 보정 후 중간값 근처
        cal_05 = self.scaler.calibrate(0.5)
        self.assertGreaterEqual(cal_05, 0.0)
        self.assertLessEqual(cal_05, 1.0)

    def test_calibrate_batch(self):
        """일괄 보정"""
        self.scaler.train([0.1, 0.9], [0.0, 1.0])
        results = self.scaler.calibrate_batch([0.2, 0.8])
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertGreaterEqual(r, 0.0)
            self.assertLessEqual(r, 1.0)

    def test_sigmoid_range(self):
        """시그모이드 출력 범위는 [0, 1]"""
        # _sigmoid는 private이지만 공개 메서드로 간접 테스트
        self.scaler.train([0.1, 0.9], [0.0, 1.0])
        for conf in [0.0, 0.5, 1.0]:
            result = self.scaler.calibrate(conf)
            self.assertGreaterEqual(result, 0.0)
            self.assertLessEqual(result, 1.0)

    def test_singleton(self):
        """싱글톤"""
        s1 = get_platt_scaler()
        s2 = get_platt_scaler()
        self.assertIs(s1, s2)
        reset_calibration()


class HistogramBinningTests(unittest.TestCase):
    """HistogramBinning 클래스 테스트"""

    def setUp(self):
        self.binning = HistogramBinning(num_bins=5)

    def test_untrained_calibrate_returns_original(self):
        """학습되지 않으면 원본 값 반환"""
        result = self.binning.calibrate(0.7)
        self.assertEqual(result, 0.7)

    def test_train_and_calibrate(self):
        """학습 후 보정"""
        raw_confs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        accs = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0]
        self.binning.train(raw_confs, accs)
        self.assertTrue(self.binning._trained)

        result = self.binning.calibrate(0.85)
        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)

    def test_calibrate_batch(self):
        """일괄 보정"""
        self.binning.train([0.1, 0.9], [0.0, 1.0])
        results = self.binning.calibrate_batch([0.2, 0.8])
        self.assertEqual(len(results), 2)

    def test_singleton(self):
        """싱글톤"""
        b1 = get_histogram_binning(num_bins=10)
        b2 = get_histogram_binning(num_bins=10)
        self.assertIs(b1, b2)
        reset_calibration()


class CalculateEcetests(unittest.TestCase):
    """calculate_ece 함수 테스트"""

    def test_perfect_calibration(self):
        """완벽한 보정은 ECE=0 (신뢰도와 정확도가 동일한 값)"""
        # 신뢰도와 정확도가 동일한 값을 사용하면 ECE=0
        confs = [0.0, 0.0, 1.0, 1.0]
        accs = [0.0, 0.0, 1.0, 1.0]
        ece = calculate_ece(confs, accs, num_bins=2)
        self.assertAlmostEqual(ece, 0.0, places=5)

    def test_worst_calibration(self):
        """최악의 보정은 높은 ECE"""
        confs = [0.9, 0.9, 0.1, 0.1]
        accs = [0.0, 0.0, 1.0, 1.0]
        ece = calculate_ece(confs, accs, num_bins=2)
        self.assertGreater(ece, 0.5)

    def test_empty_input(self):
        """빈 입력은 ECE=0"""
        ece = calculate_ece([], [], num_bins=10)
        self.assertEqual(ece, 0.0)

    def test_single_bin(self):
        """하나의 빈"""
        confs = [0.3, 0.4, 0.5]
        accs = [0.0, 1.0, 1.0]
        ece = calculate_ece(confs, accs, num_bins=1)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)


if __name__ == "__main__":
    unittest.main()
#!/usr/bin/env python3
"""온도 스케일링 신뢰도 보정기(TemperatureScalingCalibrator) 단위 테스트.

순수 Python 기반, 외부 라이브러리 미사용(NumPy 미사용).
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.temperature_scaling_calibration import (
    TemperatureScalingCalibrator,
    CalibrationResult,
    calculate_ece,
    get_temperature_scaling_calibrator,
    reset_temperature_scaling_calibrator,
)


class TemperatureScalingCalibratorTests(unittest.TestCase):
    """TemperatureScalingCalibrator 클래스 테스트"""

    def setUp(self):
        self.calibrator = TemperatureScalingCalibrator()

    def test_initialization(self):
        """초기화"""
        self.assertEqual(self.calibrator.temperature, 1.0)
        self.assertFalse(self.calibrator._trained)

    def test_untrained_calibrate_returns_original(self):
        """학습되지 않으면 원본 값 반환"""
        result = self.calibrator.calibrate(0.7)
        self.assertEqual(result, 0.7)

    def test_train_and_calibrate(self):
        """학습 후 보정"""
        # 낮은 로그릿은 부정확, 높은 로그릿은 정확
        logits = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
        labels = [0, 0, 0, 1, 1, 1]
        self.calibrator.train(logits, labels)
        self.assertTrue(self.calibrator._trained)

        # 0.5 신뢰도는 보정 후 중간값 근처
        cal_05 = self.calibrator.calibrate(0.5)
        self.assertGreaterEqual(cal_05, 0.0)
        self.assertLessEqual(cal_05, 1.0)

    def test_calibrate_range(self):
        """보정 결과 범위는 [0, 1]"""
        self.calibrator.train([-2.0, 2.0], [0, 1])
        for conf in [0.0, 0.1, 0.5, 0.9, 1.0]:
            result = self.calibrator.calibrate(conf)
            self.assertGreaterEqual(result, 0.0)
            self.assertLessEqual(result, 1.0)

    def test_calibrate_batch(self):
        """일괄 보정"""
        self.calibrator.train([-2.0, 2.0], [0, 1])
        results = self.calibrator.calibrate_batch([0.2, 0.8])
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertGreaterEqual(r, 0.0)
            self.assertLessEqual(r, 1.0)

    def test_temperature_greater_than_zero(self):
        """온도는 항상 양수"""
        self.calibrator.train([-2.0, 2.0], [0, 1])
        self.assertGreater(self.calibrator.temperature, 0.0)

    def test_singleton(self):
        """싱글톤"""
        c1 = get_temperature_scaling_calibrator()
        c2 = get_temperature_scaling_calibrator()
        self.assertIs(c1, c2)
        reset_temperature_scaling_calibrator()


class CalculateEcetests(unittest.TestCase):
    """calculate_ece 함수 테스트"""

    def test_perfect_calibration(self):
        """완벽한 보정은 ECE=0"""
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


if __name__ == '__main__':
    unittest.main()
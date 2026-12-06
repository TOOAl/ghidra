#!/usr/bin/env python3
"""NSMC 극성 분석 모델(NSMCPolarityModel) 단위 테스트 (P3-3: 코어 모듈 테스트).

외부 라이브러리 미사용. 순수 Python 기반 감성 분석 로직을 검증한다.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.nsmc_polarity_model import (
    NSMCModelInfo,
    NSMCPolarityModel,
    get_nsmc_model,
    classify_text,
)


class NSMCModelInfoTests(unittest.TestCase):
    """NSMCModelInfo 데이터 클래스 테스트"""

    def test_creation(self):
        """모델 정보 생성"""
        info = NSMCModelInfo(
            input_dim=761,
            hidden_dim=128,
            dataset='NSMC',
            license='CC BY-SA',
            sharealike_obligation=True,
            train_samples=10000,
            test_samples=1000,
            epochs=5,
            learning_rate=0.01,
            train_accuracy=0.85,
            test_accuracy=0.82,
            training_time_seconds=120.0,
            vocab_size=500,
            notes='테스트 모델',
        )
        self.assertEqual(info.input_dim, 761)
        self.assertEqual(info.hidden_dim, 128)
        self.assertEqual(info.dataset, 'NSMC')


class NSMCPolarityModelTests(unittest.TestCase):
    """NSMCPolarityModel 클래스 테스트"""

    def setUp(self):
        self.model = NSMCPolarityModel(seed=42)

    def test_initialization(self):
        """초기화"""
        self.assertEqual(self.model.input_dim, 761)
        self.assertEqual(self.model.hidden_dim, 128)
        self.assertEqual(self.model.output_dim, 2)
        self.assertEqual(self.model.seed, 42)
        self.assertEqual(self.model.updates, 0)
        self.assertIsInstance(self.model.w, list)
        self.assertIsInstance(self.model.v, list)

    def test_extract_features(self):
        """특성 추출"""
        features = self.model.extract_features('이 영화는 정말 좋았습니다.')
        self.assertIsInstance(features, list)
        self.assertGreater(len(features), 0)
        for f in features:
            self.assertIsInstance(f, float)

    def test_predict_proba(self):
        """확률 예측"""
        features = self.model.extract_features('이 영화는 정말 좋았습니다.')
        probs = self.model.predict_proba(features)
        self.assertEqual(len(probs), 2)
        self.assertGreaterEqual(probs[0], 0.0)
        self.assertLessEqual(probs[0], 1.0)
        self.assertGreaterEqual(probs[1], 0.0)
        self.assertLessEqual(probs[1], 1.0)
        # 확률 합이 1에 가까워야 함 (softmax)
        self.assertAlmostEqual(probs[0] + probs[1], 1.0, places=4)

    def test_predict(self):
        """클래스 예측"""
        features = self.model.extract_features('이 영화는 정말 좋았습니다.')
        pred = self.model.predict(features)
        self.assertIn(pred, (0, 1))

    def test_classify_with_vocab(self):
        """vocab 설정 후 분류 테스트"""
        self.model.set_vocab(['좋다', '나쁘다', '영화', '감동적', '실망'])
        result = self.model.classify('이 영화는 정말 좋았고 감동적이었습니다.')
        self.assertIn('label', result)
        self.assertIn('confidence', result)
        self.assertIn('probability', result)
        self.assertIn(result['label'], ('positive', 'negative'))
        self.assertGreaterEqual(result['confidence'], 0.0)
        self.assertLessEqual(result['confidence'], 1.0)
        self.assertEqual(len(result['probability']), 2)

    def test_get_info(self):
        """모델 정보 조회"""
        info = self.model.get_info()
        self.assertIn('input_dim', info)
        self.assertIn('hidden_dim', info)
        self.assertIn('output_dim', info)
        self.assertIn('updates', info)
        self.assertEqual(info['input_dim'], 761)
        self.assertEqual(info['hidden_dim'], 128)

    def test_deterministic_same_seed(self):
        """동일한 시드로 동일한 결과"""
        model1 = NSMCPolarityModel(seed=42)
        model2 = NSMCPolarityModel(seed=42)
        model1.set_vocab(['좋다', '나쁘다', '영화'])
        model2.set_vocab(['좋다', '나쁘다', '영화'])
        result1 = model1.classify('이 영화는 좋았습니다.')
        result2 = model2.classify('이 영화는 좋았습니다.')
        self.assertEqual(result1['label'], result2['label'])
        self.assertEqual(result1['probability'], result2['probability'])


class GlobalModelTests(unittest.TestCase):
    """전역 모델 함수 테스트"""

    def test_get_nsmc_model_singleton(self):
        """전역 모델 싱글톤"""
        model1 = get_nsmc_model()
        model2 = get_nsmc_model()
        self.assertIs(model1, model2)


if __name__ == '__main__':
    unittest.main()
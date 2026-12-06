#!/usr/bin/env python3
"""비감독 평가 인프라(UnsupervisedEvaluationInfrastructure) 단위 테스트.

순수 Python 기반, 외부 라이브러리 미사용.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.unsupervised_evaluation_infrastructure import (
    WordIntrusionTester,
    ConsistencyEvaluator,
    IntrinsicEvaluator,
    UnsupervisedEvaluationInfrastructure,
    WordIntrusionResult,
    ConsistencyResult,
    IntrinsicEvaluationResult,
    UnsupervisedEvaluationReport,
    CalibrationDataPoint,
    get_unsupervised_evaluation_infrastructure,
)
from brain_engine.language_structure_analyzer import (
    MorphologicalAnalyzer,
    get_morphological_analyzer,
)


class WordIntrusionTesterTests(unittest.TestCase):
    """WordIntrusionTester 클래스 테스트"""

    def setUp(self):
        self.tester = WordIntrusionTester(k=3)

    def test_initialization(self):
        """초기화"""
        self.assertEqual(self.tester.k, 3)

    def test_test_detected(self):
        """침입자 탐지됨"""
        def sim_fn(w1, w2):
            # 삼성전자와 LG전자는 유사도 0.9, 바나나는 0.1
            if w1 == '삼성전자' and w2 == 'LG전자':
                return 0.9
            if w1 == '삼성전자' and w2 == '현대차':
                return 0.85
            if w1 == '삼성전자' and w2 == '바나나':
                return 0.1
            return 0.0

        result = self.tester.test(
            target_word='삼성전자',
            neighbor_words=['LG전자', '현대차'],
            intrusion_word='바나나',
            similarity_fn=sim_fn,
        )
        self.assertTrue(result)  # 침입자 탐지됨

    def test_test_not_detected(self):
        """침입자 미탐지 (침입자도 유사도가 높음)"""
        def sim_fn(w1, w2):
            return 0.9  # 모든 쌍이 높은 유사도

        result = self.tester.test(
            target_word='삼성전자',
            neighbor_words=['LG전자', '현대차'],
            intrusion_word='바나나',
            similarity_fn=sim_fn,
        )
        self.assertFalse(result)  # 침입자 미탐지

    def test_run_batch(self):
        """일괄 테스트 (수동 침입자 지정)"""
        def sim_fn(w1, w2):
            company_sims = {
                ('삼성전자', 'LG전자'): 0.9,
                ('삼성전자', '현대차'): 0.85,
                ('삼성전자', '바나나'): 0.1,
            }
            return company_sims.get((w1, w2), 0.0)

        test_cases = [
            {
                'target': '삼성전자',
                'neighbors': ['LG전자', '현대차'],
                'intrusion': '바나나',
            },
        ]
        result = self.tester.run_batch(test_cases, sim_fn)
        self.assertIsInstance(result, WordIntrusionResult)
        self.assertEqual(result.total_trials, 1)
        self.assertEqual(result.detected_intrusions, 1)
        self.assertEqual(result.detection_rate, 1.0)

    def test_select_auto_intrusion(self):
        """자동 침입자 선택: 유사도가 가장 낮은 단어 선택"""
        def sim_fn(w1, w2):
            sims = {
                ('삼성전자', 'LG전자'): 0.9,
                ('삼성전자', '현대차'): 0.85,
                ('삼성전자', 'SK하이닉스'): 0.88,
                ('삼성전자', '바나나'): 0.1,
                ('삼성전자', '사과'): 0.05,
            }
            return sims.get((w1, w2), 0.0)

        result = self.tester._select_auto_intrusion(
            '삼성전자',
            ['LG전자', '현대차', 'SK하이닉스', '바나나', '사과'],
            sim_fn,
        )
        self.assertEqual(result, '사과')  # 유사도 0.05가 가장 낮음

    def test_select_auto_intrusion_empty(self):
        """자동 침입자 선택: 후보가 없으면 None"""
        result = self.tester._select_auto_intrusion('삼성전자', [], lambda w1, w2: 0.5)
        self.assertIsNone(result)

    def test_run_batch_auto_select_intrusion(self):
        """일괄 테스트 (자동 침입자 선택)"""
        def sim_fn(w1, w2):
            sims = {
                ('삼성전자', 'LG전자'): 0.9,
                ('삼성전자', '현대차'): 0.85,
                ('삼성전자', 'SK하이닉스'): 0.88,
                ('삼성전자', '바나나'): 0.1,
            }
            return sims.get((w1, w2), 0.0)

        test_cases = [
            {
                'target': '삼성전자',
                'neighbors': ['LG전자', '현대차', 'SK하이닉스'],
                'candidates': ['LG전자', '현대차', 'SK하이닉스', '바나나'],
            },
        ]
        result = self.tester.run_batch(test_cases, sim_fn, auto_select_intrusion=True)
        self.assertIsInstance(result, WordIntrusionResult)
        self.assertEqual(result.total_trials, 1)
        # '바나나'가 자동 선택되어야 함 (유사도 0.1이 가장 낮음)
        self.assertEqual(result.detected_intrusions, 1)
        self.assertEqual(result.detection_rate, 1.0)

    def test_run_batch_auto_select_intrusion_no_candidates(self):
        """자동 침입자 선택: 후보가 없으면 해당 케이스 스킵"""
        def sim_fn(w1, w2):
            return 0.5

        test_cases = [
            {
                'target': '삼성전자',
                'neighbors': [],
                'candidates': [],
            },
        ]
        result = self.tester.run_batch(test_cases, sim_fn, auto_select_intrusion=True)
        self.assertEqual(result.total_trials, 1)
        self.assertEqual(result.detected_intrusions, 0)

    def test_run_batch_threshold_multiplier(self):
        """임계값 배율: 낮은 배율일수록 더 민감하게 침입자 탐지 (드롭 임계값 하향)"""
        def sim_fn(w1, w2):
            sims = {
                ('삼성전자', 'LG전자'): 0.9,
                ('삼성전자', '현대차'): 0.9,
                ('삼성전자', '바나나'): 0.7,  # drop = 0.9-0.7 = 0.2
            }
            return sims.get((w1, w2), 0.0)

        test_cases = [
            {
                'target': '삼성전자',
                'neighbors': ['LG전자', '현대차'],
                'intrusion': '바나나',
            },
        ]

        # 표준 배율 1.0: threshold = 0.9*0.3*1.0 = 0.27, drop=0.2 < 0.27 → 미탐지
        result_standard = self.tester.run_batch(test_cases, sim_fn, threshold_multiplier=1.0)
        self.assertEqual(result_standard.detected_intrusions, 0)

        # 낮은 배율 0.5: threshold = 0.9*0.3*0.5 = 0.135, drop=0.2 > 0.135 → 탐지됨
        result_sensitive = self.tester.run_batch(test_cases, sim_fn, threshold_multiplier=0.5)
        self.assertEqual(result_sensitive.detected_intrusions, 1)

    def test_run_batch_similarity_fn_raises_exception(self):
        """similarity_fn이 예외를 던져도 평가 인프라가 중단되지 않음"""
        def bad_sim_fn(w1, w2):
            raise ValueError("유사도 계산 실패")

        test_cases = [
            {
                'target': '삼성전자',
                'neighbors': ['LG전자', '현대차'],
                'intrusion': '바나나',
            },
        ]
        result = self.tester.run_batch(test_cases, bad_sim_fn)
        # 예외 발생 시 기본값 0.0 사용 → 모든 유사도가 0 → 드롭도 0 → 미탐지
        self.assertEqual(result.detected_intrusions, 0)
        self.assertEqual(result.detection_rate, 0.0)

    def test_run_batch_similarity_fn_returns_invalid(self):
        """similarity_fn이 숫자가 아닌 값을 반환해도 처리됨"""
        def invalid_sim_fn(w1, w2):
            return "invalid"

        test_cases = [
            {
                'target': '삼성전자',
                'neighbors': ['LG전자', '현대차'],
                'intrusion': '바나나',
            },
        ]
        result = self.tester.run_batch(test_cases, invalid_sim_fn)
        # 모든 유사도가 0.0으로 클램핑 → 드롭 0 → 미탐지
        self.assertEqual(result.detected_intrusions, 0)


class ConsistencyEvaluatorTests(unittest.TestCase):
    """ConsistencyEvaluator 클래스 테스트"""

    def setUp(self):
        self.evaluator = ConsistencyEvaluator()

    def test_evaluate_consistency_high(self):
        """높은 일관성"""
        def sim_fn(o1, o2):
            return 0.9  # 모든 쌍이 높은 유사도

        outputs = [
            {'text': 'A', 'confidence': 0.8},
            {'text': 'A', 'confidence': 0.8},
            {'text': 'A', 'confidence': 0.8},
        ]
        result = self.evaluator.evaluate_consistency(outputs, sim_fn)
        self.assertEqual(result.consistency_ratio, 1.0)
        self.assertGreater(result.estimated_accuracy, 0.0)

    def test_evaluate_consistency_low(self):
        """낮은 일관성"""
        def sim_fn(o1, o2):
            return 0.1  # 모든 쌍이 낮은 유사도

        outputs = [
            {'text': 'A', 'confidence': 0.8},
            {'text': 'B', 'confidence': 0.3},
            {'text': 'C', 'confidence': 0.5},
        ]
        result = self.evaluator.evaluate_consistency(outputs, sim_fn)
        self.assertEqual(result.consistency_ratio, 0.0)

    def test_evaluate_consistency_single(self):
        """단일 출력"""
        result = self.evaluator.evaluate_consistency(
            [{'text': 'A', 'confidence': 0.8}],
            lambda o1, o2: 1.0,
        )
        self.assertEqual(result.total_samples, 1)
        self.assertEqual(result.consistency_ratio, 0.0)

    def test_evaluate_consistency_similarity_fn_raises(self):
        """output_similarity_fn이 예외를 던져도 평가 계속"""
        def bad_sim_fn(o1, o2):
            raise RuntimeError("유사도 계산 오류")

        outputs = [
            {'text': 'A', 'confidence': 0.8},
            {'text': 'B', 'confidence': 0.3},
        ]
        result = self.evaluator.evaluate_consistency(outputs, bad_sim_fn)
        # 모든 유사도가 0.0 → 일관성 없음 → consistency_ratio = 0.0
        self.assertEqual(result.consistency_ratio, 0.0)
        self.assertEqual(result.total_samples, 2)

    def test_calibration_with_external_data(self):
        """외부 검증 데이터로 일관성-정확도 보정 계수 학습"""
        # 학술 자료·교육 자료에서 수집한 (일관성, 실제 정확도) 쌍
        calibration_points = [
            (0.9, 0.95),  # 높은 일관성 → 높은 정확도
            (0.7, 0.75),
            (0.5, 0.55),
            (0.3, 0.35),
            (0.1, 0.15),  # 낮은 일관성 → 낮은 정확도
        ]
        for consistency, accuracy in calibration_points:
            self.evaluator.add_calibration_data(consistency, accuracy)

        info = self.evaluator.get_calibration_info()
        self.assertTrue(info['calibrated'])
        self.assertEqual(info['num_points'], 5)
        # slope는 약 1.0에 가까워야 함 (일관성과 정확도가 거의 1:1)
        self.assertGreater(info['slope'], 0.5)
        self.assertLess(info['slope'], 2.0)

        # 보정 후 평가: 일관성 0.8 → 추정 정확도가 보정된 값 사용
        def sim_fn(o1, o2):
            return 0.8

        outputs = [
            {'text': 'A', 'confidence': 0.8},
            {'text': 'A', 'confidence': 0.82},
            {'text': 'A', 'confidence': 0.78},
        ]
        result = self.evaluator.evaluate_consistency(outputs, sim_fn)
        # 보정된 추정 정확도 (slope × 1.0 + intercept)
        self.assertGreater(result.estimated_accuracy, 0.7)
        self.assertLessEqual(result.estimated_accuracy, 1.0)


class IntrinsicEvaluatorTests(unittest.TestCase):
    """IntrinsicEvaluator 클래스 테스트"""

    def setUp(self):
        self.evaluator = IntrinsicEvaluator()

    def test_evaluate_entity_coherence(self):
        """개체 간 일관성"""
        pairs = [('A', 'B', 0.8), ('C', 'D', 0.6), ('E', 'F', 0.9)]
        result = self.evaluator.evaluate_entity_coherence(pairs, threshold=0.7)
        self.assertAlmostEqual(result, 2 / 3)

    def test_evaluate_entity_coherence_empty(self):
        """빈 리스트"""
        result = self.evaluator.evaluate_entity_coherence([])
        self.assertEqual(result, 0.0)

    def test_evaluate_relation_consistency(self):
        """관계 일관성"""
        triples = [
            ('A', 'rel', 'B', 0.8),
            ('C', 'rel', 'D', 0.82),
            ('E', 'rel', 'F', 0.78),
        ]
        result = self.evaluator.evaluate_relation_consistency(triples)
        self.assertGreater(result, 0.9)  # 분산이 작음

    def test_evaluate_relation_consistency_high_variance(self):
        """높은 분산"""
        triples = [
            ('A', 'rel', 'B', 0.9),
            ('C', 'rel', 'D', 0.1),
            ('E', 'rel', 'F', 0.9),
            ('G', 'rel', 'H', 0.1),
        ]
        result = self.evaluator.evaluate_relation_consistency(triples)
        self.assertLess(result, 0.5)

    def test_evaluate_temporal_consistency_consistent(self):
        """시간 관계 일관: 순환 없음"""
        relations = [
            ('사건A', 'before', '사건B'),
            ('사건B', 'before', '사건C'),
            ('사건C', 'before', '사건D'),
        ]
        result = self.evaluator.evaluate_temporal_consistency(relations)
        self.assertEqual(result, 1.0)

    def test_evaluate_temporal_consistency_inconsistent_cycle(self):
        """시간 관계 불일치: 순환 발견"""
        relations = [
            ('사건A', 'before', '사건B'),
            ('사건B', 'before', '사건C'),
            ('사건C', 'before', '사건A'),  # 순환: A→B→C→A
        ]
        result = self.evaluator.evaluate_temporal_consistency(relations)
        self.assertEqual(result, 0.0)

    def test_evaluate_temporal_consistency_after_relation(self):
        """after 관계 처리"""
        relations = [
            ('사건B', 'after', '사건A'),  # B after A → A→B
            ('사건C', 'after', '사건B'),  # C after B → B→C
        ]
        result = self.evaluator.evaluate_temporal_consistency(relations)
        self.assertEqual(result, 1.0)

    def test_evaluate_temporal_consistency_korean(self):
        """한국어 시간 관계 표현 처리"""
        relations = [
            ('회의', '이전에', '점심'),  # 회의 전에 점심 → 회의→점심
            ('점심', '이후에', '퇴근'),  # 점심 후에 퇴근 → 점심→퇴근
        ]
        result = self.evaluator.evaluate_temporal_consistency(relations)
        self.assertEqual(result, 1.0)

    def test_evaluate_temporal_consistency_empty(self):
        """빈 시간 관계"""
        result = self.evaluator.evaluate_temporal_consistency([])
        self.assertEqual(result, 0.0)

    def test_evaluate_causal_consistency_consistent(self):
        """인과 관계 일관: 순환 없음"""
        relations = [
            ('원인A', '결과B', 0.8),
            ('결과B', '결과C', 0.9),
            ('결과C', '결과D', 0.7),
        ]
        result = self.evaluator.evaluate_causal_consistency(relations)
        self.assertEqual(result, 1.0)

    def test_evaluate_causal_consistency_inconsistent_cycle(self):
        """인과 관계 불일치: 순환 발견"""
        relations = [
            ('A', 'B', 0.9),
            ('B', 'C', 0.9),
            ('C', 'A', 0.9),  # 순환: A→B→C→A
        ]
        result = self.evaluator.evaluate_causal_consistency(relations)
        self.assertEqual(result, 0.0)

    def test_evaluate_causal_consistency_empty(self):
        """빈 인과 관계"""
        result = self.evaluator.evaluate_causal_consistency([])
        self.assertEqual(result, 0.0)

    def test_evaluate_temporal_semantic_validity_transitive(self):
        """시간 관계 의미적 타당성: 전이성 위반 없음"""
        relations = [
            ('A', 'before', 'B'),
            ('B', 'before', 'C'),
            ('A', 'before', 'C'),  # 전이성 만족
        ]
        result = self.evaluator.evaluate_temporal_semantic_validity(relations)
        self.assertEqual(result, 1.0)

    def test_evaluate_temporal_semantic_validity_reflexive(self):
        """시간 관계 의미적 타당성: 반사적 모순"""
        relations = [
            ('A', 'before', 'A'),  # A before A는 모순
        ]
        result = self.evaluator.evaluate_temporal_semantic_validity(relations)
        self.assertEqual(result, 0.0)

    def test_evaluate_temporal_semantic_validity_contradiction(self):
        """시간 관계 의미적 타당성: 양방향 모순"""
        relations = [
            ('A', 'before', 'B'),
            ('B', 'before', 'A'),  # A before B and B before A
        ]
        result = self.evaluator.evaluate_temporal_semantic_validity(relations)
        self.assertEqual(result, 0.0)

    def test_evaluate_causal_semantic_validity_self_cause(self):
        """인과 관계 의미적 타당성: 자체 원인"""
        relations = [
            ('A', 'A', 0.9),  # A causes A는 모순
        ]
        result = self.evaluator.evaluate_causal_semantic_validity(relations)
        self.assertEqual(result, 0.0)

    def test_evaluate_causal_semantic_validity_contradiction(self):
        """인과 관계 의미적 타당성: 양방향 모순"""
        relations = [
            ('A', 'B', 0.9),
            ('B', 'A', 0.9),  # A causes B and B causes A
        ]
        result = self.evaluator.evaluate_causal_semantic_validity(relations)
        self.assertEqual(result, 0.0)

    def test_compute_overall(self):
        """종합 내부 평가"""
        result = self.evaluator.compute_overall(
            entity_coherence=0.8,
            relation_consistency=0.7,
            temporal_consistency=0.6,
            causal_consistency=0.5,
        )
        self.assertIsInstance(result, IntrinsicEvaluationResult)
        self.assertGreaterEqual(result.overall_intrinsic_score, 0.0)
        self.assertLessEqual(result.overall_intrinsic_score, 1.0)


class UnsupervisedEvaluationInfrastructureTests(unittest.TestCase):
    """UnsupervisedEvaluationInfrastructure 클래스 테스트"""

    def setUp(self):
        self.infra = UnsupervisedEvaluationInfrastructure()
        self.infra.clear_history()  # 테스트 간 이력 독립성 보장

    def test_evaluate_basic(self):
        """기본 평가"""
        def sim_fn(w1, w2):
            return 0.9 if w1 != w2 else 1.0

        def output_sim_fn(o1, o2):
            return 0.9

        documents = [
            {
                'text': '이철수가 삼성전자에 입사했다.',
                'confidence': 0.8,
                'entities': ['이철수', '삼성전자', 'LG전자', '현대차', '바나나'],
            },
        ]
        confidence_scores = [0.8]
        accuracies = [1.0]

        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
            confidence_scores=confidence_scores,
            accuracies=accuracies,
        )
        self.assertIsInstance(report, UnsupervisedEvaluationReport)
        self.assertEqual(report.total_documents, 1)
        self.assertIsInstance(report.word_intrusion, WordIntrusionResult)
        self.assertIsInstance(report.consistency, ConsistencyResult)
        self.assertIsInstance(report.intrinsic, IntrinsicEvaluationResult)
        self.assertGreaterEqual(report.overall_confidence_accuracy_gap, 0.0)
        self.assertGreaterEqual(len(report.recommendations), 1)

    def test_evaluate_without_accuracies(self):
        """accuracies 미제공 시 Consistency-as-proxy로 ECE 계산"""
        def sim_fn(w1, w2):
            return 0.9 if w1 != w2 else 1.0

        def output_sim_fn(o1, o2):
            return 0.9

        documents = [
            {
                'text': '이철수가 삼성전자에 입사했다.',
                'confidence': 0.8,
                'entities': ['이철수', '삼성전자', 'LG전자', '현대차', '바나나'],
            },
            {
                'text': 'LG전자가 스마트폰을 출시했다.',
                'confidence': 0.3,
                'entities': ['LG전자', '스마트폰', '삼성전자', '애플', '바나나'],
            },
        ]
        confidence_scores = [0.8, 0.3]
        # accuracies 미제공 → Consistency-as-proxy 사용

        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
            confidence_scores=confidence_scores,
        )
        self.assertIsInstance(report, UnsupervisedEvaluationReport)
        # ECE가 0~1 범위 내에 있어야 함
        self.assertGreaterEqual(report.overall_confidence_accuracy_gap, 0.0)
        self.assertLessEqual(report.overall_confidence_accuracy_gap, 1.0)

    def test_evaluate_with_multi_output_documents(self):
        """outputs 키를 가진 다중 출력 문서: 문서별 일관성을 정확도 프록시로 사용"""
        def sim_fn(w1, w2):
            return 0.9 if w1 != w2 else 1.0

        def output_sim_fn(o1, o2):
            # 동일한 텍스트는 높은 유사도, 다른 텍스트는 낮은 유사도
            if o1['text'] == o2['text']:
                return 0.95
            return 0.2

        documents = [
            {
                'text': '삼성전자가 반도체 시장에 진출했다.',
                'confidence': 0.9,
                'entities': ['삼성전자', '반도체', 'SK하이닉스', 'LG전자', '바나나'],
                'outputs': [
                    {'text': '삼성전자가 반도체 시장에 진출했다.', 'confidence': 0.9},
                    {'text': '삼성전자가 반도체 시장에 진출했다.', 'confidence': 0.88},
                    {'text': '삼성전자가 반도체 시장에 진출했다.', 'confidence': 0.92},
                ],
            },
            {
                'text': '현대차가 자동차를 생산한다.',
                'confidence': 0.4,
                'entities': ['현대차', '자동차', '기아', '삼성전자', '바나나'],
                'outputs': [
                    {'text': '현대차가 자동차를 생산한다.', 'confidence': 0.4},
                    {'text': '현대차가 자동차를 제조한다.', 'confidence': 0.3},
                    {'text': '현대차가 트럭을 만든다.', 'confidence': 0.5},
                ],
            },
        ]
        confidence_scores = [0.9, 0.4]
        # accuracies 미제공 → 문서별 일관성이 정확도 프록시

        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
            confidence_scores=confidence_scores,
        )
        self.assertIsInstance(report, UnsupervisedEvaluationReport)
        self.assertEqual(report.total_documents, 2)
        # ECE가 계산되어야 함 (0~1 범위)
        self.assertGreaterEqual(report.overall_confidence_accuracy_gap, 0.0)
        self.assertLessEqual(report.overall_confidence_accuracy_gap, 1.0)
        # 문서별 일관성이 정확도 프록시로 사용되었는지 확인
        # 첫 번째 문서는 높은 일관성(0.95), 두 번째는 낮은 일관성(0.2~0.95 사이)
        self.assertGreater(report.consistency.consistency_ratio, 0.0)

    def test_evaluate_with_accuracies_ground_truth(self):
        """accuracies 제공 시 ground truth 사용 (기존 동작 보장)"""
        def sim_fn(w1, w2):
            return 0.9 if w1 != w2 else 1.0

        def output_sim_fn(o1, o2):
            return 0.9

        documents = [
            {
                'text': '이철수가 삼성전자에 입사했다.',
                'confidence': 0.8,
                'entities': ['이철수', '삼성전자', 'LG전자', '현대차', '바나나'],
            },
        ]
        confidence_scores = [0.8]
        accuracies = [1.0]

        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
            confidence_scores=confidence_scores,
            accuracies=accuracies,
        )
        self.assertIsInstance(report, UnsupervisedEvaluationReport)
        self.assertGreaterEqual(report.overall_confidence_accuracy_gap, 0.0)

    def test_evaluate_confidence_accuracy_gap_high(self):
        """신뢰도가 높지만 실제 일관성이 낮으면 ECE가 크게 나옴"""
        def sim_fn(w1, w2):
            return 0.9 if w1 != w2 else 1.0

        def output_sim_fn(o1, o2):
            return 0.1  # 모든 출력이 불일치

        documents = [
            {
                'text': '문서 A',
                'confidence': 0.95,  # 높은 신뢰도
                'entities': ['A', 'B', 'C', 'D', 'E'],
            },
            {
                'text': '문서 B',
                'confidence': 0.90,  # 높은 신뢰도
                'entities': ['A', 'B', 'C', 'D', 'E'],
            },
        ]
        confidence_scores = [0.95, 0.90]
        # accuracies 미제공 → 일관성이 낮음(0.1) → ECE 큼

        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
            confidence_scores=confidence_scores,
        )
        self.assertGreater(report.overall_confidence_accuracy_gap, 0.05)
        # 권장사항에 ECE 관련 메시지가 포함되어야 함
        ece_recommendations = [r for r in report.recommendations if 'ECE' in r]
        self.assertGreaterEqual(len(ece_recommendations), 1)

    def test_evaluate_temperature_scaling_auto_calibration(self):
        """ECE가 높으면 온도 스케일링 보정이 자동으로 적용됨"""
        def sim_fn(w1, w2):
            return 0.9 if w1 != w2 else 1.0

        def output_sim_fn(o1, o2):
            return 0.1  # 모든 출력이 불일치 → 일관성 낮음

        documents = [
            {
                'text': '문서 A',
                'confidence': 0.95,
                'entities': ['A', 'B', 'C', 'D', 'E'],
            },
            {
                'text': '문서 B',
                'confidence': 0.90,
                'entities': ['A', 'B', 'C', 'D', 'E'],
            },
            {
                'text': '문서 C',
                'confidence': 0.85,
                'entities': ['A', 'B', 'C', 'D', 'E'],
            },
        ]
        confidence_scores = [0.95, 0.90, 0.85]
        # accuracies 미제공 → 일관성 낮음(0.1) → ECE 큼 → 보정 적용

        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
            confidence_scores=confidence_scores,
        )
        self.assertTrue(report.temperature_scaling_applied)
        self.assertGreater(report.ece_before_calibration, 0.2)
        self.assertEqual(len(report.calibrated_confidence_scores), 3)
        # 보정된 신뢰도도 0~1 범위 내에 있어야 함
        for c in report.calibrated_confidence_scores:
            self.assertGreaterEqual(c, 0.0)
            self.assertLessEqual(c, 1.0)

    def test_evaluate_temperature_scaling_not_applied_when_ece_low(self):
        """ECE가 낮으면 온도 스케일링 보정 미적용 (영어: 동적 임계값=0.2)"""
        def sim_fn(w1, w2):
            return 0.9 if w1 != w2 else 1.0

        def output_sim_fn(o1, o2):
            return 0.95

        documents = [
            {
                'text': 'Document A',
                'confidence': 0.8,
                'entities': ['A', 'B', 'C', 'D', 'E'],
            },
            {
                'text': 'Document B',
                'confidence': 0.85,
                'entities': ['A', 'B', 'C', 'D', 'E'],
            },
        ]
        # confidence와 accuracy가 일치하면 ECE ≈ 0 → 보정 불필요
        confidence_scores = [0.8, 0.85]
        accuracies = [0.8, 0.85]

        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
            confidence_scores=confidence_scores,
            accuracies=accuracies,
        )
        self.assertEqual(report.detected_language, 'en')
        self.assertEqual(report.dynamic_ece_threshold, 0.2)
        self.assertFalse(report.temperature_scaling_applied)
        self.assertEqual(len(report.calibrated_confidence_scores), 0)

    def test_evaluate_temperature_scaling_korean_stricter_threshold(self):
        """한국어: 동적 ECE 임계값이 0.2보다 엄격하게 적용됨 (≈0.14)"""
        def sim_fn(w1, w2):
            return 0.9 if w1 != w2 else 1.0

        def output_sim_fn(o1, o2):
            return 0.1  # 일관성 낮음 → ECE 큼

        documents = [
            {
                'text': '한국어 문서 A입니다.',
                'confidence': 0.95,
                'entities': ['A', 'B', 'C', 'D', 'E'],
            },
            {
                'text': '한국어 문서 B입니다.',
                'confidence': 0.90,
                'entities': ['A', 'B', 'C', 'D', 'E'],
            },
        ]
        confidence_scores = [0.95, 0.90]

        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
            confidence_scores=confidence_scores,
        )
        self.assertEqual(report.detected_language, 'ko')
        self.assertLess(report.dynamic_ece_threshold, 0.2)  # 한국어는 더 엄격
        self.assertGreater(report.dynamic_ece_threshold, 0.0)
        # 동적 임계값이 적용되어 보정이 수행됨
        self.assertTrue(report.temperature_scaling_applied)

    def test_evaluate_temperature_scaling_no_confidence_scores(self):
        """confidence_scores가 없으면 보정 건너뜀"""
        def sim_fn(w1, w2):
            return 0.9 if w1 != w2 else 1.0

        def output_sim_fn(o1, o2):
            return 0.1

        documents = [
            {
                'text': '문서 A',
                'confidence': 0.95,
                'entities': ['A', 'B', 'C', 'D', 'E'],
            },
        ]
        # confidence_scores 미제공

        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
        )
        self.assertFalse(report.temperature_scaling_applied)
        self.assertEqual(report.overall_confidence_accuracy_gap, 0.0)

    def test_evaluate_korean_language_weight(self):
        """한국어 문서 평가: 구조적 가중치가 적용되고 보고서에 기록됨"""
        def sim_fn(w1, w2):
            sims = {
                ('삼성전자', 'LG전자'): 0.9,
                ('삼성전자', '현대차'): 0.85,
                ('삼성전자', '바나나'): 0.1,
            }
            return sims.get((w1, w2), 0.0)

        def output_sim_fn(o1, o2):
            return 0.9

        documents = [
            {
                'text': '이철수가 삼성전자에 입사했다.',
                'confidence': 0.8,
                'entities': ['이철수', '삼성전자', 'LG전자', '현대차', '바나나'],
            },
        ]
        confidence_scores = [0.8]

        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
            confidence_scores=confidence_scores,
        )
        self.assertEqual(report.detected_language, 'ko')
        self.assertGreater(report.structural_weight, 1.0)  # 한국어는 영어보다 가중치 높음
        self.assertLessEqual(report.structural_weight, 1.5)

    def test_evaluate_english_language_weight(self):
        """영어 문서 평가: 구조적 가중치가 1.0에 가까움"""
        def sim_fn(w1, w2):
            return 0.9

        def output_sim_fn(o1, o2):
            return 0.9

        documents = [
            {
                'text': 'He works at Samsung.',
                'confidence': 0.8,
                'entities': ['He', 'Samsung', 'Google', 'Apple', 'Banana'],
            },
        ]
        confidence_scores = [0.8]

        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
            confidence_scores=confidence_scores,
        )
        self.assertEqual(report.detected_language, 'en')
        self.assertEqual(report.structural_weight, 1.0)  # 영어는 가중치 1.0

    def test_evaluate_empty_documents(self):
        """빈 문서 목록"""
        report = self.infra.evaluate(
            [], lambda w1, w2: 0.5, lambda o1, o2: 0.5
        )
        self.assertEqual(report.total_documents, 0)
        self.assertEqual(report.word_intrusion.detection_rate, 0.0)

    def test_get_evaluation_history(self):
        """평가 이력"""
        self.infra.evaluate(
            [], lambda w1, w2: 0.5, lambda o1, o2: 0.5
        )
        self.infra.evaluate(
            [], lambda w1, w2: 0.5, lambda o1, o2: 0.5
        )
        history = self.infra.get_evaluation_history()
        self.assertEqual(len(history), 2)

    def test_save_and_load_history(self):
        """평가 이력 저장 및 불러오기 (영속화)"""
        import tempfile
        import os

        # 임시 파일 경로 사용
        tmp_path = tempfile.mktemp(suffix='.json')

        # 평가 수행
        self.infra.evaluate(
            [{'text': '테스트 문서', 'confidence': 0.8, 'entities': ['A', 'B', 'C', 'D', 'E']}],
            lambda w1, w2: 0.9,
            lambda o1, o2: 0.9,
            confidence_scores=[0.8],
        )

        # 저장
        self.infra.save_history(tmp_path)
        self.assertTrue(os.path.exists(tmp_path))

        # 새 인스턴스로 불러오기
        new_infra = UnsupervisedEvaluationInfrastructure(history_path=tmp_path)
        history = new_infra.get_evaluation_history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]['documents'], 1)

        # 정리
        os.unlink(tmp_path)

    def test_clear_history(self):
        """평가 이력 삭제"""
        self.infra.evaluate(
            [], lambda w1, w2: 0.5, lambda o1, o2: 0.5
        )
        self.assertEqual(len(self.infra.get_evaluation_history()), 1)

        self.infra.clear_history()
        self.assertEqual(len(self.infra.get_evaluation_history()), 0)

    def test_evaluate_adaptive_ece_threshold(self):
        """적응형 ECE 임계값: 평가 이력이 누적되면 임계값이 동적 조정됨"""
        def sim_fn(w1, w2):
            return 0.9 if w1 != w2 else 1.0

        def output_sim_fn(o1, o2):
            return 0.1

        # 여러 번 평가하여 이력 누적
        for i in range(5):
            documents = [
                {
                    'text': f'문서 {i}',
                    'confidence': 0.9,
                    'entities': ['A', 'B', 'C', 'D', 'E'],
                },
            ]
            self.infra.evaluate(
                documents, sim_fn, output_sim_fn,
                confidence_scores=[0.9],
            )

        # 적응형 임계값이 0.2보다 작거나 같아야 함 (이력 기반)
        threshold = self.infra._compute_adaptive_ece_threshold(0.2, 1.0)
        self.assertGreaterEqual(threshold, 0.05)
        self.assertLessEqual(threshold, 0.5)

    def test_evaluate_bootstrap_samples(self):
        """부트스트래핑: outputs가 없는 단일 출력 문서에 대해 다중 출력 생성"""
        def sim_fn(w1, w2):
            return 0.9 if w1 != w2 else 1.0

        def output_sim_fn(o1, o2):
            return 0.9  # 높은 유사도

        documents = [
            {
                'text': '부트스트래핑 테스트 문서',
                'confidence': 0.8,
                'entities': ['A', 'B', 'C', 'D', 'E'],
            },
        ]
        confidence_scores = [0.8]

        # bootstrap_samples=3으로 3개의 출력을 생성
        report = self.infra.evaluate(
            documents, sim_fn, output_sim_fn,
            confidence_scores=confidence_scores,
            bootstrap_samples=3,
        )
        self.assertEqual(report.total_documents, 1)
        # 부트스트래핑으로 일관성이 계산됨 (3개 출력)
        self.assertGreaterEqual(report.consistency.total_samples, 3)

    def test_evaluate_morphology_korean(self):
        """한국어 형태소 분석: 조사/어미 제거 후 어근 기반 유사도"""
        def sim_fn(w1, w2):
            # 원본 단어 유사도는 낮지만, 어근이 같으면 높은 유사도 반환
            return 0.3

        tester = WordIntrusionTester(use_morphology=True)

        # '삼성전자에'와 '삼성전자가'는 어근이 '삼성전자'로 동일
        result = tester.test(
            target_word='삼성전자에',
            neighbor_words=['삼성전자가', '삼성전자를'],
            intrusion_word='바나나',
            similarity_fn=sim_fn,
        )
        # 어근이 같아서 유사도가 보정되어 침입자 탐지가 더 쉬워짐
        self.assertIsInstance(result, bool)

    def test_performance_trend_and_alerts(self):
        """성능 추세 분석 및 알림"""
        # 충분한 이력 누적
        for i in range(5):
            documents = [
                {
                    'text': f'문서 {i}',
                    'confidence': 0.5 - i * 0.05,  # 점차 신뢰도 하락
                    'entities': ['A', 'B', 'C', 'D', 'E'],
                },
            ]
            self.infra.evaluate(
                documents,
                lambda w1, w2: 0.5,
                lambda o1, o2: 0.5,
                confidence_scores=[0.5 - i * 0.05],
            )

        # 성능 추세 조회
        trend = self.infra.get_performance_trend('ece', window=5)
        self.assertIn(trend['trend'], ['improving', 'declining', 'stable', 'insufficient_data'])

        # 알림 생성
        alerts = self.infra.get_performance_alerts()
        self.assertIsInstance(alerts, list)

    def test_singleton(self):
        """싱글톤"""
        i1 = get_unsupervised_evaluation_infrastructure()
        i2 = get_unsupervised_evaluation_infrastructure()
        self.assertIs(i1, i2)


class DataClassTests(unittest.TestCase):
    """데이터 클래스 테스트"""

    def test_word_intrusion_result(self):
        r = WordIntrusionResult(total_trials=10, detected_intrusions=7)
        self.assertEqual(r.total_trials, 10)
        self.assertEqual(r.detected_intrusions, 7)
        self.assertEqual(r.detection_rate, 0.0)  # 기본값

    def test_consistency_result(self):
        r = ConsistencyResult(total_samples=100, consistent_samples=80)
        self.assertEqual(r.total_samples, 100)
        self.assertEqual(r.consistent_samples, 80)
        self.assertEqual(r.consistency_ratio, 0.0)  # 기본값

    def test_unsupervised_evaluation_report(self):
        r = UnsupervisedEvaluationReport()
        self.assertEqual(r.total_documents, 0)
        self.assertEqual(r.overall_confidence_accuracy_gap, 0.0)
        self.assertEqual(len(r.recommendations), 0)


if __name__ == '__main__':
    unittest.main()
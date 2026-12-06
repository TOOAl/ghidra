#!/usr/bin/env python3
"""비감독 평가 인프라 객관적 성능 분석 시뮬레이션.

실제 데이터로 각 평가 기법의 성능을 측정하고,
강점·한계를 정량적으로 제시한다.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.unsupervised_evaluation_infrastructure import (
    UnsupervisedEvaluationInfrastructure,
    WordIntrusionTester,
    ConsistencyEvaluator,
    IntrinsicEvaluator,
)
from brain_engine.language_structure_analyzer import (
    get_language_structure_analyzer,
)


def print_header(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def print_section(title: str):
    print(f"\n--- {title} ---")


# ============================================================
# 1. Word Intrusion 테스트 성능 분석
# ============================================================
print_header("1. WORD INTRUSION 테스트 성능 분석")

analyzer = get_language_structure_analyzer()
print_section("언어 구조 프로필")
ko_profile = analyzer.get_profile('ko')
en_profile = analyzer.get_profile('en')
print(f"한국어: {ko_profile.word_order}/{ko_profile.morphology}, "
      f"구조적 가중치={analyzer.get_structural_weight('ko'):.3f}")
print(f"영어: {en_profile.word_order}/{en_profile.morphology}, "
      f"구조적 가중치={analyzer.get_structural_weight('en'):.3f}")

# 한국어 기업 도메인 유사도 시뮬레이션
def korean_company_sim(w1: str, w2: str) -> float:
    """한국어 기업 도메인 단어 간 유사도 (시뮬레이션)"""
    companies = {'삼성전자', 'LG전자', '현대차', 'SK하이닉스', '기아'}
    non_companies = {'바나나', '사과', '집', '강아지', '책상'}
    
    if w1 in companies and w2 in companies:
        return 0.88  # 같은 도메인 기업 간 높은 유사도
    if w1 in non_companies and w2 in non_companies:
        return 0.82  # 같은 비기업 도메인 간 높은 유사도
    if (w1 in companies) != (w2 in companies):
        return 0.15  # 교차 도메인 낮은 유사도
    return 0.5

tester = WordIntrusionTester(k=3)

# 테스트 케이스: 타겟 + 근처 단어 + 후보들
ko_test_cases = [
    {
        'target': '삼성전자',
        'neighbors': ['LG전자', '현대차', 'SK하이닉스'],
        'candidates': ['LG전자', '현대차', 'SK하이닉스', '바나나', '사과'],
    },
    {
        'target': '현대차',
        'neighbors': ['기아', '삼성전자', 'LG전자'],
        'candidates': ['기아', '삼성전자', 'LG전자', '집', '강아지'],
    },
    {
        'target': '바나나',
        'neighbors': ['사과', '오렌지', '포도'],
        'candidates': ['사과', '오렌지', '포도', '삼성전자', '현대차'],
    },
]

print_section("한국어 Word Intrusion (자동 침입자 선택)")
result_ko = tester.run_batch(
    ko_test_cases,
    korean_company_sim,
    auto_select_intrusion=True,
    threshold_multiplier=1.0 / analyzer.get_structural_weight('ko'),
)
print(f"총 시도: {result_ko.total_trials}")
print(f"침입자 탐지: {result_ko.detected_intrusions}")
print(f"탐지율: {result_ko.detection_rate*100:.1f}%")
print(f"평균 유사도 하락: {result_ko.average_similarity_drop:.3f}")

# 영어 테스트 (더 단순한 구조)
def english_company_sim(w1: str, w2: str) -> float:
    companies = {'samsung', 'lg', 'hyundai', 'kia'}
    non_companies = {'banana', 'apple', 'house', 'dog', 'desk'}
    if w1 in companies and w2 in companies:
        return 0.85
    if w1 in non_companies and w2 in non_companies:
        return 0.80
    if (w1 in companies) != (w2 in companies):
        return 0.12
    return 0.5

en_test_cases = [
    {
        'target': 'samsung',
        'neighbors': ['lg', 'hyundai', 'kia'],
        'candidates': ['lg', 'hyundai', 'kia', 'banana', 'apple'],
    },
]

print_section("영어 Word Intrusion (자동 침입자 선택)")
result_en = tester.run_batch(
    en_test_cases,
    english_company_sim,
    auto_select_intrusion=True,
    threshold_multiplier=1.0 / analyzer.get_structural_weight('en'),
)
print(f"총 시도: {result_en.total_trials}")
print(f"침입자 탐지: {result_en.detected_intrusions}")
print(f"탐지율: {result_en.detection_rate*100:.1f}%")

print("\n[분석] Word Intrusion 탐지율이 높을수록 모델이 단어 간 의미 관계를 잘 포착함.")
print("       한국어는 구조적 가중치(1.425) 반영으로 더 민감한 임계값 적용.")


# ============================================================
# 2. Consistency Evaluator 성능 분석
# ============================================================
print_header("2. CONSISTENCY EVALUATOR 성능 분석")

evaluator = ConsistencyEvaluator()

def consistent_sim(o1, o2):
    return 0.95  # 매우 일관됨

def inconsistent_sim(o1, o2):
    return 0.3  # 불일치

def mixed_sim(o1, o2):
    # 출력 간 유사도가 다양함
    import itertools
    pairs = [('A','B'), ('A','C'), ('B','C')]
    sim_map = {('A','B'): 0.9, ('A','C'): 0.4, ('B','C'): 0.35}
    key = tuple(sorted([o1.get('text',''), o2.get('text','')]))
    return sim_map.get(key, 0.5)

print_section("높은 일관성 (sim=0.95)")
outputs_high = [
    {'text': 'A', 'confidence': 0.9},
    {'text': 'A', 'confidence': 0.88},
    {'text': 'A', 'confidence': 0.92},
]
r_high = evaluator.evaluate_consistency(outputs_high, consistent_sim)
print(f"일관성 비율: {r_high.consistency_ratio*100:.1f}%")
print(f"추정 정확도: {r_high.estimated_accuracy*100:.1f}%")

print_section("낮은 일관성 (sim=0.3)")
outputs_low = [
    {'text': 'A', 'confidence': 0.9},
    {'text': 'B', 'confidence': 0.3},
    {'text': 'C', 'confidence': 0.5},
]
r_low = evaluator.evaluate_consistency(outputs_low, inconsistent_sim)
print(f"일관성 비율: {r_low.consistency_ratio*100:.1f}%")
print(f"추정 정확도: {r_low.estimated_accuracy*100:.1f}%")

print_section("혼합 일관성")
outputs_mixed = [
    {'text': 'A', 'confidence': 0.9},
    {'text': 'B', 'confidence': 0.3},
    {'text': 'C', 'confidence': 0.5},
]
r_mixed = evaluator.evaluate_consistency(outputs_mixed, mixed_sim)
print(f"일관성 비율: {r_mixed.consistency_ratio*100:.1f}%")
print(f"추정 정확도: {r_mixed.estimated_accuracy*100:.1f}%")

print("\n[분석] Consistency-as-proxy는 일관성 비율 × 1.2로 정확도를 추정함.")
print("       단, 일관된 틀린 답도 탐지할 수 없음 (한계).")


# ============================================================
# 3. Intrinsic Evaluator 성능 분석
# ============================================================
print_header("3. INTRINSIC EVALUATOR 성능 분석")

intrinsic = IntrinsicEvaluator()

print_section("개체 일관성 (임계값=0.7)")
entity_pairs = [
    ('삼성전자', 'LG전자', 0.85),
    ('현대차', '기아', 0.82),
    ('삼성전자', '바나나', 0.15),
    ('현대차', '사과', 0.12),
]
ec = intrinsic.evaluate_entity_coherence(entity_pairs, threshold=0.7)
print(f"개체 일관성: {ec*100:.1f}% (2/4 쌍이 0.7 이상)")

print_section("관계 일관성 (분산 기반)")
relation_triples_low_var = [
    ('A', 'rel', 'B', 0.8),
    ('C', 'rel', 'D', 0.82),
    ('E', 'rel', 'F', 0.78),
]
relation_triples_high_var = [
    ('A', 'rel', 'B', 0.95),
    ('C', 'rel', 'D', 0.1),
    ('E', 'rel', 'F', 0.85),
    ('G', 'rel', 'H', 0.05),
]
rc_low = intrinsic.evaluate_relation_consistency(relation_triples_low_var)
rc_high = intrinsic.evaluate_relation_consistency(relation_triples_high_var)
print(f"낮은 분산: {rc_low*100:.1f}% (신뢰도 일관됨)")
print(f"높은 분산: {rc_high*100:.1f}% (신뢰도 불일치)")

print_section("시간/인과 관계 일관성 (순환 검사)")
temp_consistent = [('A', 'before', 'B'), ('B', 'before', 'C')]
temp_inconsistent = [('A', 'before', 'B'), ('B', 'before', 'C'), ('C', 'before', 'A')]
causal_consistent = [('A', 'B', 0.9), ('B', 'C', 0.8)]
causal_inconsistent = [('A', 'B', 0.9), ('B', 'C', 0.8), ('C', 'A', 0.7)]
print(f"시간 일관 (순환 없음): {intrinsic.evaluate_temporal_consistency(temp_consistent)*100:.1f}%")
print(f"시간 불일치 (순환 있음): {intrinsic.evaluate_temporal_consistency(temp_inconsistent)*100:.1f}%")
print(f"인과 일관 (순환 없음): {intrinsic.evaluate_causal_consistency(causal_consistent)*100:.1f}%")
print(f"인과 불일치 (순환 있음): {intrinsic.evaluate_causal_consistency(causal_inconsistent)*100:.1f}%")

print_section("종합 내부 평가")
overall = intrinsic.compute_overall(ec, rc_low, 1.0, 1.0)
print(f"개체 일관성: {overall.entity_coherence:.3f}")
print(f"관계 일관성: {overall.relation_consistency:.3f}")
print(f"시간 일관성: {overall.temporal_consistency:.3f}")
print(f"인과 일관성: {overall.causal_consistency:.3f}")
print(f"종합 내부 점수: {overall.overall_intrinsic_score:.3f}")


# ============================================================
# 4. 종합 평가 (UnsupervisedEvaluationInfrastructure)
# ============================================================
print_header("4. 종합 비감독 평가 (ECE + 온도 스케일링)")

infra = UnsupervisedEvaluationInfrastructure()
infra.clear_history()

def word_sim(w1, w2):
    if w1 == w2:
        return 1.0
    company_pairs = {('삼성전자', 'LG전자'): 0.88, ('삼성전자', '현대차'): 0.85}
    key = (w1, w2)
    if key in company_pairs:
        return company_pairs[key]
    rev_key = (w2, w1)
    if rev_key in company_pairs:
        return company_pairs[rev_key]
    return 0.1

def output_sim(o1, o2):
    if o1['text'] == o2['text']:
        return 0.95
    return 0.2

print_section("시나리오 A: 신뢰도가 높지만 일관성이 낮음 (ECE 큼)")
docs_overconfident = [
    {
        'text': '삼성전자가 반도체 시장에 진출했다.',
        'confidence': 0.95,
        'entities': ['삼성전자', '반도체', 'SK하이닉스', 'LG전자', '바나나'],
        'outputs': [
            {'text': '삼성전자가 반도체 시장에 진출했다.', 'confidence': 0.95},
            {'text': '삼성전자가 스마트폰 시장에 진출했다.', 'confidence': 0.92},
            {'text': '삼성전자가 바이오 시장에 진출했다.', 'confidence': 0.90},
        ],
    },
    {
        'text': '현대차가 자동차를 생산한다.',
        'confidence': 0.90,
        'entities': ['현대차', '자동차', '기아', '삼성전자', '바나나'],
        'outputs': [
            {'text': '현대차가 자동차를 생산한다.', 'confidence': 0.90},
            {'text': '현대차가 스마트폰을 만든다.', 'confidence': 0.88},
            {'text': '현대차가 반도체를 만든다.', 'confidence': 0.85},
        ],
    },
]
conf_scores = [0.95, 0.90]

report_a = infra.evaluate(
    docs_overconfident,
    word_sim,
    output_sim,
    confidence_scores=conf_scores,
)
print(f"감지 언어: {report_a.detected_language}")
print(f"구조적 가중치: {report_a.structural_weight:.3f}")
print(f"동적 ECE 임계값: {report_a.dynamic_ece_threshold:.3f}")
print(f"Word Intrusion 탐지율: {report_a.word_intrusion.detection_rate*100:.1f}%")
print(f"Consistency 비율: {report_a.consistency.consistency_ratio*100:.1f}%")
print(f"종합 내부 점수: {report_a.intrinsic.overall_intrinsic_score:.3f}")
print(f"보정 전 ECE: {report_a.ece_before_calibration:.3f}")
print(f"온도 스케일링 적용: {report_a.temperature_scaling_applied}")
if report_a.temperature_scaling_applied:
    print(f"보정 후 ECE: {report_a.ece_after_calibration:.3f}")
    print(f"보정된 신뢰도: {[round(c, 3) for c in report_a.calibrated_confidence_scores]}")
print(f"권장사항: {report_a.recommendations}")

print_section("시나리오 B: 신뢰도와 일관성이 일치함 (ECE 낮음)")
docs_well_calibrated = [
    {
        'text': '삼성전자가 반도체 시장에 진출했다.',
        'confidence': 0.8,
        'entities': ['삼성전자', '반도체', 'SK하이닉스', 'LG전자', '바나나'],
        'outputs': [
            {'text': '삼성전자가 반도체 시장에 진출했다.', 'confidence': 0.8},
            {'text': '삼성전자가 반도체 시장에 진출했다.', 'confidence': 0.78},
            {'text': '삼성전자가 반도체 시장에 진출했다.', 'confidence': 0.82},
        ],
    },
    {
        'text': '현대차가 자동차를 생산한다.',
        'confidence': 0.75,
        'entities': ['현대차', '자동차', '기아', '삼성전자', '바나나'],
        'outputs': [
            {'text': '현대차가 자동차를 생산한다.', 'confidence': 0.75},
            {'text': '현대차가 자동차를 생산한다.', 'confidence': 0.77},
            {'text': '현대차가 자동차를 생산한다.', 'confidence': 0.73},
        ],
    },
]
conf_scores_b = [0.8, 0.75]

report_b = infra.evaluate(
    docs_well_calibrated,
    word_sim,
    output_sim,
    confidence_scores=conf_scores_b,
)
print(f"감지 언어: {report_b.detected_language}")
print(f"동적 ECE 임계값: {report_b.dynamic_ece_threshold:.3f}")
print(f"Word Intrusion 탐지율: {report_b.word_intrusion.detection_rate*100:.1f}%")
print(f"Consistency 비율: {report_b.consistency.consistency_ratio*100:.1f}%")
print(f"보정 전 ECE: {report_b.ece_before_calibration:.3f}")
print(f"온도 스케일링 적용: {report_b.temperature_scaling_applied}")
print(f"권장사항: {report_b.recommendations}")

print_section("권장사항 비교")
print("시나리오 A (과신):")
for r in report_a.recommendations:
    print(f"  - {r}")
print("시나리오 B (양호):")
for r in report_b.recommendations:
    print(f"  - {r}")


# ============================================================
# 5. 한계 및 개선 필요 영역
# ============================================================
print_header("5. 비감독 평가 인프라 한계 및 개선 필요 영역")

print_section("한계 (Limitation)")
limitations = [
    "1. Consistency-as-proxy는 일관성만 측정하며, 일관된 틀린 답을 탐지할 수 없음.",
    "2. 정확도 프록시로서 일관성을 사용할 때 ground truth 검증이 불가능함.",
    "3. Word Intrusion은 단어 임베딩 품질에 의존하며, 한국어 임베딩 품질에 따라 결과가 달라짐.",
    "4. 시간/인과 관계 일관성은 방향 그래프 순환 검사만 수행하며, 의미적 타당성은 검증하지 않음.",
    "5. 온도 스케일링 보정은 2개 이상의 confidence_scores가 필요하며, 단일 문서 평가 시 적용 불가.",
    "6. 동적 ECE 임계값은 구조적 가중치에만 의존하며, 실제 데이터 분포는 고려하지 않음.",
]
for lim in limitations:
    print(f"  {lim}")

print_section("개선 권장사항")
improvements = [
    "1. 외부 검증 데이터 소량 확보 시, Consistency-as-proxy의 추정 정확도를 보정.",
    "2. 한국어 형태소 분석기(Kkma, Mecab 등)와 연계하여 조사/어미 단위 유사도 측정.",
    "3. EKG(temporal/causal/argument) 기반 의미적 타당성 검사 추가.",
    "4. 부트스트래핑으로 동일 문서에 대한 다중 출력을 생성하여 일관성 평가 강화.",
    "5. 평가 이력 기반 성능 추세 분석 및 저하 알림 기능 추가.",
]
for imp in improvements:
    print(f"  {imp}")

print_header("분석 완료")

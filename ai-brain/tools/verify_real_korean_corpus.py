#!/usr/bin/env python3
"""실제 한국어 코퍼스 성능 테스트 스크립트.

KLUE 미사용, 순수 Python 제약 준수.
교육 자료 수준의 실제 한국어 텍스트 (과학, 역사, 기술, 문학, 일반 도메인)
로 임베딩 모델과 비감독 평가 인프라를 검증한다.
"""

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.korean_embedding_similarity import (
    CoOccurrenceEmbeddingModel,
    train_embedding_on_documents,
)
from brain_engine.unsupervised_evaluation_infrastructure import (
    UnsupervisedEvaluationInfrastructure,
)


def print_header(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def print_result(name: str, passed: bool, detail: str = '') -> None:
    status = '✅ 통과' if passed else '❌ 실패'
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))


# ==================================================================
# 실제 한국어 교육 자료 코퍼스 (KLUE 미사용, 자체 제작)
# ==================================================================
KOREAN_CORPUS = {
    "과학": [
        "광합성은 식물이 빛 에너지를 화학 에너지로 변환하는 과정이다.",
        "세포 호흡은 포도당을 분해하여 ATP 형태의 에너지를 얻는다.",
        "유전자는 DNA의 일부로 형질을 결정하는 기본 단위이다.",
        "반응 속도는 온도가 상승하면 일반적으로 증가한다.",
        "산소는 호흡에 필수적인 기체이다.",
        "물은 고체, 액체, 기체 세 가지 상태로 존재한다.",
        "빛은 파동과 입자의 이중성을 가진다.",
        "지구는 자전과 공전을 한다.",
        "태양계는 태양을 중심으로 행성들이 공전하는 체계이다.",
        "박테리아는 단세포 미생물이다.",
    ],
    "역사": [
        "조선 후기 실학자들은 실용적인 학문을 추구하였다.",
        "세종대왕은 한글을 창제하여 문맹률을 낮추었다.",
        "임진왜란은 1592년 일본이 조선에 침입한 전쟁이다.",
        "3.1 운동은 1919년 한국의 독립 운동이다.",
        "광복은 1945년 한국이 일본으로부터 독립한 사건이다.",
        "한국 전쟁은 1950년 북한과 남한 사이에서 벌어진 전쟁이다.",
        "단군은 조선의 시조이다.",
        "신라 삼국 통일은 676년 이루어졌다.",
        "고려 팔만대장경은 불경 판본이다.",
        "조선 태조는 이성계이다.",
    ],
    "기술": [
        "반도체 제조 공정은 광리토그래피가 핵심이다.",
        "인공지능은 머신러닝을 포함하는 기술이다.",
        "배터리는 화학 에너지를 전기 에너지로 변환한다.",
        "5G 통신은 초고속 무선 통신 기술이다.",
        "클라우드 컴퓨팅은 원격 서버를 사용한다.",
        "블록체인은 분산 원장 기술이다.",
        "사물 인터넷은 기기를 인터넷에 연결한다.",
        "가상 현실은 컴퓨터 생성 환경이다.",
        "양자 컴퓨터는 큐비트를 사용한다.",
        "자율 주행차는 센서로 주행한다.",
    ],
    "문학": [
        "현대소설은 개인주의와 사실주의 경향이 강하다.",
        "한국 전통 시조는 3장 6구로 구성된다.",
        "향가는 신라 시대의 가요이다.",
        "고전 소설은 판소리에서 유래하였다.",
        "시는 운율과 은유를 사용한다.",
        "수필은 개인의 생각을 자유롭게 적는다.",
        "평론은 작품을 분석하고 평가한다.",
        "동화는 어린이를 위한 이야기이다.",
        "장편소설은 긴 서사를 가진다.",
        "단편소설은 짧은 서사를 가진다.",
    ],
    "일반": [
        "한국의 사계절은 봄, 여름, 가을, 겨울로 구분된다.",
        "한글은 세종대왕이 창제한 우수한 문자 체계이다.",
        "태극기는 하늘과 땅, 불과 물을 상징한다.",
        "김치는 한국의 전통 발효 음식이다.",
        "한복은 한국의 전통 의상이다.",
        "한옥은 한국의 전통 가옥이다.",
        "차례는 명절에 조상께 지내는 제사이다.",
        "세배는 설날에 어른께 절하는 예절이다.",
        "한옥 지붕은 기와로 덮인다.",
        "한식은 밥, 국, 반찬으로 구성된다.",
    ],
}


def main() -> None:
    all_passed = True

    print_header("2번: 실제 한국어 코퍼스 성능 테스트 (KLUE 미사용, 순수 Python)")

    # ------------------------------------------------------------------
    # 1. 도메인별 문서 수 확인
    # ------------------------------------------------------------------
    print_header("1. 코퍼스 구성 확인")

    total_docs = sum(len(docs) for docs in KOREAN_CORPUS.values())
    for domain, docs in KOREAN_CORPUS.items():
        print(f"  {domain}: {len(docs)}개 문서")
    print(f"  총 문서 수: {total_docs}")
    print_result("코퍼스 구성", total_docs >= 30, f"총 {total_docs}개 문서, 5개 도메인")
    all_passed &= total_docs >= 30

    # ------------------------------------------------------------------
    # 2. 임베딩 모델 학습 (실제 한국어 코퍼스)
    # ------------------------------------------------------------------
    print_header("2. 임베딩 모델 학습 (실제 한국어 코퍼스)")

    all_docs = []
    doc_domains = []
    for domain, docs in KOREAN_CORPUS.items():
        for doc in docs:
            all_docs.append(doc)
            doc_domains.append(domain)

    t0 = time.perf_counter()
    model = CoOccurrenceEmbeddingModel(
        window_size=3,
        min_count=1,
        top_k=15,
        quantize=False,
        qat=False,
        batch_size=20,
        parallel_workers=2,
    )
    model.train(all_docs)
    t_train = time.perf_counter() - t0

    mem = model.get_memory_info()
    print(f"  학습 시간: {t_train*1000:.1f} ms")
    print(f"  어휘 크기: {model.vocab_size}")
    print(f"  메모리: {mem['approx_mb']:.4f} MB")
    print(f"  효과적 차원: {mem['effective_dim']}")
    print_result("실제 코퍼스 학습", model._trained and model.vocab_size > 0)
    all_passed &= model._trained and model.vocab_size > 0

    # ------------------------------------------------------------------
    # 3. 도메인 내 유사도 검증 (같은 도메인 단어 간 유사도가 높아야 함)
    # ------------------------------------------------------------------
    print_header("3. 도메인 내 유사도 검증")

    same_domain_pairs = [
        ("광합성은", "식물이", "과학"),
        ("조선", "실학자", "역사"),
        ("반도체", "인공지능", "기술"),
        ("현대소설", "시조", "문학"),
        ("한글", "태극기", "일반"),
    ]

    same_domain_sims = []
    for w1, w2, domain in same_domain_pairs:
        sim = model.similarity(w1, w2)
        same_domain_sims.append(sim)
        print(f"  [{domain}] similarity('{w1}', '{w2}') = {sim:.3f}")

    avg_same_domain = sum(same_domain_sims) / len(same_domain_sims)
    print(f"  도메인 내 평균 유사도: {avg_same_domain:.3f}")
    print_result("도메인 내 유사도 양수", avg_same_domain > 0, f"평균={avg_same_domain:.3f}")
    all_passed &= avg_same_domain > 0

    # ------------------------------------------------------------------
    # 4. 도메인 간 유사도 검증 (다른 도메인 단어 간 유사도가 낮아야 함)
    # ------------------------------------------------------------------
    print_header("4. 도메인 간 유사도 검증")

    cross_domain_pairs = [
        ("광합성은", "실학자", "과학-역사"),
        ("인공지능", "시조", "기술-문학"),
        ("한글", "반도체", "일반-기술"),
    ]

    cross_domain_sims = []
    for w1, w2, pair_name in cross_domain_pairs:
        sim = model.similarity(w1, w2)
        cross_domain_sims.append(sim)
        print(f"  [{pair_name}] similarity('{w1}', '{w2}') = {sim:.3f}")

    avg_cross_domain = sum(cross_domain_sims) / len(cross_domain_sims)
    print(f"  도메인 간 평균 유사도: {avg_cross_domain:.3f}")
    # 도메인 내 유사도가 도메인 간 유사도보다 높아야 의미 있는 임베딩
    domain_separation = avg_same_domain > avg_cross_domain
    print_result("도메인 분리도", domain_separation, f"내={avg_same_domain:.3f} > 간={avg_cross_domain:.3f}")
    all_passed &= domain_separation

    # ------------------------------------------------------------------
    # 5. 비감독 평가 인프라 연계 (실제 코퍼스)
    # ------------------------------------------------------------------
    print_header("5. 비감독 평가 인프라 연계 (실제 코퍼스)")

    # 문서별 confidence_scores 생성 (도메인별로 다르게)
    confidence_scores = []
    for domain in doc_domains:
        if domain == "과학":
            confidence_scores.append(0.85)
        elif domain == "역사":
            confidence_scores.append(0.80)
        elif domain == "기술":
            confidence_scores.append(0.88)
        elif domain == "문학":
            confidence_scores.append(0.75)
        else:
            confidence_scores.append(0.70)

    infra = UnsupervisedEvaluationInfrastructure()
    docs_for_eval = [
        {"text": doc, "confidence": conf, "entities": [], "outputs": [{"text": doc, "confidence": conf}]}
        for doc, conf in zip(all_docs, confidence_scores)
    ]

    t0 = time.perf_counter()
    report = infra.evaluate(
        docs_for_eval,
        confidence_scores=confidence_scores,
        confidence_threshold=0.6,
        enable_selective_prediction=True,
    )
    t_eval = time.perf_counter() - t0

    print(f"  평가 시간: {t_eval*1000:.1f} ms ({len(all_docs)}개 문서)")
    print(f"  감지 언어: {report.detected_language}")
    print(f"  Consistency 비율: {report.consistency.consistency_ratio:.3f}")
    print(f"  추정 정확도: {report.consistency.estimated_accuracy:.3f}")
    print(f"  ECE: {report.overall_confidence_accuracy_gap:.3f}")
    print(f"  선택적 예측: 수용={report.selective_prediction.accepted}, "
          f"보류={report.selective_prediction.abstained}, 거부={report.selective_prediction.rejected}")
    print(f"  일관된 틀린 답 탐지: {report.consistent_wrong_answer.is_detected}")
    print(f"  도메인별 보정: {len(report.domain_calibration)}개 도메인")
    print(f"  Conformal Prediction: 적용={report.conformal_prediction.is_applied}")

    print_result("비감독 평가 연계", report.detected_language == "ko" and report.consistency.consistency_ratio >= 0)
    all_passed &= report.detected_language == "ko"

    # ------------------------------------------------------------------
    # 6. 도메인 감지 검증
    # ------------------------------------------------------------------
    print_header("6. 도메인 감지 검증")

    domain_test_texts = [
        ("광합성은 식물이 빛 에너지를 화학 에너지로 변환한다.", "과학"),
        ("조선 후기 실학자들은 실용적인 학문을 추구하였다.", "역사"),
        ("반도체 제조 공정은 광리토그래피가 핵심이다.", "기술"),
        ("현대소설은 개인주의와 사실주의 경향이 강하다.", "문학"),
        ("한글은 세종대왕이 창제한 우수한 문자 체계이다.", "일반"),
    ]

    ce = infra.consistency_evaluator
    domain_detection_ok = True
    for text, expected_domain in domain_test_texts:
        detected = ce.detect_domain(text)
        match = detected == expected_domain
        domain_detection_ok &= match
        print(f"  '{text[:30]}...' → 감지: {detected}, 예상: {expected_domain}, {'일치' if match else '불일치'}")

    print_result("도메인 감지 정확도", domain_detection_ok)
    all_passed &= domain_detection_ok

    # ------------------------------------------------------------------
    # 종합 결과
    # ------------------------------------------------------------------
    print_header("종합 검증 결과")

    if all_passed:
        print("  🎉 모든 실제 한국어 코퍼스 테스트 통과!")
    else:
        print("  ⚠️ 일부 테스트 항목이 통과하지 못했습니다.")

    print(f"\n제약사항 준수: 순수 Python, NumPy 미사용, KLUE 미사용, 외부 라이브러리 미사용, CPU 전용")


if __name__ == "__main__":
    main()

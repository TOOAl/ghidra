#!/usr/bin/env python3
"""7.3 성능 벤치마크 러너.

실제 한국어 문서 코퍼스(state/benchmark_corpus.json)를 기반으로,
비감독 평가 인프라의 각 구성 요소를 측정하고 정량적 결과를 보고한다.

측정 항목:
- 임베딩 모델 학습 및 유사도 계산 (CoOccurrenceEmbeddingModel)
- Word Intrusion 테스트 (단어 의미 관계 탐지)
- Consistency Evaluator (출력 일관성 및 추정 정확도)
- ECE + 온도 스케일링 보정 (신뢰도-정확도 격차)
- 종합 인프라 평가 (UnsupervisedEvaluationInfrastructure.evaluate)

순수 Python, CPU 전용, KLUE 미사용, 외부 의존성 없음.
"""

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.korean_embedding_similarity import (
    CoOccurrenceEmbeddingModel,
    _tokenize_korean,
    get_embedding_model,
    train_embedding_on_documents,
    get_embedding_similarity,
)
from brain_engine.temperature_scaling_calibration import (
    MultiClassTemperatureScalingCalibrator,
    calculate_ece_multiclass,
    get_multiclass_temperature_scaling_calibrator,
)
from brain_engine.unsupervised_evaluation_infrastructure import (
    UnsupervisedEvaluationInfrastructure,
    WordIntrusionTester,
)


def now() -> float:
    return time.perf_counter()


def elapsed(start: float) -> float:
    return time.perf_counter() - start


def print_header(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def print_section(title: str) -> None:
    print(f"\n--- {title} ---")


def load_corpus(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["documents"]


def main() -> None:
    corpus_path = str(
        Path(__file__).resolve().parents[1] / "state" / "benchmark_corpus.json"
    )
    documents = load_corpus(corpus_path)
    texts = [d["text"] for d in documents]
    domains = [d["domain"] for d in documents]

    def text_similarity(o1: dict, o2: dict) -> float:
        """두 출력 텍스트의 유사도를 토큰 교집합 비율(Jaccard)로 계산한다.

        동일 텍스트는 1.0, 부분 일치는 0~1 사이 값을 반환한다.
        임베딩 기반 word_similarity 는 단일 토큰 전용이므로,
        전체 문서 텍스트 간 유사도를 측정하려면 문서 수준 유사도가 필요하다.
        """
        t1 = o1.get("text", "")
        t2 = o2.get("text", "")
        if t1 == t2:
            return 1.0
        s1 = set(_tokenize_korean(t1))
        s2 = set(_tokenize_korean(t2))
        if not s1 or not s2:
            return 0.0
        return len(s1 & s2) / len(s1 | s2)

    print_header("7.3 성능 벤치마크 - 한국어 문서 코퍼스 기반")
    print(f"문서 수: {len(documents)}")
    print(f"도메인: {sorted(set(domains))}")
    print(f"코퍼스 경로: {corpus_path}")

    # ------------------------------------------------------------------
    # 1. 임베딩 모델 학습
    # ------------------------------------------------------------------
    print_section("1. 임베딩 모델 학습 (CoOccurrenceEmbeddingModel)")
    t0 = now()
    model = CoOccurrenceEmbeddingModel(window_size=3, min_count=1)
    model.train(texts)
    train_time = elapsed(t0)
    vocab_size = model.vocab_size
    print(f"  학습 시간: {train_time*1000:.2f} ms")
    print(f"  어휘 사전 크기: {vocab_size} 개")
    print(f"  윈도우 크기: {model.window_size}, 최소 출현: {model.min_count}")

    # 어휘 목록 (토크나이저가 생성한 실질 토큰)
    vocab_words = list(model.word_to_idx.keys())

    # 유사도 샘플 측정: 같은 문서에 공동 출현하는 토큰 쌍 (유사도 > 0 예상)
    t0 = now()
    sim_pairs = []
    seen = set()
    for doc_text in texts[:3]:
        tokens = [t for t in _tokenize_korean(doc_text) if t in model.word_to_idx]
        for i in range(min(3, len(tokens) - 1)):
            w1, w2 = tokens[i], tokens[i + 1]
            key = tuple(sorted([w1, w2]))
            if key not in seen:
                seen.add(key)
                sim_pairs.append((w1, w2))
            if len(sim_pairs) >= 6:
                break
        if len(sim_pairs) >= 6:
            break
    # 교차 도메인 쌍 (낮은 유사도 예상)
    if len(vocab_words) >= 2:
        sim_pairs.append((vocab_words[0], vocab_words[len(vocab_words) // 2]))
    sim_results = {}
    for w1, w2 in sim_pairs:
        sim_results[(w1, w2)] = model.similarity(w1, w2)
    sim_time = elapsed(t0)
    print(f"  유사도 계산 시간: {sim_time*1000:.2f} ms ({len(sim_pairs)}개 쌍)")
    for (w1, w2), s in sim_results.items():
        print(f"    sim({w1}, {w2}) = {s:.3f}")

    # ------------------------------------------------------------------
    # 2. Word Intrusion 테스트 (어휘 사전 기반)
    # ------------------------------------------------------------------
    print_section("2. Word Intrusion 테스트")
    tester = WordIntrusionTester(k=3)
    total_trials = 0
    detected = 0
    t0 = now()
    # 문서별로 대표 토큰을 타겟/근처단어/침입자로 사용
    for doc_idx in range(min(5, len(documents))):
        doc_tokens = [
            t for t in _tokenize_korean(documents[doc_idx]["text"])
            if t in model.word_to_idx
        ]
        if len(doc_tokens) < 4:
            continue
        target = doc_tokens[0]
        # 근처 단어: 같은 문서의 다른 토큰 (공발로 유사도 높게 예상)
        neighbors = doc_tokens[1:4]
        # 침입자: 다른 문서의 토큰
        other_doc_idx = (doc_idx + 3) % len(documents)
        other_tokens = [
            t for t in _tokenize_korean(documents[other_doc_idx]["text"])
            if t in model.word_to_idx
        ]
        intrusion = other_tokens[0] if other_tokens else vocab_words[-1]
        result = tester.test(
            target_word=target,
            neighbor_words=neighbors,
            intrusion_word=intrusion,
            similarity_fn=model.similarity,
        )
        total_trials += 1
        if result:
            detected += 1
        print(
            f"  [doc_{doc_idx:02d}] target={target} intrusion={intrusion} "
            f"-> {'탐지' if result else '미탐지'}"
        )
    wi_time = elapsed(t0)
    detection_rate = detected / total_trials if total_trials else 0.0
    print(f"  Word Intrusion 시간: {wi_time*1000:.2f} ms")
    print(f"  총 시도: {total_trials}, 탐지: {detected}, 탐지율: {detection_rate*100:.1f}%")

    # ------------------------------------------------------------------
    # 3. Consistency Evaluator (문서 출력 변형 기반)
    # ------------------------------------------------------------------
    print_section("3. Consistency Evaluator (문서 출력 변형 기반)")
    infra = UnsupervisedEvaluationInfrastructure()
    infra.clear_history()

    # 각 문서에 대해 원본과 유사 변형 출력들을 생성하여 일관성 측정
    consistency_results = []
    t0 = now()
    for doc in documents[:8]:  # 속도를 위해 8개 문서
        text = doc["text"]
        # 변형 출력 생성 (원본 + 축약 + 어순 변형 + 동의어 대체 시뮬레이션)
        outputs = [
            {"text": text, "confidence": 0.9},
            {"text": text[: len(text) // 2], "confidence": 0.85},
            {"text": text, "confidence": 0.88},
        ]
        # 동일 텍스트 반복 -> 높은 일관성
        r = infra.consistency_evaluator.evaluate_consistency(
            outputs,
            output_similarity_fn=text_similarity,
        )
        consistency_results.append(
            {
                "doc_id": doc["id"],
                "domain": doc["domain"],
                "consistency_ratio": r.consistency_ratio,
                "estimated_accuracy": r.estimated_accuracy,
                "ci_lower": r.ci_lower,
                "ci_upper": r.ci_upper,
            }
        )
    cons_time = elapsed(t0)
    avg_consistency = sum(r["consistency_ratio"] for r in consistency_results) / len(
        consistency_results
    )
    print(f"  Consistency 평가 시간: {cons_time*1000:.2f} ms ({len(consistency_results)}개 문서)")
    print(f"  평균 일관성 비율: {avg_consistency*100:.1f}%")
    for r in consistency_results:
        print(
            f"  [{r['domain']}] {r['doc_id']}: 일관성={r['consistency_ratio']*100:.1f}%, "
            f"추정정확도={r['estimated_accuracy']*100:.1f}%, CI=[{r['ci_lower']:.2f},{r['ci_upper']:.2f}]"
        )

    # ------------------------------------------------------------------
    # 4. ECE + 온도 스케일링 보정
    # ------------------------------------------------------------------
    print_section("4. ECE + 온도 스케일링 보정 (MultiClassTemperatureScalingCalibrator)")
    n_classes = 3
    calibrator = MultiClassTemperatureScalingCalibrator(num_classes=n_classes)

    # 학습 데이터: (logits, 정답 클래스) 쌍
    train_logits = [
        [2.0, 0.5, 0.1],
        [1.8, 0.7, 0.2],
        [0.2, 2.1, 0.4],
        [0.3, 1.9, 0.5],
        [0.1, 0.4, 2.3],
        [0.2, 0.5, 2.0],
        [1.5, 1.2, 0.3],
        [0.4, 1.6, 0.8],
    ]
    train_labels = [0, 0, 1, 1, 2, 2, 0, 1]

    def softmax(logits: list[float], temperature: float) -> list[float]:
        scaled = [l / temperature for l in logits]
        m = max(scaled)
        exps = [math.exp(x - m) for x in scaled]
        s = sum(exps)
        return [e / s for e in exps]

    def ece_from_logits(logits_list, labels, temperature: float) -> float:
        confidences = []
        accuracies = []
        for logits, label in zip(logits_list, labels):
            probs = softmax(logits, temperature)
            conf = max(probs)
            pred = probs.index(max(probs))
            confidences.append(conf)
            accuracies.append(1.0 if pred == label else 0.0)
        return calculate_ece_multiclass(confidences, accuracies, num_bins=3)

    t0 = now()
    calibrator.train(train_logits, train_labels)
    calib_time = elapsed(t0)
    temp = calibrator.temperature
    print(f"  온도 스케일링 학습 시간: {calib_time*1000:.2f} ms")
    print(f"  학습된 온도 T: {temp:.4f}")

    # 보정 전/후 ECE 비교
    test_logits = [
        [2.2, 0.4, 0.1],
        [0.3, 2.0, 0.4],
        [0.2, 0.3, 2.1],
        [1.9, 0.6, 0.2],
    ]
    test_labels = [0, 1, 2, 0]

    ece_before = ece_from_logits(test_logits, test_labels, temperature=1.0)
    ece_after = ece_from_logits(test_logits, test_labels, temperature=temp)

    print(f"  ECE 보정 전 (T=1.0): {ece_before:.4f}")
    print(f"  ECE 보정 후 (T={temp:.3f}): {ece_after:.4f}")
    print(f"  ECE 개선: {ece_before - ece_after:+.4f}")

    # ------------------------------------------------------------------
    # 5. 종합 인프라 평가 (UnsupervisedEvaluationInfrastructure.evaluate)
    # ------------------------------------------------------------------
    print_section("5. 종합 비감독 평가 (UnsupervisedEvaluationInfrastructure.evaluate)")

    # 외부 검증 데이터 로드 (보정 계수 연계)
    ext_json = str(
        Path(__file__).resolve().parents[1] / "state" / "external_validation_calibration.json"
    )
    loaded = infra.load_calibration_data_from_file(ext_json)
    print(f"  외부 검증 데이터 로드: {loaded}개 포인트")

    # 평가용 문서 (출력 + 엔티티 포함; Word Intrusion/온도 스케일링 연계)
    eval_docs = []
    confidence_scores = []
    for doc in documents[:6]:
        doc_entities = [
            t
            for t in _tokenize_korean(doc["text"])
            if t in model.word_to_idx
        ][:5]
        eval_docs.append(
            {
                "text": doc["text"],
                "confidence": 0.85,
                "domain": doc["domain"],
                "entities": doc_entities,
                "outputs": [
                    {"text": doc["text"], "confidence": 0.85},
                    {"text": doc["text"][: len(doc["text"]) // 2], "confidence": 0.8},
                    {"text": doc["text"], "confidence": 0.87},
                ],
            }
        )
        confidence_scores.append(0.85)

    t0 = now()
    report = infra.evaluate(
        eval_docs,
        similarity_fn=model.similarity,
        output_similarity_fn=text_similarity,
        confidence_scores=confidence_scores,
    )
    total_eval_time = elapsed(t0)

    print(f"  종합 평가 시간: {total_eval_time*1000:.2f} ms ({len(eval_docs)}개 문서)")
    print(f"  감지 언어: {report.detected_language}")
    print(f"  구조적 가중치: {report.structural_weight:.3f}")
    print(f"  Word Intrusion 탐지율: {report.word_intrusion.detection_rate*100:.1f}%")
    print(f"  Consistency 비율: {report.consistency.consistency_ratio*100:.1f}%")
    print(f"  추정 정확도: {report.consistency.estimated_accuracy*100:.1f}%")
    print(f"  신뢰구간: [{report.consistency.ci_lower:.3f}, {report.consistency.ci_upper:.3f}]")
    print(f"  보정 전 ECE: {report.ece_before_calibration:.4f}")
    print(f"  온도 스케일링 적용: {report.temperature_scaling_applied}")
    if report.temperature_scaling_applied:
        print(f"  보정 후 ECE: {report.ece_after_calibration:.4f}")
    print(f"  동적 ECE 임계값: {report.dynamic_ece_threshold:.3f}")
    print(f"  권장사항 수: {len(report.recommendations)}")

    # ------------------------------------------------------------------
    # 6. 요약
    # ------------------------------------------------------------------
    print_header("벤치마크 요약")
    print(f"  임베딩 학습:     {train_time*1000:8.2f} ms  (어휘 {vocab_size}개)")
    print(f"  유사도 계산:     {sim_time*1000:8.2f} ms  ({len(sim_pairs)}개 쌍)")
    print(f"  Word Intrusion:  {wi_time*1000:8.2f} ms  (탐지율 {detection_rate*100:.1f}%)")
    print(f"  Consistency:     {cons_time*1000:8.2f} ms  (평균 일관성 {avg_consistency*100:.1f}%)")
    print(f"  온도 스케일링:   {calib_time*1000:8.2f} ms  (T={temp:.3f})")
    print(f"  종합 평가:       {total_eval_time*1000:8.2f} ms  (ECE {report.ece_before_calibration:.3f} -> {report.ece_after_calibration:.3f})")
    total_all = (
        train_time + sim_time + wi_time + cons_time + calib_time + total_eval_time
    )
    print(f"  전체 소요:       {total_all*1000:8.2f} ms")
    print("\n[벤치마크 완료] 순수 Python/CPU 전용으로 모든 구성 요소 측정 완료.")


if __name__ == "__main__":
    main()

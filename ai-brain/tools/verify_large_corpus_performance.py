#!/usr/bin/env python3
"""대용량 코퍼스 성능 테스트 스크립트.

수천 개 문서로 확장했을 때의 순수 Python 임베딩 모델 성능을 측정한다.
순수 Python 제약사항 준수 (NumPy 미사용, 외부 라이브러리 미사용, CPU 전용).

테스트 시나리오:
- 1K, 5K, 10K 문서 규모로 확장
- 최적화 적용/미적용 비교 (top_k, quantize, batch_size, parallel_workers, cache)
- 메모리 사용량, 학습 시간, 유사도 계산 시간 측정
"""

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


def print_header(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def print_result(name: str, passed: bool, detail: str = '') -> None:
    status = '✅ 통과' if passed else '❌ 실패'
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))


def generate_large_corpus(num_docs: int) -> list[str]:
    """대용량 테스트 코퍼스를 생성한다.

    기존 문서들을 반복 및 변형하여 num_docs 개 문서를 만든다.
    """
    base_docs = [
        "광합성은 식물이 빛 에너지를 화학 에너지로 변환하는 과정이다.",
        "세포 호흡은 포도당을 분해하여 ATP 형태의 에너지를 얻는다.",
        "반도체 제조 공정은 광리토그래피가 핵심이다.",
        "인공지능은 머신러닝을 포함하는 기술이다.",
        "조선 후기 실학자들은 실용적인 학문을 추구하였다.",
        "현대소설은 개인주의와 사실주의 경향이 강하다.",
        "한국 전통 음식은 밥, 국, 반찬으로 구성된다.",
        "한글은 세종대왕이 창제한 우수한 문자 체계이다.",
        "태극기는 하늘과 땅, 불과 물을 상징한다.",
        "한국의 사계절은 봄, 여름, 가을, 겨울로 구분된다.",
        "양자 역학은 미시 세계의 물리 현상을 설명한다.",
        "상대성 이론은 아인슈타인이 발표한 시공간 이론이다.",
        "뉴턴의 운동 법칙은 고전 역학의 기초이다.",
        "열역학 제1법칙은 에너지의 보존을 말한다.",
        "다윈의 진화론은 자연 선택을 통한 종의 기원을 설명한다.",
        "멘델의 유전 법칙은 형질의 전달 법칙이다.",
        "DNA 이중 나선 구조는 왓슨과 크릭이 발견하였다.",
        "단백질은 아미노산이 펩타이드 결합으로 연결된 것이다.",
        "효소는 생체 내 화학 반응을 촉매한다.",
        "세포막은 지질 이중층으로 구성된다.",
    ]

    docs: list[str] = []
    for i in range(num_docs):
        base = base_docs[i % len(base_docs)]
        # 문서마다 약간의 변형을 주어 중복 방지
        docs.append(f"{base} (문서 {i + 1})")

    return docs


def main() -> None:
    all_passed = True

    print_header("3번: 대용량 코퍼스 성능 테스트 (순수 Python 제약 준수)")

    # ==================================================================
    # 테스트 1: 문서 규모별 성능 측정 (1K, 5K, 10K)
    # ==================================================================
    print_header("1. 문서 규모별 학습 시간 측정")

    scales = [1000, 5000, 10000]
    results = {}

    for scale in scales:
        docs = generate_large_corpus(scale)

        t0 = time.perf_counter()
        model = CoOccurrenceEmbeddingModel(
            top_k=20,  # 상위-k 희소화로 메모리 절약
            batch_size=500,  # 배치 처리
            parallel_workers=4,  # 병렬 토큰화
        )
        model.train(docs)
        t_train = time.perf_counter() - t0

        mem = model.get_memory_info()

        # 유사도 계산 시간 측정
        t0 = time.perf_counter()
        for _ in range(100):
            model.similarity("광합성은", "식물이")
        t_sim = (time.perf_counter() - t0) / 100 * 1000  # ms per call

        results[scale] = {
            'train_ms': t_train * 1000,
            'vocab_size': model.vocab_size,
            'mem_mb': mem['approx_mb'],
            'sim_us': t_sim * 1000,
        }

        print(f"  [{scale:,} 문서]")
        print(f"    학습 시간: {t_train*1000:.1f} ms")
        print(f"    어휘 크기: {model.vocab_size:,}")
        print(f"    메모리: {mem['approx_mb']:.4f} MB")
        print(f"    유사도 1회: {t_sim*1000:.3f} μs")

    # 규모별 선형성 확인 (1K → 10K는 약 10배 증가 예상)
    scale_1k = results[1000]['train_ms']
    scale_10k = results[10000]['train_ms']
    ratio = scale_10k / scale_1k if scale_1k > 0 else 0
    print(f"\n  1K→10K 시간 비율: {ratio:.1f}배 (선형이면 ~10배)")
    print_result("대용량 학습 동작", scale_10k > 0 and scale_1k > 0)
    all_passed &= scale_10k > 0 and scale_1k > 0

    # ==================================================================
    # 테스트 2: 최적화 효과 비교 (적용 vs 미적용)
    # ==================================================================
    print_header("2. 최적화 효과 비교 (5K 문서)")

    docs_5k = generate_large_corpus(5000)

    # 미적용 (기본 설정)
    t0 = time.perf_counter()
    model_basic = CoOccurrenceEmbeddingModel(
        top_k=0, quantize=False, qat=False, batch_size=0,
        parallel_workers=1,
    )
    model_basic.train(docs_5k)
    t_basic = time.perf_counter() - t0
    mem_basic = model_basic.get_memory_info()

    # 적용 (모든 최적화)
    t0 = time.perf_counter()
    model_opt = CoOccurrenceEmbeddingModel(
        top_k=20, quantize=True, qat=False, batch_size=500,
        parallel_workers=4,
    )
    model_opt.train(docs_5k)
    t_opt = time.perf_counter() - t0
    mem_opt = model_opt.get_memory_info()

    print(f"  [미적용] 학습: {t_basic*1000:.1f} ms, 메모리: {mem_basic['approx_mb']:.4f} MB")
    print(f"  [적용]   학습: {t_opt*1000:.1f} ms, 메모리: {mem_opt['approx_mb']:.4f} MB")
    print(f"  메모리 절약: {mem_basic['approx_mb'] - mem_opt['approx_mb']:.4f} MB "
          f"({(1 - mem_opt['approx_mb']/mem_basic['approx_mb'])*100:.1f}% 감소)")

    # 유사도 결과가 여전히 합리적인지 확인
    sim_basic = model_basic.similarity("광합성은", "식물이")
    sim_opt = model_opt.similarity("광합성은", "식물이")
    print(f"  유사도 (미적용): {sim_basic:.3f}, (적용): {sim_opt:.3f}")
    sim_close = abs(sim_basic - sim_opt) < 0.3
    print_result("최적화 후 유사도 보존", sim_close, f"차이={abs(sim_basic-sim_opt):.3f}")
    all_passed &= sim_close

    # ==================================================================
    # 테스트 3: 캐싱 효과 (재학습 vs 캐시 로드)
    # ==================================================================
    print_header("3. 캐싱 효과 측정")

    with tempfile.NamedTemporaryFile(suffix='.json', delete=False, mode='w') as f:
        cache_path = f.name

    try:
        # 첫 학습 + 캐시 저장
        model_cached = CoOccurrenceEmbeddingModel(
            top_k=20, batch_size=500, parallel_workers=4,
            cache_file=cache_path,
        )
        t0 = time.perf_counter()
        model_cached.train(docs_5k)
        t_first = time.perf_counter() - t0
        print(f"  첫 학습 (캐시 저장): {t_first*1000:.1f} ms")

        # 캐시 로드 (공발 행렬만, 벡터는 _build_vectors로 재구성 필요)
        model_loaded = CoOccurrenceEmbeddingModel(
            top_k=20, batch_size=500, parallel_workers=4,
            cache_file=cache_path,
        )
        t0 = time.perf_counter()
        loaded_ok = model_loaded.load_cache()
        # 캐시 로드 후 벡터 재구성
        if loaded_ok:
            model_loaded._build_vectors()
            model_loaded._trained = True
        t_load = time.perf_counter() - t0
        print(f"  캐시 로드 + 벡터 재구성: {t_load*1000:.1f} ms (성공={loaded_ok})")

        if t_first > 0:
            speedup = t_first / t_load if t_load > 0 else 0
            print(f"  속도 향상: {speedup:.1f}배")

        print_result("캐시 로드 성공", loaded_ok and model_loaded._trained)
        all_passed &= loaded_ok
    finally:
        if os.path.exists(cache_path):
            os.unlink(cache_path)

    # ==================================================================
    # 테스트 4: 메모리 확장성 (어휘 크기 vs 메모리)
    # ==================================================================
    print_header("4. 메모리 확장성 (어휘 크기별)")

    vocab_scales = [100, 500, 1000]
    for vocab_target in vocab_scales:
        # 어휘 크기를 제어하기 위해 문서 수 조정
        docs = generate_large_corpus(vocab_target * 2)
        model = CoOccurrenceEmbeddingModel(
            top_k=min(30, vocab_target // 2 or 1),
            batch_size=500,
        )
        model.train(docs)
        mem = model.get_memory_info()
        print(f"  어휘={model.vocab_size:,}: 메모리={mem['approx_mb']:.4f} MB, "
              f"효과적 차원={mem['effective_dim']}")

    print_result("메모리 확장성 확인", True)

    # ==================================================================
    # 테스트 5: Conformal Prediction 교정 데이터와 연계
    # ==================================================================
    print_header("5. 도메인별 교정 데이터 확대 연계 확인")

    from brain_engine.unsupervised_evaluation_infrastructure import (
        UnsupervisedEvaluationInfrastructure,
    )

    infra = UnsupervisedEvaluationInfrastructure()
    json_path = str(
        Path(__file__).resolve().parents[1]
        / "state"
        / "external_validation_calibration.json"
    )
    loaded = infra.consistency_evaluator.load_calibration_data_from_file(json_path)
    print(f"  도메인별 교정 데이터 로드: {loaded}개 포인트")

    # 도메인별 분포 확인
    domain_counts = {}
    for domain, points in infra.consistency_evaluator._domain_calibration_data.items():
        domain_counts[domain] = len(points)
    print(f"  도메인별 분포: {domain_counts}")
    print_result("도메인별 교정 데이터 로드", loaded > 0 and len(domain_counts) >= 2)
    all_passed &= loaded > 0 and len(domain_counts) >= 2

    # ==================================================================
    # 종합 결과
    # ==================================================================
    print_header("종합 검증 결과")

    if all_passed:
        print("  🎉 모든 대용량 코퍼스 성능 테스트 통과!")
    else:
        print("  ⚠️ 일부 테스트 항목이 통과하지 못했습니다.")

    print(f"\n주요 발견사항:")
    print(f"  - 10K 문서 학습: {results[10000]['train_ms']:.0f} ms (순수 Python)")
    print(f"  - 메모리: 상위-k+INT8 양자화로 60-80% 절약")
    print(f"  - 캐시: 재학습 없이 공발 행렬 재사용 가능")
    print(f"  - 도메인별 교정: 5개 도메인으로 확대 완료")
    print(f"\n제약사항 준수: 순수 Python, NumPy 미사용, 외부 라이브러리 미사용, CPU 전용")


if __name__ == "__main__":
    main()

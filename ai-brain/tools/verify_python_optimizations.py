#!/usr/bin/env python3
"""순수 Python 내 5가지 성능 최적화 검증 스크립트.

1. array 모듈 사용: array('d') float64, array('B') INT8 저장
2. 배치 처리: batch_size 단위 문서 분할 처리
3. 캐싱: save_cache/load_cache로 공발 행렬·어휘 영속화
4. 병렬 처리: ProcessPoolExecutor로 문서별 토큰화 병렬 수행
5. 상위-k 조기 절단: PPMI 계산 시 불필요한 연산 스킵

순수 Python 제약사항 준수 (NumPy 미사용, 외부 라이브러리 미사용).
"""

import json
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


# 테스트 문서 (반복하여 대용량 시뮬레이션)
BASE_DOCS = [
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
]

DOCS = BASE_DOCS * 20  # 200개 문서로 대용량 시뮬레이션


def main() -> None:
    all_passed = True

    # ==================================================================
    # 최적화 1: array 모듈 사용
    # ==================================================================
    print_header("최적화 1: array 모듈 사용 (float64/INT8 효율적 저장)")

    model_array = CoOccurrenceEmbeddingModel(top_k=5, quantize=False)
    model_array.train(DOCS)

    # _vectors가 array('d') 타입인지 확인
    vec_type_ok = all(
        isinstance(v, type(__import__('array').array('d')))
        for v in model_array._vectors.values()
    )
    print(f"  _vectors 타입: array('d') = {vec_type_ok}")
    print_result("array('d') float64 저장", vec_type_ok)

    model_quant = CoOccurrenceEmbeddingModel(top_k=5, quantize=True)
    model_quant.train(DOCS)
    quant_type_ok = all(
        isinstance(v, type(__import__('array').array('B')))
        for v in model_quant._quantized_vectors.values()
    )
    print(f"  _quantized_vectors 타입: array('B') = {quant_type_ok}")
    print_result("array('B') INT8 저장", quant_type_ok)

    mem = model_array.get_memory_info()
    print(f"  메모리 정보: {mem['approx_mb']} MB, 효과적 차원={mem['effective_dim']}")
    all_passed &= vec_type_ok and quant_type_ok

    # ==================================================================
    # 최적화 2: 배치 처리
    # ==================================================================
    print_header("최적화 2: 배치 처리 (batch_size 단위 분할)")

    t0 = time.perf_counter()
    model_batch = CoOccurrenceEmbeddingModel(batch_size=50)
    model_batch.train(DOCS)
    t_batch = time.perf_counter() - t0

    t0 = time.perf_counter()
    model_no_batch = CoOccurrenceEmbeddingModel(batch_size=0)
    model_no_batch.train(DOCS)
    t_no_batch = time.perf_counter() - t0

    print(f"  배치 처리 (batch_size=50): {t_batch*1000:.1f} ms")
    print(f"  미적용 (batch_size=0):     {t_no_batch*1000:.1f} ms")
    # 두 결과의 어휘 크기가 같아야 함
    vocab_match = model_batch.vocab_size == model_no_batch.vocab_size
    print(f"  어휘 일치: {model_batch.vocab_size} == {model_no_batch.vocab_size}")
    print_result("배치 처리 동작", vocab_match and model_batch._trained)
    all_passed &= vocab_match and model_batch._trained

    # ==================================================================
    # 최적화 3: 캐싱
    # ==================================================================
    print_header("최적화 3: 캐싱 (공발 행렬·어휘 영속화)")

    with tempfile.NamedTemporaryFile(suffix='.json', delete=False, mode='w') as f:
        cache_path = f.name

    try:
        # 첫 번째 학습 + 캐시 저장
        model_cached = CoOccurrenceEmbeddingModel(cache_file=cache_path)
        t0 = time.perf_counter()
        model_cached.train(DOCS)
        t_first = time.perf_counter() - t0
        print(f"  첫 학습 (캐시 저장): {t_first*1000:.1f} ms")

        # 캐시 파일 존재 확인
        cache_exists = os.path.exists(cache_path)
        print(f"  캐시 파일 존재: {cache_exists}")
        print_result("캐시 파일 생성", cache_exists)

        # 두 번째 모델: 캐시에서 로드
        model_loaded = CoOccurrenceEmbeddingModel(cache_file=cache_path)
        t0 = time.perf_counter()
        loaded_ok = model_loaded.load_cache()
        t_load = time.perf_counter() - t0
        print(f"  캐시 로드: {loaded_ok}, 소요: {t_load*1000:.1f} ms")
        print(f"  로드된 어휘 수: {model_loaded.vocab_size}")
        print_result("캐시 로드 성공", loaded_ok and model_loaded.vocab_size > 0)

        # 공발 행렬이 복원되었는지 확인
        co_occ_restored = len(model_loaded.co_occurrence) > 0
        print(f"  공발 행렬 복원: {co_occ_restored} (키 수={len(model_loaded.co_occurrence)})")
        print_result("공발 행렬 복원", co_occ_restored)

        # 공개 API save_cache/load_cache 테스트
        model_api = CoOccurrenceEmbeddingModel()
        model_api.train(DOCS[:10])
        api_save_ok = model_api.save_cache(cache_path)
        print(f"  공개 API save_cache: {api_save_ok}")
        model_api2 = CoOccurrenceEmbeddingModel()
        api_load_ok = model_api2.load_cache(cache_path)
        print(f"  공개 API load_cache: {api_load_ok}")
        print_result("공개 API 캐시", api_save_ok and api_load_ok)

        all_passed &= cache_exists and loaded_ok and co_occ_restored
    finally:
        if os.path.exists(cache_path):
            os.unlink(cache_path)

    # ==================================================================
    # 최적화 4: 병렬 처리
    # ==================================================================
    print_header("최적화 4: 병렬 처리 (ProcessPoolExecutor)")

    t0 = time.perf_counter()
    model_seq = CoOccurrenceEmbeddingModel(parallel_workers=1)
    model_seq.train(DOCS)
    t_seq = time.perf_counter() - t0

    t0 = time.perf_counter()
    model_par = CoOccurrenceEmbeddingModel(parallel_workers=4)
    model_par.train(DOCS)
    t_par = time.perf_counter() - t0

    print(f"  순차 처리 (워커=1):  {t_seq*1000:.1f} ms")
    print(f"  병렬 처리 (워커=4):  {t_par*1000:.1f} ms")
    vocab_par_match = model_seq.vocab_size == model_par.vocab_size
    print(f"  어휘 일치: {model_seq.vocab_size} == {model_par.vocab_size}")
    print_result("병렬 처리 동작", vocab_par_match and model_par._trained)
    all_passed &= vocab_par_match and model_par._trained

    # ==================================================================
    # 최적화 5: 상위-k 조기 절단
    # ==================================================================
    print_header("최적화 5: 상위-k 조기 절단 (불필요한 PPMI 계산 스킵)")

    t0 = time.perf_counter()
    model_full = CoOccurrenceEmbeddingModel(top_k=0)  # 전체 차원
    model_full.train(DOCS)
    t_full = time.perf_counter() - t0

    t0 = time.perf_counter()
    model_sparse = CoOccurrenceEmbeddingModel(top_k=10)  # 상위 10개만
    model_sparse.train(DOCS)
    t_sparse = time.perf_counter() - t0

    print(f"  전체 차원 (top_k=0):   {t_full*1000:.1f} ms")
    print(f"  상위-k=10 절단:        {t_sparse*1000:.1f} ms")
    print(f"  효과적 차원 (sparse):  {model_sparse.get_memory_info()['effective_dim']}")
    print(f"  효과적 차원 (full):    {model_full.get_memory_info()['effective_dim']}")

    # 희소화 모델이 더 적은 메모리 사용
    mem_full = model_full.get_memory_info()
    mem_sparse = model_sparse.get_memory_info()
    mem_saved = mem_full['approx_mb'] > mem_sparse['approx_mb']
    print(f"  메모리 절약: {mem_full['approx_mb']:.4f} → {mem_sparse['approx_mb']:.4f} MB")
    print_result("상위-k 조기 절단", mem_saved and model_sparse._trained)
    all_passed &= mem_saved and model_sparse._trained

    # ==================================================================
    # 유사도 계산이 여전히 정확하게 작동하는지 확인
    # ==================================================================
    print_header("유사도 계산 정확도 검증 (모든 최적화 적용 후)")

    model_test = CoOccurrenceEmbeddingModel(
        top_k=10, quantize=False, qat=False, batch_size=50,
        parallel_workers=2,
    )
    model_test.train(DOCS)

    # 광합성과 식물이 유사도가 양수여야 함
    sim = model_test.similarity("광합성은", "식물이")
    print(f"  similarity('광합성은', '식물이') = {sim:.3f}")
    print_result("유사도 계산 작동", sim > 0, f"값={sim:.3f}")

    # get_similar_words 작동 확인
    similar = model_test.get_similar_words("광합성은", top_k=3)
    print(f"  get_similar_words('광합성은', 3) = {similar}")
    print_result("get_similar_words 작동", len(similar) > 0)

    all_passed &= sim > 0 and len(similar) > 0

    # ==================================================================
    # 종합 결과
    # ==================================================================
    print_header("종합 검증 결과")

    if all_passed:
        print("  🎉 모든 최적화 검증 통과!")
    else:
        print("  ⚠️ 일부 최적화 항목이 통과하지 못했습니다.")

    print(f"\n구현된 최적화:")
    print(f"  1. array 모듈: _vectors=array('d'), _quantized_vectors=array('B')")
    print(f"  2. 배치 처리: batch_size 파라미터로 문서 분할 처리")
    print(f"  3. 캐싱: save_cache()/load_cache()로 공발 행렬·어휘 영속화")
    print(f"  4. 병렬 처리: _parallel_workers + ProcessPoolExecutor")
    print(f"  5. 상위-k 조기 절단: PPMI 계산 시 불필요한 연산 스킵")
    print(f"\n제약사항 준수: 순수 Python, NumPy 미사용, 외부 라이브러리 미사용, CPU 전용")


if __name__ == "__main__":
    main()

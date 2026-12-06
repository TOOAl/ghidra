#!/usr/bin/env python3
"""현재 시스템 성능 벤치마크 (순수 Python, NumPy 미사용)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.korean_embedding_similarity import (
    CoOccurrenceEmbeddingModel, train_embedding_on_documents,
    get_embedding_similarity,
)
from brain_engine.unsupervised_evaluation_infrastructure import (
    UnsupervisedEvaluationInfrastructure, SituationVariableExtractor,
    ConsistencyEvaluator,
)
from brain_engine.ekg_integration import EKGIntegration
from brain_engine.long_range_context import LongRangeContextTracker
from brain_engine.hallucination_prevention_pipeline import HallucinationPreventionPipeline


def bench(label, fn, n=1):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000
    per_ms = total_ms / n if n > 0 else 0
    print(f'  [{label}] 총 {total_ms:.2f}ms / {n}회 = 단건 {per_ms:.4f}ms')


docs = [
    '서울은 대한민국의 수도이다.',
    '광합성은 식물이 빛 에너지를 화학 에너지로 변환한다.',
    '세종대왕이 한글을 창제하였다.',
    '인공지능은 컴퓨터 과학의 한 분야이다.',
    '조선 후기 실학자들은 실용적인 학문을 추구하였다.',
    '서울이 대한민국의 수도이다.',
    '광합성은 동물이 빛 에너지를 화학 에너지로 변환한다.',
    '한글은 세종대왕이 창제한 그림 문자 체계이다.',
] * 20

print('=' * 60)
print('현재 시스템 성능 벤치마크 (순수 Python, CPU 전용)')
print('=' * 60)

# 1. 임베딩 학습
def train_emb():
    train_embedding_on_documents(docs, window_size=5, min_count=1, parallel_workers=1)
bench('임베딩 학습 (160문서)', train_emb, 1)

model = train_embedding_on_documents(docs, window_size=5, min_count=1, parallel_workers=1)
print(f'  어휘 크기: {model.vocab_size}')

# 2. 유사도 조회
def sim_lookup():
    get_embedding_similarity('서울', '대한민국')
    get_embedding_similarity('광합성', '식물')
bench('유사도 조회 (2000회)', sim_lookup, 1000)

# 3. INT8 양자화 모델
model_q = CoOccurrenceEmbeddingModel(quantize=True)
model_q.window_size = 5
model_q.min_count = 1
model_q.train(docs)
info = model_q.get_memory_info()
print(f'  [INT8 메모리] quantize={info["quantized"]}, approx_bytes={info["approx_total_bytes"]}, mb={info["approx_mb"]:.4f}')
print(f'  [효율화 비율] sparsification_ratio={info["sparsification_ratio"]}')

def int8_sim():
    model_q.int8_similarity('서울', '대한민국')
    model_q.int8_similarity('광합성', '식물')
bench('INT8 유사도 (2000회)', int8_sim, 1000)

# 4. 상황 변수 바인딩
extractor = SituationVariableExtractor()
def bind_ko():
    extractor.bind_variables('서울이 대한민국의 수도이다.', language='ko')
bench('한국어 바인딩 (1000회)', bind_ko, 1000)

def bind_en():
    extractor.bind_variables('Seoul is the capital of South Korea.', language='en')
bench('영어 바인딩 (1000회)', bind_en, 1000)

def bind_ru():
    extractor.bind_variables('Москва - столица России.', language='ru')
bench('러시아어 바인딩 (1000회)', bind_ru, 1000)

# 5. EKG
ekg = EKGIntegration()
def ekg_add():
    for i in range(100):
        ekg.add_node(f'사건{i}', 'event', 0.9)
    for i in range(99):
        ekg.add_edge(f'사건{i}', f'사건{i+1}', 'causal', 0.8, 0.9)
bench('EKG 추가 (100노드+99에지)', ekg_add, 1)

def ekg_lookup():
    ekg._get_edge('사건0', '사건1')
    ekg._get_adjacency('사건50')
bench('EKG O(1) 조회 (2000회)', ekg_lookup, 1000)

# 6. 평가 인프라
infra = UnsupervisedEvaluationInfrastructure()
def eval_infra():
    infra.evaluate([
        {'text': '서울은 대한민국의 수도이다.', 'confidence': 0.9, 'entities': ['서울', '대한민국']},
        {'text': '광합성은 식물이 빛 에너지를 화학 에너지로 변환한다.', 'confidence': 0.85, 'entities': ['광합성', '식물']},
    ], confidence_scores=[0.9, 0.85], enable_selective_prediction=True)
bench('평가 인프라 (2문서)', eval_infra, 10)

# 7. 환각 방지 파이프라인
pipeline = HallucinationPreventionPipeline(confidence_threshold=0.6)
def gate_eval():
    pipeline.evaluate_output('서울은 대한민국의 수도이다.', 0.9, domain='일반')
bench('환각 방지 평가 (100회)', gate_eval, 100)

# 8. 장거리 맥락
tracker = LongRangeContextTracker()
def lrc_extend():
    tracker.get_extended_context('서울은 대한민국의 수도이다.', language='ko')
bench('장거리 맥락 확장 (100회)', lrc_extend, 100)

print()
print('=' * 60)
print('벤치마크 완료')
print('=' * 60)

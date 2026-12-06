#!/usr/bin/env python3
"""
TREK 데이터 기반 경량 미세조정 파이프라인 (연구용, 외부 라이브러리 미사용)

⚠️ 하드웨어 제약:
- GPU 없음, 메모리 3.8Gi (가능 3.4Gi), 디스크 13Gi
- 대용량 모델 학습 불가 → 경량 MLP(다층 퍼셉트론) 기반 CPU 학습만 수행
- KLUE 데이터(CC BY-SA 4.0)는 사용자 승인 전에는 학습·훈련·운영 승격 금지
- TREK 데이터(CC BY 4.0)만 사용 (별도 권리 동의서 불필요)

학습 원리:
- TREK 문서 수준 관계 추출 데이터를 이용해 개체 쌍 간 관계 유형을 예측하는
  경량 신경망을 CPU에서 미세조정한다.
- 학습된 관계 예측기는 기존 규칙 기반 시스템의 신뢰도 보정 및
  후보 관계 필터링에 보조적으로 활용된다.
- 이는 전체 모델 교체가 아닌, 기존 휴리스틱 시스템의 보완 장치이다.

작성일: 2026-11-22 | 상태: 신규 구현 (미세조정 승인 완료, KLUE 제외)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# 경량 MLP (NumPy 미사용, 순수 Python 구현)
# ---------------------------------------------------------------------------

class TinyMLP:
    """NumPy 없이 순수 Python으로 구현한 최소 MLP.

    은닉층 1개, 소프트맥스 출력. 교차 엔트로피 손실 + 확률적 경사 하강법.
    메모리 사용량이 극도로 적어 3.4Gi 환경에서도 학습 가능하다.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, seed: int = 42) -> None:
        rng = random.Random(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        # 가중치 초기화 (Xavier 유사)
        limit_w = math.sqrt(6.0 / (input_dim + hidden_dim))
        limit_v = math.sqrt(6.0 / (hidden_dim + output_dim))
        self.w = [[rng.uniform(-limit_w, limit_w) for _ in range(input_dim + 1)]
                  for _ in range(hidden_dim)]
        self.v = [[rng.uniform(-limit_v, limit_v) for _ in range(hidden_dim + 1)]
                  for _ in range(output_dim)]
        self.updates = 0

    def forward(self, x: list[float]) -> tuple[list[float], list[float]]:
        """순전파. 은닉층 활성화와 출력 확률을 반환."""
        h_in = [1.0] + list(x)
        h = [math.tanh(sum(wj * hj for wj, hj in zip(row, h_in))) for row in self.w]
        v_in = [1.0] + h
        logits = [sum(vj * hj for vj, hj in zip(row, v_in)) for row in self.v]
        m = max(logits) if logits else 0.0
        exps = [math.exp(z - m) for z in logits]
        s = sum(exps)
        probs = [e / s for e in exps] if s > 0 else [1.0 / self.output_dim] * self.output_dim
        return h, probs

    def train_step(self, x: list[float], y: int, lr: float) -> float:
        """한 스텝 학습. 손실 값을 반환."""
        h, p = self.forward(x)
        # 교차 엔트로피 손실
        loss = -math.log(max(p[y], 1e-15))

        # 역전파
        delta_out = [p[i] - (1.0 if i == y else 0.0) for i in range(self.output_dim)]
        delta_hidden = []
        for j in range(self.hidden_dim):
            dh = (1.0 - h[j] * h[j]) * sum(delta_out[k] * self.v[k][j + 1]
                                            for k in range(self.output_dim))
            delta_hidden.append(dh)

        # 가중치 업데이트 (출력층)
        v_in = [1.0] + h
        for k in range(self.output_dim):
            for j in range(len(v_in)):
                self.v[k][j] -= lr * delta_out[k] * v_in[j]

        # 가중치 업데이트 (은닉층)
        x_in = [1.0] + list(x)
        for j in range(self.hidden_dim):
            for i in range(len(x_in)):
                self.w[j][i] -= lr * delta_hidden[j] * x_in[i]

        self.updates += 1
        return loss

    def predict(self, x: list[float]) -> int:
        _, p = self.forward(x)
        return max(range(len(p)), key=lambda i: p[i])

    def checkpoint(self) -> dict:
        return {
            'w': self.w,
            'v': self.v,
            'updates': self.updates,
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'output_dim': self.output_dim,
            'model_type': 'tiny_mlp_cpu_finetune',
        }

    @classmethod
    def load_checkpoint(cls, ckpt: dict) -> 'TinyMLP':
        model = cls(ckpt['input_dim'], ckpt['hidden_dim'], ckpt['output_dim'], seed=0)
        model.w = ckpt['w']
        model.v = ckpt['v']
        model.updates = ckpt['updates']
        return model


# ---------------------------------------------------------------------------
# TREK 데이터 로더
# ---------------------------------------------------------------------------

@dataclass
class TREKRelationSample:
    """TREK 관계 추출 샘플."""
    head_entity: str
    tail_entity: str
    relation: str
    sentence: str
    head_pos: tuple[int, int]
    tail_pos: tuple[int, int]
    sent_id: int
    doc_id: str


def load_trek_relation_samples(
    file_path: str,
    max_samples: Optional[int] = None,
) -> list[TREKRelationSample]:
    """TREK JSON 파일에서 관계 추출 샘플을 로드한다.

    TREK 데이터 구조:
    - content_id: 문서 ID
    - vertexSet: 개체 목록 (pos, type, sent_id, name, id)
    - labels: 관계 라벨 (r, h, t, r_name)
    - sents: 문장 토큰 목록

    Args:
        file_path: TREK JSON 파일 경로
        max_samples: 최대 샘플 수 (메모리 제한용, None이면 전체)

    Returns:
        list[TREKRelationSample]: 관계 추출 샘플 목록
    """
    samples: list[TREKRelationSample] = []
    if not os.path.exists(file_path):
        raise FileNotFoundError(f'파일을 찾을 수 없습니다: {file_path}')

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not isinstance(data, list):
        return samples

    relation_count = 0
    for doc in data:
        content_id = doc.get('content_id', '')
        sents = doc.get('sents', [])
        vertex_set = doc.get('vertexSet', [])
        labels = doc.get('labels', [])

        # 개체 인덱스 → (대표명, 타입, 문장 ID, 위치) 매핑
        entity_info = {}
        for mentions in vertex_set:
            if not mentions:
                continue
            ent_id = mentions[0].get('id', 0)
            ent_name = mentions[0].get('name', f'entity_{ent_id}')
            ent_type = mentions[0].get('type', 'UNKNOWN')
            # 첫 번째 언급의 위치 사용
            first_pos = mentions[0].get('pos', [0, 0])
            first_sent = mentions[0].get('sent_id', 0)
            entity_info[ent_id] = {
                'name': ent_name,
                'type': ent_type,
                'pos': tuple(first_pos),
                'sent_id': first_sent,
            }

        for label in labels:
            head_idx = label.get('h', -1)
            tail_idx = label.get('t', -1)
            rel_id = label.get('r', 'Na')
            rel_name = label.get('r_name', '')

            if head_idx < 0 or tail_idx < 0:
                continue
            if head_idx not in entity_info or tail_idx not in entity_info:
                continue

            head_info = entity_info[head_idx]
            tail_info = entity_info[tail_idx]

            # 문장 재구성
            sent_tokens = sents[head_info['sent_id']] if head_info['sent_id'] < len(sents) else []
            sentence = ' '.join(str(t) for t in sent_tokens) if isinstance(sent_tokens, list) else str(sent_tokens)

            sample = TREKRelationSample(
                head_entity=head_info['name'],
                tail_entity=tail_info['name'],
                relation=rel_name,
                sentence=sentence,
                head_pos=head_info['pos'],
                tail_pos=tail_info['pos'],
                sent_id=head_info['sent_id'],
                doc_id=content_id,
            )
            samples.append(sample)
            relation_count += 1

            if max_samples is not None and len(samples) >= max_samples:
                break

        if max_samples is not None and len(samples) >= max_samples:
            break

    return samples


# ---------------------------------------------------------------------------
# 특성 추출기 (개체 쌍 → 수치 벡터)
# ---------------------------------------------------------------------------

RELATION_TYPES = (
    'Na', 'per:title', 'per:employee_of', 'per:origin', 'per:member_of',
    'per:founder_of', 'per:spouse', 'per:children', 'per:parents', 'per:siblings',
    'per:other_family', 'per:alternate_names', 'per:colleagues', 'per:place_of_birth',
    'per:place_of_death', 'per:place_of_residence', 'per:product', 'per:religion',
    'per:schools_attended', 'org:founded', 'org:founded_by',
    'org:top_members/employees', 'org:member_of', 'org:members', 'org:subsidiaries',
    'org:parents', 'org:alternate_names', 'org:place_of_headquarters',
    'org:political/religious_affiliation', 'org:product', 'org:dissolved',
    'loc:contains', 'loc:located_in', 'no_relation',
)


def relation_to_id(relation: str) -> int:
    """관계 유형을 정수 ID로 변환."""
    try:
        return RELATION_TYPES.index(relation)
    except ValueError:
        return RELATION_TYPES.index('no_relation') if 'no_relation' in RELATION_TYPES else 0


def id_to_relation(rid: int) -> str:
    """정수 ID를 관계 유형으로 변환."""
    if 0 <= rid < len(RELATION_TYPES):
        return RELATION_TYPES[rid]
    return 'unknown'


def extract_features(sample: TREKRelationSample, vocab: dict[str, int]) -> list[float]:
    """개체 쌍 샘플에서 수치 특성을 추출한다.

    특성:
    1. 개체 타입 원-핫 인코딩 (head, tail)
    2. 개체 간 문장 거리 (같은 문장인지)
    3. 개체 위치 거리 (토큰 기준)
    4. 개체명 길이
    5. 개체명 유사도 (문자 n-gram 중첩)
    6. 문장 길이
    """
    feats: list[float] = []

    # 1-2. 개체 타입 (원-핫, 단순화: 타입 이름을 해시로 인덱스)
    head_type_idx = hash(sample.head_entity) % 10
    tail_type_idx = hash(sample.tail_entity) % 10
    for i in range(10):
        feats.append(1.0 if head_type_idx == i else 0.0)
        feats.append(1.0 if tail_type_idx == i else 0.0)

    # 3. 같은 문장 여부
    # (head와 tail이 같은 문장에 있으면 1.0, 아니면 0.0)
    same_sent = 1.0  # TREK에서는 labels가 같은 문서 내 관계이므로 일반적으로 1.0
    feats.append(same_sent)

    # 4. 개체 간 위치 거리 (정규화)
    h_start, h_end = sample.head_pos
    t_start, t_end = sample.tail_pos
    pos_dist = abs(h_start - t_start)
    feats.append(min(1.0, pos_dist / 50.0))  # 0~1 정규화

    # 5. 개체명 길이 (정규화)
    feats.append(min(1.0, len(sample.head_entity) / 20.0))
    feats.append(min(1.0, len(sample.tail_entity) / 20.0))

    # 6. 개체명 유사도 (문자 2-gram 중첩)
    def bigrams(s: str) -> set:
        s2 = ''.join(s.split())
        return {s2[i:i+2] for i in range(len(s2) - 1)} if len(s2) >= 2 else set(s2)

    h_bg = bigrams(sample.head_entity)
    t_bg = bigrams(sample.tail_entity)
    if h_bg and t_bg:
        sim = len(h_bg & t_bg) / len(h_bg | t_bg)
    else:
        sim = 0.0
    feats.append(sim)

    # 7. 문장 길이 (정규화)
    feats.append(min(1.0, len(sample.sentence) / 200.0))

    return feats


def build_vocab(samples: list[TREKRelationSample]) -> dict[str, int]:
    """샘플에서 어휘를 구성한다 (향후 확장용)."""
    vocab: dict[str, int] = {}
    idx = 0
    for sample in samples:
        for token in sample.sentence.split():
            if token not in vocab:
                vocab[token] = idx
                idx += 1
    return vocab


# ---------------------------------------------------------------------------
# 미세조정 파이프라인
# ---------------------------------------------------------------------------

@dataclass
class FineTuneResult:
    """미세조정 결과."""
    train_samples: int
    test_samples: int
    train_accuracy: float
    test_accuracy: float
    relation_distribution: dict[str, int]
    training_time_seconds: float
    model_checkpoint_path: str
    notes: str = ''


def run_trek_finetune(
    train_path: str = "research/alternative_datasets/trek_data/dev.json",
    test_path: str = "research/alternative_datasets/trek_data/test.json",
    rel2id_path: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    hidden_dim: int = 32,
    lr: float = 0.05,
    epochs: int = 20,
    seed: int = 42,
    output_dir: str = "research/alternative_datasets",
) -> FineTuneResult:
    """TREK 데이터로 경량 MLP 미세조정을 실행한다.

    Args:
        train_path: 학습용 TREK JSON 경로 (CC BY 4.0)
        test_path: 평가용 TREK JSON 경로 (CC BY 4.0)
        rel2id_path: 관계 ID 매핑 파일 (선택)
        max_train_samples: 최대 학습 샘플 수 (메모리 제한)
        max_test_samples: 최대 평가 샘플 수 (메모리 제한)
        hidden_dim: 은닉층 차원 (경량 모델용 32)
        lr: 학습률
        epochs: 학습 에폭 수
        seed: 난수 시드
        output_dir: 모델 체크포인트 저장 디렉터리

    Returns:
        FineTuneResult: 미세조정 결과
    """
    rng = random.Random(seed)

    print('=' * 60)
    print('TREK 데이터 기반 경량 미세조정 시작')
    print('=' * 60)
    print('데이터셋: TREK (CC BY 4.0)')
    print('KLUE 데이터: 미사용 (CC BY-SA 4.0, 승인 필요)')
    print('하드웨어: CPU 전용, 메모리 제한 환경')
    print()

    # 1. 데이터 로드
    print('[1/5] TREK 데이터 로드 중...')
    train_samples = load_trek_relation_samples(train_path, max_samples=max_train_samples)
    test_samples = load_trek_relation_samples(test_path, max_samples=max_test_samples)
    print('  학습 샘플: %d건' % len(train_samples))
    print('  평가 샘플: %d건' % len(test_samples))

    # 관계 분포
    rel_dist: dict[str, int] = {}
    for s in train_samples:
        rel_dist[s.relation] = rel_dist.get(s.relation, 0) + 1
    print('  관계 유형 수: %d개' % len(rel_dist))
    for rel, count in sorted(rel_dist.items(), key=lambda x: -x[1])[:10]:
        print('    %s: %d건' % (rel, count))

    # 2. 특성 추출
    print()
    print('[2/5] 특성 추출 중...')
    vocab = build_vocab(train_samples)
    print('  어휘 크기: %d개 토큰' % len(vocab))

    X_train = [extract_features(s, vocab) for s in train_samples]
    y_train = [relation_to_id(s.relation) for s in train_samples]

    X_test = [extract_features(s, vocab) for s in test_samples]
    y_test = [relation_to_id(s.relation) for s in test_samples]

    input_dim = len(X_train[0]) if X_train else 0
    output_dim = len(RELATION_TYPES)
    print('  입력 차원: %d, 출력 차원: %d' % (input_dim, output_dim))

    # 3. 모델 생성 및 학습
    print()
    print('[3/5] 모델 학습 중 (CPU, %d 에폭)...' % epochs)
    model = TinyMLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim, seed=seed)

    start_time = time.time()
    for epoch in range(epochs):
        # 셔플
        combined = list(zip(X_train, y_train))
        rng.shuffle(combined)
        X_train_shuf, y_train_shuf = zip(*combined)

        total_loss = 0.0
        for x, y in zip(X_train_shuf, y_train_shuf):
            loss = model.train_step(x, y, lr)
            total_loss += loss

        avg_loss = total_loss / len(X_train_shuf)

        # 주기적으로 진행 상황 출력
        if (epoch + 1) % 5 == 0 or epoch == 0:
            # 학습 정확도
            correct = sum(1 for x, y in zip(X_train, y_train) if model.predict(x) == y)
            train_acc = correct / len(X_train)
            print('  Epoch %d/%d: 손실=%.4f, 학습 정확도=%.3f' % (epoch + 1, epochs, avg_loss, train_acc))

    train_time = time.time() - start_time
    print('  학습 완료: %.2f초, 업데이트=%d회' % (train_time, model.updates))

    # 4. 평가
    print()
    print('[4/5] 평가 중...')
    correct_test = sum(1 for x, y in zip(X_test, y_test) if model.predict(x) == y)
    test_accuracy = correct_test / len(X_test) if X_test else 0.0

    correct_train = sum(1 for x, y in zip(X_train, y_train) if model.predict(x) == y)
    train_accuracy = correct_train / len(X_train) if X_train else 0.0

    print('  학습 정확도: %.3f' % train_accuracy)
    print('  평가 정확도: %.3f' % test_accuracy)

    # 관계별 정확도
    relation_correct: dict[str, int] = {}
    relation_total: dict[str, int] = {}
    for x, y, sample in zip(X_test, y_test, test_samples):
        pred = model.predict(x)
        rel = sample.relation
        relation_total[rel] = relation_total.get(rel, 0) + 1
        if pred == y:
            relation_correct[rel] = relation_correct.get(rel, 0) + 1

    print()
    print('  관계별 평가 정확도 (상위 10개):')
    for rel in sorted(relation_total.keys(), key=lambda r: -relation_total[r])[:10]:
        acc = relation_correct.get(rel, 0) / relation_total[rel]
        print('    %s: %.3f (%d/%d)' % (rel, acc, relation_correct.get(rel, 0), relation_total[rel]))

    # 5. 모델 저장
    print()
    print('[5/5] 모델 저장 중...')
    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = os.path.join(output_dir, 'trek_finetune_checkpoint.json')
    ckpt = model.checkpoint()
    ckpt['relation_types'] = list(RELATION_TYPES)
    ckpt['input_dim'] = input_dim
    ckpt['vocab_size'] = len(vocab)
    ckpt['train_accuracy'] = train_accuracy
    ckpt['test_accuracy'] = test_accuracy
    ckpt['training_time_seconds'] = train_time
    ckpt['license'] = 'CC BY 4.0 (TREK)'
    ckpt['excluded_datasets'] = ['KLUE (CC BY-SA 4.0, 승인 필요)']

    with open(ckpt_path, 'w', encoding='utf-8') as f:
        json.dump(ckpt, f, ensure_ascii=False, indent=2)
    print('  체크포인트 저장: %s' % ckpt_path)

    # SHA-256 해시 계산
    with open(ckpt_path, 'rb') as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    print('  SHA-256: %s' % sha256)

    print()
    print('=' * 60)
    print('미세조정 완료')
    print('=' * 60)

    return FineTuneResult(
        train_samples=len(train_samples),
        test_samples=len(test_samples),
        train_accuracy=train_accuracy,
        test_accuracy=test_accuracy,
        relation_distribution=rel_dist,
        training_time_seconds=train_time,
        model_checkpoint_path=ckpt_path,
        notes='TREK CC BY 4.0 데이터 사용, KLUE 미사용, CPU 전용 경량 MLP',
    )


if __name__ == '__main__':
    run_trek_finetune()

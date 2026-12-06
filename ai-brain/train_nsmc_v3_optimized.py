#!/usr/bin/env python3
"""NSMC v3 모델 학습 - 특성 추출 최적화 버전 (고속)."""

import sys
import os
import time
import math
import random
from collections import Counter
from typing import Optional

sys.path.insert(0, '/home/user/ghidra/ai-brain')

# KoreanMorphAnalyzer import 없이 직접 구현 (속도 최적화)
import re

def simple_tokenize(text: str) -> list[str]:
    """간단한 공백 기준 토큰화 (형태소 분석기 없이 고속 처리)."""
    # 특수문자 제거, 소문자화, 공백 기준 분할
    text = re.sub(r'[^\w\s가-힣]', ' ', text)
    tokens = [t.strip() for t in text.split() if t.strip()]
    return tokens


def load_nsmc(path: str, max_samples: Optional[int] = None):
    texts = []
    labels = []
    with open(path, 'r', encoding='utf-8') as f:
        f.readline()  # header
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                texts.append(parts[1])
                labels.append(int(parts[2]))
    return texts, labels


def build_vocab(train_texts: list[str], train_labels: list[int], vocab_size: int = 300) -> list[str]:
    word_freq = Counter()
    pos_word_freq = Counter()
    neg_word_freq = Counter()

    for text, label in zip(train_texts, train_labels):
        tokens = simple_tokenize(text)
        for t in tokens:
            word_freq[t] += 1
            if label == 1:
                pos_word_freq[t] += 1
            else:
                neg_word_freq[t] += 1

    word_scores = {}
    for word, freq in word_freq.items():
        if freq < 3:
            continue
        pos = pos_word_freq.get(word, 0)
        neg = neg_word_freq.get(word, 0)
        total = pos + neg
        sentiment_strength = abs(pos - neg) / max(total, 1)
        score = sentiment_strength * math.log1p(freq)
        word_scores[word] = score

    sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
    top_words = [w for w, _ in sorted_words[:vocab_size]]
    return top_words


class FastNSMCModel:
    """고속 NSMC polarity 모델 - 순수 Python, 특성 추출 최적화."""

    def __init__(self, input_dim: int = 306, hidden_dim: int = 96, seed: int = 42):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = 2
        self.seed = seed
        self.word_to_idx: dict[str, int] = {}
        self.top_words: list[str] = []

        rng = random.Random(seed)
        limit_w = math.sqrt(6.0 / (input_dim + hidden_dim))
        limit_v = math.sqrt(6.0 / (self.output_dim + hidden_dim))
        self.w = [[rng.uniform(-limit_w, limit_w) for _ in range(input_dim + 1)]
                  for _ in range(hidden_dim)]
        self.v = [[rng.uniform(-limit_v, limit_v) for _ in range(hidden_dim + 1)]
                  for _ in range(self.output_dim)]

    def set_vocab(self, top_words: list[str]):
        self.top_words = list(top_words)
        self.word_to_idx = {w: i for i, w in enumerate(top_words)}
        self.input_dim = 2 + len(top_words) + min(100, len(top_words)) + 4

        rng = random.Random(self.seed)
        limit_w = math.sqrt(6.0 / (self.input_dim + self.hidden_dim))
        limit_v = math.sqrt(6.0 / (self.hidden_dim + self.output_dim))
        self.w = [[rng.uniform(-limit_w, limit_w) for _ in range(self.input_dim + 1)]
                  for _ in range(self.hidden_dim)]
        self.v = [[rng.uniform(-limit_v, limit_v) for _ in range(self.hidden_dim + 1)]
                  for _ in range(self.output_dim)]

    def extract_features(self, text: str) -> list[float]:
        tokens = simple_tokenize(text)
        token_set = set(tokens)

        feats = [
            min(1.0, len(text) / 200.0),
            min(1.0, len(tokens) / 50.0),
        ]

        n_vocab = len(self.top_words)
        for i in range(n_vocab):
            word = self.top_words[i]
            count = tokens.count(word)
            feats.append(min(1.0, math.log1p(count) / math.log1p(10.0)))

        n_bigram = min(100, n_vocab)
        bigram_set = set()
        for i in range(len(tokens) - 1):
            bigram_set.add((tokens[i], tokens[i + 1]))

        for i in range(n_bigram):
            word = self.top_words[i]
            found = any(word in bg for bg in bigram_set)
            feats.append(1.0 if found else 0.0)

        # 감정 사전 특성 (간단한 긍정/부정 단어 세트)
        _POS = {'좋다', '좋은', '최고', '훌륭', '멋지', '재미있다', '재밌다', '즐겁',
                '감동', '만족', '추천', '명작', '걸작', '완벽', '뛰어났', '우수',
                '기대', '긍정', '호평', '인기', '사랑', '행복', '기쁘', '흥미'}
        _NEG = {'나쁘다', '나쁜', '최악', '별로', '싫다', '싫은', '실망', '지루',
                '화나', '화남', '분노', '짜증', '혐오', '실패', '잘못', '부정',
                '비판', '형편없', '노잼', '최악의', '시간 낭비'}

        pos_count = sum(1 for t in tokens if t in _POS)
        neg_count = sum(1 for t in tokens if t in _NEG)
        pos_minus_neg = pos_count - neg_count

        feats.append(min(1.0, pos_count / 10.0))
        feats.append(min(1.0, neg_count / 10.0))
        feats.append(0.0)  # 부정사 (간소화)
        feats.append(max(-1.0, min(1.0, pos_minus_neg / 10.0)))

        return feats

    def forward(self, x):
        h_in = [1.0] + list(x)
        h = [math.tanh(sum(wj * hj for wj, hj in zip(row, h_in))) for row in self.w]
        v_in = [1.0] + h
        logits = [sum(vj * hj for vj, hj in zip(row, v_in)) for row in self.v]
        m = max(logits) if logits else 0.0
        exps = [math.exp(z - m) for z in logits]
        s = sum(exps)
        probs = [e / s for e in exps] if s > 0 else [0.5, 0.5]
        return h, probs

    def train_step(self, x, y, lr, l2=0.0001):
        h, p = self.forward(x)
        loss = -math.log(max(p[y], 1e-15))

        delta_out = [p[i] - (1.0 if i == y else 0.0) for i in range(self.output_dim)]
        delta_hidden = []
        for j in range(self.hidden_dim):
            dh = (1.0 - h[j] * h[j]) * sum(delta_out[k] * self.v[k][j + 1]
                                           for k in range(self.output_dim))
            delta_hidden.append(dh)

        v_in = [1.0] + h
        for k in range(self.output_dim):
            for j in range(len(v_in)):
                self.v[k][j] -= lr * (delta_out[k] * v_in[j] + l2 * self.v[k][j])

        x_in = [1.0] + list(x)
        for j in range(self.hidden_dim):
            for i in range(len(x_in)):
                self.w[j][i] -= lr * (delta_hidden[j] * x_in[i] + l2 * self.w[j][i])

        return loss

    def predict(self, x):
        _, p = self.forward(x)
        return 1 if p[1] > p[0] else 0

    def classify(self, text):
        x = self.extract_features(text)
        probs = self.predict_proba(x)
        label = 'positive' if probs[1] > probs[0] else 'negative'
        return {'label': label, 'confidence': max(probs), 'probability': probs}

    def predict_proba(self, x):
        _, p = self.forward(x)
        return p

    def save(self, file_path):
        import json
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        ckpt = {
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'output_dim': self.output_dim,
            'seed': self.seed,
            'top_words': self.top_words,
            'w': self.w,
            'v': self.v,
        }
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(ckpt, f, ensure_ascii=False, indent=2)


def evaluate(model, features, labels):
    correct = 0
    for x, y in zip(features, labels):
        if model.predict(x) == y:
            correct += 1
    return correct / len(labels)


def main():
    print("=" * 60)
    print("NSMC v3 모델 학습 - 특성 추출 최적화 버전")
    print("=" * 60)

    print("\n[1/4] NSMC 데이터 로드 중...")
    train_texts, train_labels = load_nsmc(
        '/home/user/ghidra/ai-brain/research/alternative_datasets/nsmc_repo/ratings_train.txt',
        max_samples=15000,
    )
    test_texts, test_labels = load_nsmc(
        '/home/user/ghidra/ai-brain/research/alternative_datasets/nsmc_repo/ratings_test.txt',
        max_samples=5000,
    )
    print(f"  훈련: {len(train_texts)}개, 테스트: {len(test_texts)}개")

    print("\n[2/4] 어휘 구성 및 특성 사전 계산 중...")
    top_words = build_vocab(train_texts, train_labels, vocab_size=300)
    print(f"  어휘 수: {len(top_words)}개")
    print(f"  상위 20개: {top_words[:20]}")

    model = FastNSMCModel(input_dim=306, hidden_dim=96, seed=42)
    model.set_vocab(top_words)

    train_features = [model.extract_features(t) for t in train_texts]
    test_features = [model.extract_features(t) for t in test_texts]
    print(f"  특성 계산 완료")

    print("\n[3/4] 모델 학습 중 (12 에포크, 배치 64)...")
    n = len(train_features)
    indices = list(range(n))
    best_test_acc = 0.0

    for epoch in range(12):
        current_lr = 0.05 * (0.88 ** epoch)
        epoch_loss = 0.0
        correct = 0

        rng = random.Random(42 + epoch)
        rng.shuffle(indices)

        for start in range(0, n, 64):
            batch_idx = indices[start:start + 64]
            batch_loss = 0.0

            for idx in batch_idx:
                x = train_features[idx]
                y = train_labels[idx]
                loss = model.train_step(x, y, current_lr)
                batch_loss += loss

                _, p = model.forward(x)
                pred = 1 if p[1] > p[0] else 0
                if pred == y:
                    correct += 1

            epoch_loss += batch_loss

        train_acc = correct / n
        epoch_loss /= n

        test_acc = evaluate(model, test_features, test_labels)
        if test_acc > best_test_acc:
            best_test_acc = test_acc

        print(
            f'Epoch {epoch + 1}/12: loss={epoch_loss:.4f}, '
            f'train_acc={train_acc:.4f}, test_acc={test_acc:.4f}, '
            f'lr={current_lr:.6f}'
        )

    final_test_acc = evaluate(model, test_features, test_labels)
    final_train_acc = evaluate(model, train_features[:5000], train_labels[:5000])

    print(f"\n  훈련 정확도 (5K): {final_train_acc:.4f}")
    print(f"  테스트 정확도 (5K): {final_test_acc:.4f}")

    model_path = '/home/user/ghidra/ai-brain/research/alternative_datasets/nsmc_model_v3.json'
    model.save(model_path)
    print(f"\n  모델 저장: {model_path}")

    print("\n" + "=" * 60)
    print("v2 vs v3 비교")
    print("=" * 60)
    print(f"  테스트 정확도: 0.5563 (v2) → {final_test_acc:.4f} (v3)")
    print(f"  개선: {(final_test_acc - 0.5563) * 100:.2f}%p")
    print("=" * 60)


if __name__ == '__main__':
    main()
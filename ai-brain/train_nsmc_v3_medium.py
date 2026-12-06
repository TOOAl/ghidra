#!/usr/bin/env python3
"""NSMC v3 모델 학습 - 중간 규모 (8K 샘플, 6 에포크)."""

import sys
import os
import time
import math
import random
import re
from collections import Counter
from typing import Optional

sys.path.insert(0, '/home/user/ghidra/ai-brain')


def simple_tokenize(text: str) -> list[str]:
    text = re.sub(r'[^\w\s가-힣]', ' ', text)
    return [t.strip() for t in text.split() if t.strip()]


def load_nsmc(path: str, max_samples: Optional[int] = None):
    texts = []
    labels = []
    with open(path, 'r', encoding='utf-8') as f:
        f.readline()
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                texts.append(parts[1])
                labels.append(int(parts[2]))
    return texts, labels


def build_vocab(train_texts, train_labels, vocab_size=200):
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
        ss = abs(pos - neg) / max(total, 1)
        word_scores[word] = ss * math.log1p(freq)
    sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
    return [w for w, _ in sorted_words[:vocab_size]]


class MediumNSMC:
    def __init__(self, input_dim=206, hidden_dim=64, seed=42):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = 2
        self.seed = seed
        self.top_words = []
        rng = random.Random(seed)
        lw = math.sqrt(6.0 / (input_dim + hidden_dim))
        lv = math.sqrt(6.0 / (self.output_dim + hidden_dim))
        self.w = [[rng.uniform(-lw, lw) for _ in range(input_dim + 1)] for _ in range(hidden_dim)]
        self.v = [[rng.uniform(-lv, lv) for _ in range(hidden_dim + 1)] for _ in range(self.output_dim)]

    def set_vocab(self, top_words):
        self.top_words = list(top_words)
        self.input_dim = 2 + len(top_words) + min(100, len(top_words)) + 4
        rng = random.Random(self.seed)
        lw = math.sqrt(6.0 / (self.input_dim + self.hidden_dim))
        lv = math.sqrt(6.0 / (self.hidden_dim + self.output_dim))
        self.w = [[rng.uniform(-lw, lw) for _ in range(self.input_dim + 1)] for _ in range(self.hidden_dim)]
        self.v = [[rng.uniform(-lv, lv) for _ in range(self.hidden_dim + 1)] for _ in range(self.output_dim)]

    def extract_features(self, text):
        tokens = simple_tokenize(text)
        feats = [min(1.0, len(text) / 200.0), min(1.0, len(tokens) / 50.0)]
        for i in range(len(self.top_words)):
            count = tokens.count(self.top_words[i])
            feats.append(min(1.0, math.log1p(count) / math.log1p(10.0)))
        n_bg = min(100, len(self.top_words))
        bigram_set = set((tokens[i], tokens[i+1]) for i in range(len(tokens)-1))
        for i in range(n_bg):
            word = self.top_words[i]
            feats.append(1.0 if any(word in bg for bg in bigram_set) else 0.0)
        _POS = {'좋다','좋은','최고','훌륭','멋지','재미있다','재밌다','즐겁','감동','만족','추천','완벽','우수','긍정','호평','행복','기쁘','재미있','감동적','놀랍','인상적'}
        _NEG = {'나쁘다','나쁜','최악','별로','싫다','싫은','실망','지루','화나','화남','분노','짜증','실패','잘못','부정','형편없','노잼','최악의','형편없다','싫증'}
        pos_c = sum(1 for t in tokens if t in _POS)
        neg_c = sum(1 for t in tokens if t in _NEG)
        feats.append(min(1.0, pos_c / 10.0))
        feats.append(min(1.0, neg_c / 10.0))
        feats.append(0.0)
        feats.append(max(-1.0, min(1.0, (pos_c - neg_c) / 10.0)))
        return feats

    def forward(self, x):
        h_in = [1.0] + list(x)
        h = [math.tanh(sum(wj * hj for wj, hj in zip(row, h_in))) for row in self.w]
        v_in = [1.0] + h
        logits = [sum(vj * hj for vj, hj in zip(row, v_in)) for row in self.v]
        m = max(logits) if logits else 0.0
        exps = [math.exp(z - m) for z in logits]
        s = sum(exps)
        return h, [e / s for e in exps] if s > 0 else [0.5, 0.5]

    def train_step(self, x, y, lr, l2=0.0001):
        h, p = self.forward(x)
        loss = -math.log(max(p[y], 1e-15))
        delta_out = [p[i] - (1.0 if i == y else 0.0) for i in range(self.output_dim)]
        delta_hidden = [(1.0 - h[j]*h[j]) * sum(delta_out[k] * self.v[k][j+1] for k in range(self.output_dim)) for j in range(self.hidden_dim)]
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

    def save(self, file_path):
        import json
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        ckpt = {'input_dim': self.input_dim, 'hidden_dim': self.hidden_dim,
                'output_dim': self.output_dim, 'seed': self.seed,
                'top_words': self.top_words, 'w': self.w, 'v': self.v}
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(ckpt, f, ensure_ascii=False, indent=2)


def evaluate(model, features, labels):
    return sum(1 for x, y in zip(features, labels) if model.predict(x) == y) / len(labels)


def main():
    print("=" * 60)
    print("NSMC v3 모델 학습 - 중간 규모 (8K 샘플, 6 에포크)")
    print("=" * 60)

    print("\n[1/3] 데이터 로드...")
    train_texts, train_labels = load_nsmc(
        '/home/user/ghidra/ai-brain/research/alternative_datasets/nsmc_repo/ratings_train.txt',
        max_samples=8000,
    )
    test_texts, test_labels = load_nsmc(
        '/home/user/ghidra/ai-brain/research/alternative_datasets/nsmc_repo/ratings_test.txt',
        max_samples=4000,
    )
    print(f"  훈련: {len(train_texts)}, 테스트: {len(test_texts)}")

    print("\n[2/3] 어휘 및 특성 계산...")
    top_words = build_vocab(train_texts, train_labels, vocab_size=200)
    print(f"  어휘: {len(top_words)}개")

    model = MediumNSMC(input_dim=206, hidden_dim=64, seed=42)
    model.set_vocab(top_words)
    train_feats = [model.extract_features(t) for t in train_texts]
    test_feats = [model.extract_features(t) for t in test_texts]

    print("\n[3/3] 학습 (6 에포크)...")
    n = len(train_feats)
    indices = list(range(n))
    best_test = 0.0
    best_epoch = 0

    for epoch in range(6):
        rng = random.Random(42 + epoch)
        rng.shuffle(indices)
        correct = 0
        for start in range(0, n, 64):
            for idx in indices[start:start+64]:
                model.train_step(train_feats[idx], train_labels[idx], 0.05)
                _, p = model.forward(train_feats[idx])
                if (1 if p[1] > p[0] else 0) == train_labels[idx]:
                    correct += 1
        train_acc = correct / n
        test_acc = evaluate(model, test_feats, test_labels)
        if test_acc > best_test:
            best_test = test_acc
            best_epoch = epoch + 1
        print(f"  Epoch {epoch+1}/6: train_acc={train_acc:.4f}, test_acc={test_acc:.4f}")

    print(f"\n  최고 테스트 정확도: {best_test:.4f} (에포크 {best_epoch})")
    print(f"  v2(0.5563) 대비 개선: {(best_test - 0.5563)*100:.2f}%p")

    model_path = '/home/user/ghidra/ai-brain/research/alternative_datasets/nsmc_model_v3.json'
    model.save(model_path)
    print(f"  모델 저장: {model_path}")


if __name__ == '__main__':
    main()
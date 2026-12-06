#!/usr/bin/env python3
"""NSMC v3 모델 학습 스크립트."""

import sys
import os
import time
import re
import math
from collections import Counter
from typing import Optional

sys.path.insert(0, '/home/user/ghidra/ai-brain')

from brain_engine.nsmc_polarity_model import (
    NSMCPolarityModel, _POSITIVE_WORDS, _NEGATIVE_WORDS,
)


def load_nsmc(path: str, max_samples: Optional[int] = None):
    """NSMC 데이터를 로드한다."""
    texts = []
    labels = []
    with open(path, 'r', encoding='utf-8') as f:
        header = f.readline()  # id\tdocument\tlabel
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                texts.append(parts[1])
                labels.append(int(parts[2]))
    return texts, labels


def build_vocab(train_texts: list[str], train_labels: list[int], vocab_size: int = 500) -> list[str]:
    """빈도수 + 감정 상관도 기반으로 어휘를 구성한다."""
    word_freq = Counter()
    pos_word_freq = Counter()
    neg_word_freq = Counter()

    for text, label in zip(train_texts, train_labels):
        tokens = text.split()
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


def evaluate(model, texts: list[str], labels: list[int], max_samples: Optional[int] = None) -> float:
    n = len(texts)
    if max_samples:
        n = min(n, max_samples)
    correct = 0
    for i in range(n):
        x = model.extract_features(texts[i])
        pred = model.predict(x)
        if pred == labels[i]:
            correct += 1
    return correct / n


def main():
    print("=" * 60)
    print("NSMC v3 모델 학습")
    print("=" * 60)

    print("\n[1/5] NSMC 데이터 로드 중...")
    train_texts, train_labels = load_nsmc(
        '/home/user/ghidra/ai-brain/research/alternative_datasets/nsmc_repo/ratings_train.txt',
        max_samples=50000,
    )
    test_texts, test_labels = load_nsmc(
        '/home/user/ghidra/ai-brain/research/alternative_datasets/nsmc_repo/ratings_test.txt',
        max_samples=10000,
    )
    print(f"  훈련 데이터: {len(train_texts)}개")
    print(f"  테스트 데이터: {len(test_texts)}개")
    pos_train = sum(1 for l in train_labels if l == 1)
    neg_train = sum(1 for l in train_labels if l == 0)
    print(f"  긍정: {pos_train}개, 부정: {neg_train}개")

    print("\n[2/5] 어휘 구성 중...")
    top_words = build_vocab(train_texts, train_labels, vocab_size=500)
    print(f"  선택된 어휘 수: {len(top_words)}개")
    print(f"  상위 20개 어휘: {top_words[:20]}")

    print("\n[3/5] 모델 생성 중...")
    model = NSMCPolarityModel(input_dim=504, hidden_dim=128, seed=42)
    model.set_vocab(top_words)

    print("\n[4/5] 모델 학습 중 (20 에포크, 배치 64, L2 정규화)...")
    start = time.time()
    result = model.train(
        train_texts=train_texts,
        train_labels=train_labels,
        test_texts=test_texts,
        test_labels=test_labels,
        epochs=20,
        batch_size=64,
        lr=0.05,
        lr_decay=0.9,
        l2=0.0001,
    )
    training_time = time.time() - start
    print(f"  학습 시간: {training_time:.1f}초")

    print("\n[5/5] 최종 평가 중...")
    test_acc = evaluate(model, test_texts, test_labels)
    train_acc = evaluate(model, train_texts, train_labels, max_samples=5000)
    print(f"  훈련 정확도 (5K 샘플): {train_acc:.4f}")
    print(f"  테스트 정확도 (10K 샘플): {test_acc:.4f}")

    model.model_info.train_accuracy = train_acc
    model.model_info.test_accuracy = test_acc
    model.model_info.epochs = 20
    model.model_info.learning_rate = 0.05
    model.model_info.train_samples = len(train_texts)
    model.model_info.test_samples = len(test_texts)
    model.model_info.training_time_seconds = training_time
    model.model_info.vocab_size = len(top_words)
    model.model_info.notes = (
        f'NSMC CC0 1.0 기반 경량 MLP polarity 분류 v3 '
        f'(50K 훈련, 10K 테스트, 어휘 500개, 은닉층 128, 20 에포크, '
        f'L2 정규화, 학습률 감소, 미니배치 학습, CPU 전용)'
    )

    model_path = '/home/user/ghidra/ai-brain/research/alternative_datasets/nsmc_model_v3.json'
    model.save(model_path)
    print(f"\n  모델 저장: {model_path}")

    info = model.get_info()
    print("\n모델 정보:")
    for k, v in info.items():
        print(f"  {k}: {v}")

    print("\n" + "=" * 60)
    print("v2 vs v3 비교")
    print("=" * 60)
    print(f"  테스트 정확도: 0.5563 (v2) → {test_acc:.4f} (v3)")
    print(f"  개선: {(test_acc - 0.5563) * 100:.2f}%p")
    print("=" * 60)


if __name__ == '__main__':
    main()
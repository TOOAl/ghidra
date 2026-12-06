#!/usr/bin/env python3
"""NSMC v3 모델 학습 스크립트 (고속 버전)."""

import sys
import os
import time
import math
from collections import Counter
from typing import Optional

sys.path.insert(0, '/home/user/ghidra/ai-brain')

from brain_engine.nsmc_polarity_model import NSMCPolarityModel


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


def build_vocab(train_texts: list[str], train_labels: list[int], vocab_size: int = 200) -> list[str]:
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


def precompute_features(model, texts: list[str]) -> list[list[float]]:
    """모든 특성을 미리 계산한다."""
    return [model.extract_features(t) for t in texts]


def evaluate_fast(model, features: list[list[float]], labels: list[int]) -> float:
    correct = 0
    for x, y in zip(features, labels):
        if model.predict(x) == y:
            correct += 1
    return correct / len(labels)


def main():
    print("=" * 60)
    print("NSMC v3 모델 학습 (고속 버전)")
    print("=" * 60)

    print("\n[1/4] NSMC 데이터 로드 중...")
    train_texts, train_labels = load_nsmc(
        '/home/user/ghidra/ai-brain/research/alternative_datasets/nsmc_repo/ratings_train.txt',
        max_samples=10000,  # 작은 샘플로 빠르게 테스트
    )
    test_texts, test_labels = load_nsmc(
        '/home/user/ghidra/ai-brain/research/alternative_datasets/nsmc_repo/ratings_test.txt',
        max_samples=5000,
    )
    print(f"  훈련: {len(train_texts)}개, 테스트: {len(test_texts)}개")

    print("\n[2/4] 어휘 구성 중...")
    top_words = build_vocab(train_texts, train_labels, vocab_size=200)
    print(f"  어휘 수: {len(top_words)}개")
    print(f"  상위 20개: {top_words[:20]}")

    print("\n[3/4] 특성 사전 계산 중...")
    model = NSMCPolarityModel(input_dim=206, hidden_dim=64, seed=42)
    model.set_vocab(top_words)

    train_features = precompute_features(model, train_texts)
    test_features = precompute_features(model, test_texts)
    print(f"  훈련 특성: {len(train_features)}개, 테스트 특성: {len(test_features)}개")

    print("\n[4/4] 모델 학습 중 (10 에포크, 배치 64)...")
    import random
    n = len(train_features)
    indices = list(range(n))
    best_test_acc = 0.0

    for epoch in range(10):
        current_lr = 0.05 * (0.9 ** epoch)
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
                loss = model.train_step(x, y, current_lr, 0.0001)
                batch_loss += loss

                _, p = model.forward(x)
                pred = 1 if p[1] > p[0] else 0
                if pred == y:
                    correct += 1

            epoch_loss += batch_loss

        train_acc = correct / n
        epoch_loss /= n

        test_acc = evaluate_fast(model, test_features, test_labels)
        if test_acc > best_test_acc:
            best_test_acc = test_acc

        print(
            f'Epoch {epoch + 1}/10: loss={epoch_loss:.4f}, '
            f'train_acc={train_acc:.4f}, test_acc={test_acc:.4f}, '
            f'lr={current_lr:.6f}'
        )

    # 최종 평가
    final_test_acc = evaluate_fast(model, test_features, test_labels)
    final_train_acc = evaluate_fast(model, train_features[:5000], train_labels[:5000])

    print(f"\n  훈련 정확도 (5K 샘플): {final_train_acc:.4f}")
    print(f"  테스트 정확도 (5K 샘플): {final_test_acc:.4f}")

    # 모델 정보 업데이트 및 저장
    model.model_info.train_accuracy = final_train_acc
    model.model_info.test_accuracy = final_test_acc
    model.model_info.epochs = 10
    model.model_info.learning_rate = 0.05
    model.model_info.train_samples = len(train_texts)
    model.model_info.test_samples = len(test_texts)
    model.model_info.vocab_size = len(top_words)
    model.model_info.notes = (
        f'NSMC CC0 1.0 기반 경량 MLP polarity 분류 v3-고속 '
        f'(10K 훈련, 5K 테스트, 어휘 200개, 은닉층 64, 10 에포크, '
        f'L2 정규화, 학습률 감소, 미니배치 학습, CPU 전용)'
    )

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
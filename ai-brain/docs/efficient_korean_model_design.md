# 자원 효율적 한국어 신경망 모델 설계 문서

## 설계 목표
- **최소 자원 소모**: CPU-only, 1 스레드, ~4GB RAM 환경에서 학습 가능
- **한국어 특화**: 한국어 NLP 태스크 (NLI, STS, NER, QA)에 최적화
- **엔드투엔드 검증**: 전체 파이프라인 입력→출력 검증
- **파라미터 효율성**: 1~2M 파라미터 규모, 교사-학생 증류 + 저랭크 분해

## 연구 기반 (참고 문헌)

### 1. KR-ELECTRA-Small-KD (MDPI, 2025)
- 교사 모델(110M 파라미터, 432MB) → 학생 모델(4M~14M 파라미터)
- 지식 증류 + 저랭크 분해(FFN, 어텐션, 임베딩)
- 교사 성능의 97.387% 확보, NSMC에서 교사 모델보다 우수 (89.72% vs 89.32%)
- CPU 추론 가능

### 2. LoRA Fine-Tuning Without GPUs (arXiv 2507.01806)
- CPU에서만 동작하는 LoRA 파인튜닝
- 메타 오퍼레이터로 기존 어댑터 조합, 그래디언트 기반 업데이트 불필요
- 노트북 CPU에서 수 분 내 완료

### 3. Tiny-LLM (10M 파라미터)
- 32B 토큰 학습, 컨텍스트 1024
- 초소형 LLM도 기능적 텍스트 생성 가능

## 모델 아키텍처 설계

### 학생 모델 (Student) - 실제 학습 대상
| 컴포넌트 | 사양 | 파라미터 |
|---------|------|---------|
| Vocab Size | 4,000 (서브워드) | |
| Embedding | 4,000 × 128 | 512K |
| Position Embedding | 256 × 128 | 33K |
| Transformer Layers | 4개 | |
|  - Attention Heads | 4개 (head_dim=32) | |
|  - Q/K/V/O Projection | 4 × (128×32×3 + 128×128) | ~213K |
|  - FFN (저랭크 분해) | 128→64→128 (2개 레이어) | ~33K per layer |
|  - LayerNorm ×2 | 2 × 128 × 2 | 512 per layer |
| Classification Head | 128 × 3 (NLI) | 387 |
| Sentiment Head | 128 × 2 | 258 |
| **총계** | | **약 1.3M 파라미터** |

### 교사 모델 (Teacher) - 증류 대상 (선택적)
| 컴포넌트 | 사양 |
|---------|------|
| Vocab Size | 4,000 |
| Embedding | 4,000 × 192 |
| Transformer Layers | 6개 |
| Attention Heads | 6개 |
| FFN | 192→384→192 |
| **총계** | **약 4M 파라미터** |

## 저랭크 분해 적용 (Low-Rank Factorization)

KR-ELECTRA 논문의 방법을 따라 FFN 층에 저랭크 분해 적용:

```python
# 기존 FFN: Linear(d_model, d_ff) → Linear(d_ff, d_model)
# 저랭크 FFN: Linear(d_model, r) → Linear(r, d_model)  where r << d_ff

r = d_model // 2  # 예: 128 → 64
```

FFN 파라미터 감소: d_model × d_ff × 2 → d_model × r × 2
예: 128 × 512 × 2 = 131K → 128 × 64 × 2 = 16K (8배 감소)

## 지식 증류 (Knowledge Distillation)

교사 모델의 소프트맥스 출력을 학생 모델이 모방하도록 학습:

```
L_total = α × L_task(학생, 정답) + (1-α) × L_KD(학생, 교사)
L_KD = KL_Divergence(softmax(teacher_logits / T), softmax(student_logits / T))
```

T = 온도 하이퍼파라미터 (보통 2~4)

## 학습 전략 (CPU 친화적)

| 항목 | 설정 | 이유 |
|------|------|------|
| Batch Size | 8 | 메모리 제약 |
| Gradient Accumulation | 4 | 유효 배치 32 효과 |
| Learning Rate | 3e-4 | 아담W |
| Epochs | 5 | 과적합 방지 |
| Mixed Precision | 불필요 (CPU) | float32 충분 |
| Early Stopping | val_loss 기준 | 과적합 방지 |
| 최적화 | AdamW | 표준 |

## 엔드투엔드 검증 항목

1. **모델 학습 검증**: 학습 전/후 정확도 비교
2. **추론 검증**: NLI, STS, 감성 분석 각 태스크별 정확도
3. **오케스트레이터 파이프라인**: 10단계 전체 실행 검증
4. **피드백 루프**: 인간 피드백 → 온라인 러너 → 모델 재학습 트리거 검증
5. **API 서버**: 모든 엔드포인트 응답 검증
6. **직렬화/복원**: 모델 가중치 저장·불러오기 무결성 검증

## 예상 결과

| 지표 | 학습 전 | 학습 후 (목표) |
|------|---------|---------------|
| KorNLI Accuracy | 0.315 (랜덤) | > 0.60 |
| KLUE STS Pearson | 0.2145 | > 0.50 |
| KorQuAD F1 | 0.275 | > 0.50 |
| 모델 크기 | 7.1M (미학습) | 1.3M (학습 완료) |
| 학습 시간 | - | CPU 30분 이내 |
| 추론 지연 | 1.3ms | < 2ms |

# 사전 학습 모델 도입 로드맵 (Pre-trained Model Introduction Roadmap)

현재 sandbox 환경에서는 인터넷 제한(Hugging Face TLS 차단)으로 사전 학습 모델 다운로드가 불가능합니다. 인터넷 확보 시를 대비한 도입 계획입니다.

---

## 1. 현재 상태

| 항목 | 내용 |
|------|------|
| 모델 파라미터 | 122K (1 레이어, d_model=64) |
| 학습 환경 | CPU만 (GPU 없음) |
| 인터넷 제한 | GitHub, npm, PyPI만 가능; Hugging Face 차단 |
| 사전 학습 모델 | 도입 불가 (인터넷 제한) |

---

## 2. 인터넷 확보 시 도입 대상 모델

| 모델 | 출처 | 크기 | 특성 | 도입 우선순위 |
|------|------|------|------|--------------|
| **bert-base-multilingual-cased** | Hugging Face | 110M | 104개 언어, 인코더 기반 | 1순위 (다국어 지원) |
| **xlm-roberta-base** | Hugging Face | 270M | 100개 언어, robust | 2순위 (다국어 성능 우수) |
| **distilbert-base-multilingual-cased** | Hugging Face | 134M | 경량 버전 | 3순위 (CPU 환경 적합) |
| **sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2** | Hugging Face | 33M | 문장 임베딩 특화 | 4순위 (변수 추출에 유용) |

---

## 3. 도입 방법

### 3.1 가중치 전이 학습 (Transfer Learning)

사전 학습된 인코더 가중치를 우리 모델의 인코더 부분에 전이:

```
사전 학습 모델 (BERT/XLM-RoBERTa)
    ↓
인코더 가중치 동결 (첫 1-2 레이어)
    ↓
우리 모델의 Multi-task Head만 학습
    ↓
적은 데이터로도 높은 성능 달성
```

### 3.2 지식 증류 (Knowledge Distillation)

큰 사전 학습 모델(Teacher)의 출력을 작은 우리 모델(Student)이 모방:

```
Teacher (큰 모델) → Soft Labels → Student (작은 모델)
```

---

## 4. 도입 예상 효과

| 지표 | 현재 (122K 파라미터) | 사전 학습 도입 후 (예상) |
|------|---------------------|------------------------|
| 전체 F1 | 0.000 (학습 데이터 부족) | 0.60~0.75 (전이 학습) |
| Acceptance Rate | 0.000 | 0.60~0.80 |
| 학습 데이터 필요량 | 2,000개 이상 | 200~500개 |
| 학습 시간 (CPU) | 100 에폭 ~10분 | 20 에폭 ~3분 |

---

## 5. 도입 체크리스트

- [ ] 인터넷 환경 확인 (Hugging Face 접속 가능 여부)
- [ ] 사전 학습 모델 다운로드 (bert-base-multilingual-cased 등)
- [ ] 모델 가중치 전이 학습 코드 구현
- [ ] 인코더 동결/해동 전략 결정
- [ ] 적은 데이터로 검증 (200개 주석 데이터)
- [ ] F1 점수 측정 및 목표 달성 여부 확인

---

## 6. 관련 파일

| 파일 | 경로 | 역할 |
|------|------|------|
| 모델 복잡도 스케줄러 | `ai-brain/brain_engine/model_complexity_scheduler.py` | 1-3 단계 점진적 복잡화 |
| 사전 학습 로드맵 | `ai-brain/docs/pretrained_model_roadmap.md` | 이 문서 |

---

*작성일: 2026-12-03 | 상태: 인터넷 확보 시 실행 가능*

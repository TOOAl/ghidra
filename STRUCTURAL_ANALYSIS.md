# 하이브리드 규칙-신경망 시스템: 설계·구조 분석 보고서

**작성일:** 2026-11-08  
**대상:** `ai-brain/brain_engine/hybrid_rule_neural.py` (2,146줄), `ai-brain/brain_engine/quantized_knowledge_base.py` (1,420줄), `ai-brain/evaluate_multilingual.py` (415줄)  
**제약:** 순수 Python/PyTorch, Hugging Face 다운로드 불가

---

## 1. 요약

| 항목 | 상태 | 비고 |
|------|------|------|
| 구문 검증 | ✅ 통과 | 모든 파일 `ast.parse` OK |
| 클래스 임포트 | ✅ 통과 | 20+ 클래스 모두 임포트 성공 |
| 통합 테스트 | ✅ 통과 | LNSAttention, NeuralRuleGeneralizer, CompactKnowledgeIndex, Safetensors 저장/로드 |
| 4,000개 다국어 평가 | ✅ 완료 | 하이브리드 모델 정확도 94.97% |
| 설계 문제 | ⚠️ 다수 발견 | 아래 섹션 참조 |

---

## 2. 설계 문제 (Design Issues)

### 2.1 비표준 PyTorch `state_dict`/`load_state_dict` 오버라이드

**문제:** `HybridRuleNeuralModel`이 `state_dict()`와 `load_state_dict()`를 오버라이드하여 텐서가 아닌 상태(캘리브레이터, rule_generalizer)를 상태 사전에 주입한다.

```python
def state_dict(self, destination=None, prefix="", keep_vars=False):
    state = super().state_dict(...)
    state[f"{prefix}rule_calibrator_state"] = self.rule_calibrator.get_state()
    state[f"{prefix}rule_generalizer_state"] = self.rule_generalizer.get_state()
    return state
```

**영향:**
- `torch.save(model.state_dict())` 호출 시 직렬화 불가능한 객체 포함 위험
- 외부 코드가 `model.state_dict()`를 표준 PyTorch 방식으로 사용할 때 예기치 않은 동작
- `strict=True`/`strict=False` semantics가 비표준 상태 키로 인해 혼동을 야기
- `state_dict`의 키에 문자열 데이터(JSON-serializable dict)가 포함되어 `torch.save`로 `.pt` 파일 저장 시 문제가 될 수 있음

**권장 사항:** `state_dict`/`load_state_dict` 오버라이드를 제거하고, 별도의 `save_extra_state()`/`load_extra_state()` 메서드를 제공하거나, `save_model_safetensors`/`load_model_safetensors` 함수에서만 처리하도록 분리.

### 2.2 `rule_generalizer.tokenizer`가 상태에 포함되지 않음

**문제:** `NeuralRuleGeneralizer.__init__`에서 `tokenizer`를 매개변수로 받지만 `get_state()`/`load_state()`에는 포함되지 않음.

```python
def get_state(self) -> dict:
    return {
        "patterns": patterns_serializable,
        "similarity_threshold": self.similarity_threshold,
        "max_patterns_per_var": self.max_patterns_per_var,
        "stats": self.stats,
        # tokenizer 없음!
    }
```

**영향:** Safetensors 로드 후 `rule_generalizer.tokenizer`가 `None`이 되어 `_text_embedding()`이 인코더 경로를 타지 못하고 단순 해싱 기반 임베딩으로 폴백됨. 이는 일반화 품질 저하를 초래.

**권장 사항:** `tokenizer`를 `get_state()`/`load_state()`에 포함하되, 토크나이저는 JSON-직렬화 가능하도록 `vocab`과 `merge_rules`를 저장/복원하거나, 로드 시 토크나이저를 주입받도록 인터페이스 변경.

### 2.3 `CompactKnowledgeIndex`가 메인 파이프라인에 미연동

**문제:** `KnowledgeBaseManager`는 `CognitiveKnowledgeBase` (내부 `TernaryVectorIndex` 사용)를 생성하지만, 새로 구현한 `CompactKnowledgeIndex`는 사용되지 않음.

- `KnowledgeBaseManager.create()` → `CognitiveKnowledgeBase(...)` 생성
- `KnowledgeBaseManager.populate()` → `self.kb.add_entry()` + `self.kb.vector_index.add()`
- `hybrid_predict`의 `_kb_lookup()` → `kb.search()` (CognitiveKnowledgeBase)

`CompactKnowledgeIndex`는 `quantized_knowledge_base.py`에 독립적으로 구현되어 있지만, 하이브리드 예측 파이프라인에서는 사용되지 않음.

**영향:** PQ 압축, LSH 필터링, 게이프 인코딩 등 `CompactKnowledgeIndex`의 경량 저장·빠른 검색 이점을 메인 파이프라인에서 누릴 수 없음.

**권장 사항:** `KnowledgeBaseManager`에 `use_compact_index` 플래그를 추가하고, `CompactKnowledgeIndex`를 선택적으로 사용하도록 통합. 또는 `CognitiveKnowledgeBase` 내부의 벡터 인덱스를 `CompactKnowledgeIndex`로 교체.

### 2.4 `hybrid_predict` 함수 복잡도

**문제:** 리팩토링 후에도 `hybrid_predict`는 약 160줄로, 헬퍼 함수 4개(`_compute_calibrated_rule_confidence`, `_compute_neural_confidence`, `_determine_final_prediction`, `_build_prediction_item`)로 분할되었으나 여전히 복잡한 분기 로직을 포함.

**주요 분기:**
1. 규칙 (높은 정밀도) → 2. KB → 3. 규칙 일반화자 → 4. 하이브리드 → 5. 순수 신경망
2. 각 분기 후 RLVR 후보 생성 및 `grpo_style_select` 호출

**영향:** 디버깅 및 유지보수 어려움, 단위 테스트 작성 난도 높음.

**권장 사항:** 각 소스별 점수 계산과 최종 선택을 별도 클래스(`PredictionAggregator` 등)로 캡슐화하여 `hybrid_predict`를 오케스트레이터 역할로 단순화.

### 2.5 매직 넘버 남발

**문제:** 코드 전반에 하드코딩된 임계값이 다수 존재.

| 위치 | 값 | 의미 |
|------|-----|------|
| `hybrid_predict` | `rule_conf_thresh=0.45` | 규칙 신뢰도 임계값 |
| `hybrid_predict` | `abstract_threshold=0.5` | 추상 변수 임계값 |
| `hybrid_predict` | `entity_threshold=0.5` | 개체 변수 임계값 |
| `hybrid_predict` | `calibrated_rule_conf >= 0.3` | 하이브리드 분기 최소 규칙 신뢰도 |
| `KB_CONF_THRESH` | `0.3` | KB 검색 임계값 |
| `NeuralRuleGeneralizer` | `similarity_threshold=0.75` | 임베딩 유사도 임계값 |
| `NeuralRuleGeneralizer.generalize_lookup` | `centroid_sim < 0.3` | 중심 유사도 임계값 |
| `TestTimeReasoner` | `thinking_budget=0.5` | thinking 예산 |
| `TestTimeReasoner` | `threshold_decay=0.1` | 임계값 감소율 |

**영향:** 구성 변경 시 코드 수정이 필요하며, 실험 재현성이 낮음.

**권장 사항:** `HybridConfig`에 모든 임계값을 필드로 이동하고, `hybrid_predict` 등에서 `config`를 참조하도록 변경.

### 2.6 입력 검증 부재

**문제:** 대부분의 메서드가 입력 형태, 타입, 범위를 검증하지 않음.

예시:
- `LNSAttention.forward`: `mask`가 `x`와 배치/시퀀스 길이가 일치하는지 확인 안 함
- `hybrid_predict`: `texts`와 `langs` 길이가 `batch_size`와 일치하는지 확인 안 함
- `CompactKnowledgeIndex.add`: `vector` 차원이 `self.dim`과 일치하는지 확인 안 함
- `RuleBasedExtractor.extract`: `lang`이 지원되는 언어인지 확인 안 함

**영향:** 잘못된 입력으로 인한 모호한 에러 또는 silenz한 오동작.

**권장 사항:** 주요 메서드에 입력 검증 (shape, dtype, range, enum) 추가.

---

## 3. 구조 문제 (Structural Issues)

### 3.1 모듈 내 클래스 과다

`hybrid_rule_neural.py` (2,146줄)에 20개 이상의 클래스가 단일 파일에 포함됨:

| 클래스 | 책임 |
|--------|------|
| `RuleConfidenceCalibrator` | 규칙 신뢰도 Platt 스케일링 |
| `RLVRCalibrator` | GRPO 스타일 후보 선택 |
| `HybridConfig` | 설정 데이터 클래스 |
| `RuleBasedExtractor` | 규칙 기반 엔티티 추출 |
| `TernaryLinear` | 삼진법 선형 레이어 |
| `LNSAttention` | LayerNorm attention |
| `TransformerBlock` | Transformer 블록 |
| `NeuralEncoder` | 신경망 인코더 |
| `KnowledgeBaseManager` | KB 관리자 |
| `HybridRuleNeuralModel` | 메인 하이브리드 모델 |
| `TestTimeReasoner` | 테스트 타임 추론 |
| `BIOLabelGenerator` | BIO 라벨 생성 |
| `NeuralRuleGeneralizer` | 규칙 일반화 |

**영향:** 단일 책임 원칙 위반, 파일이 너무 큼 (2,146줄), 병렬 개발 난도 높음.

**권장 사항:** 기능별로 모듈 분할:
- `calibration.py`: `RuleConfidenceCalibrator`, `RLVRCalibrator`
- `attention.py`: `LNSAttention`, `TransformerBlock`
- `encoder.py`: `NeuralEncoder`
- `extractor.py`: `RuleBasedExtractor`, `NeuralRuleGeneralizer`
- `model.py`: `HybridConfig`, `HybridRuleNeuralModel`
- `predict.py`: `hybrid_predict`, `TestTimeReasoner`
- `kb_manager.py`: `KnowledgeBaseManager`

### 3.2 `KnowledgeBaseManager`와 `CompactKnowledgeIndex` 이중 구조

`quantized_knowledge_base.py`에 두 가지 KB 구현이 공존:

| 클래스 | 용도 | 사용처 |
|--------|------|--------|
| `CognitiveKnowledgeBase` + `TernaryVectorIndex` | 기존 KB | `KnowledgeBaseManager` |
| `CompactKnowledgeIndex` | 새로운 경량 KB | 미사용 (독립) |

**영향:** 코드 중복, 유지보수 이중화, 어떤 KB를 사용해야 하는지 불명확.

**권장 사항:** `CompactKnowledgeIndex`를 `KnowledgeBaseManager`에 통합하거나, 두 구현을 추상 인터페이스(`KnowledgeBaseABC`)로 통합.

### 3.3 `_kb_lookup` 모듈 수준 함수

**문제:** `_kb_lookup()`이 모듈 수준 함수로, `model` 객체를 직접 받아 KB를 조회함.

```python
def _kb_lookup(model, text, lang, var_name, kb_conf_thresh=0.3):
    kb = getattr(model, "kb_manager", None)
    ...
```

**영향:** `TestTimeReasoner.refine`에서도 직접 호출하여 긴밀 결합. 테스트 시 모킹 어려움.

**권장 사항:** `KnowledgeBaseManager` 메서드로 이동하거나, `HybridRuleNeuralModel` 메서드로 캡슐화.

### 3.4 `evaluate_multilingual.py` 위치 불일치

**문제:** 평가 스크립트가 `ai-brain/evaluate_multilingual.py`에 위치하며, `ai-brain/brain_engine/`에 있지 않음.

**영향:** 모듈 import 경로가 `sys.path.insert(0, os.path.join(os.path.dirname(__file__)))`로 우회해야 함.

**권장 사항:** `ai-brain/brain_engine/evaluation.py`로 이동하거나, `tests/` 디렉토리로 이동.

### 3.5 `RLVRCalibrator.grpo_style_select`의 부수 효과

**문제:** `grpo_style_select`가 후보 선택과 동시에 `reward_history`를 업데이트하고 `_online_update()`를 호출하여 상태를 변경함.

**영향:** 순수 함수 기대에 반하는 부수 효과, 재현성 문제.

**권장 사항:** 선택과 학습을 분리. `select()`는 순수하게 후보를 선택하고, `update()`는 별도로 호출.

### 3.6 `TestTimeReasoner.refine`과 `hybrid_predict`의 로직 중복

**문제:** `TestTimeReasoner.refine`이 `hybrid_predict`와 유사한 임계값 기반 로직을 별도로 구현함.

**영향:** 로직 분산, 일관성 유지 어려움.

**권장 사항:** `TestTimeReasoner`를 `hybrid_predict`의 후처리 단계로 통합하거나, 공통 점수 계산 로직을 공유.

---

## 4. 성능 문제

### 4.1 `CompactKnowledgeIndex.search` 전체 스캔 fallback

**문제:** LSH 후보가 부족할 때 `candidate_keys = set(self.entries.keys())`로 전체 스캔 수행. 4,000개 항목에서 200 쿼리당 115초 (576 ms/쿼리).

**원인:** `min_similarity=0.0`로 설정되어 모든 항목이 후보에 포함되며, LSH 버킷 분포가 불균형할 때 fallback이 빈번히 발생.

**권장 사항:** 
- `min_similarity` 기본값을 0.6으로 상향 (이미 적용됨)
- LSH 해시 비트 수를 증가시켜 버킷 분포 개선
- `num_neighbors`를 더 크게 설정하여 후보 확대

### 4.2 `NeuralRuleGeneralizer._text_embedding` 인코더 의존

**문제:** 인코더가 없을 때 토크나이저 ID를 단순 모듈로 연산하여 임베딩 생성 (해싱 트릭). 품질 제한.

**권장 사항:** 신경망 인코더를 필수 요소로 하거나, 학습 가능한 임베딩 행렬 추가.

### 4.3 `RuleBasedExtractor` 선형 키워드 스캔

**문제:** 각 변수별 키워드 리스트를 순회하며 `in` 연산자로 텍스트 포함 여부 확인. O(keywords × text_length).

**권장 사항:** Aho-Corasick 알고리즘 또는 트라이 기반 다중 패턴 매칭으로 최적화.

---

## 5. 수정 우선순위

### P0 (즉시 수정 필요)

| # | 문제 | 영향 | 수정 난이도 |
|---|------|------|------------|
| 1 | `state_dict`/`load_state_dict` 비표준 오버라이드 | PyTorch 생태계 호환성 문제 | 중 |
| 2 | `rule_generalizer.tokenizer` 미저장 | 일반화 품질 저하 | 중 |
| 3 | `CompactKnowledgeIndex` 미연동 | 경량 검색 이점 미활용 | 상 |

### P1 (단기 수정)

| # | 문제 | 영향 | 수정 난이도 |
|---|------|------|------------|
| 4 | 매직 넘버를 `HybridConfig`로 이동 | 구성 유연성 | 하 |
| 5 | 입력 검증 추가 | 안정성 | 하 |
| 6 | `_kb_lookup` 캡슐화 | 테스트 용이성 | 중 |
| 7 | `RLVRCalibrator` 부수 효과 제거 | 재현성 | 중 |

### P2 (중기 리팩토링)

| # | 문제 | 영향 | 수정 난이도 |
|---|------|------|------------|
| 8 | 모듈 분할 (2,146줄 → 여러 파일) | 유지보수성 | 상 |
| 9 | `KnowledgeBaseManager`와 `CompactKnowledgeIndex` 통합 | 코드 중화 | 상 |
| 10 | `hybrid_predict` 복잡도 감소 | 가독성 | 중 |
| 11 | `evaluate_multilingual.py` 위치 조정 | 프로젝트 구조 | 하 |

---

## 6. 권장 조치 순서

1. **P0-1:** `state_dict` 오버라이드 제거 → 별도 메서드로 분리
2. **P0-2:** `rule_generalizer.get_state()`/`load_state()`에 tokenizer 정보 포함
3. **P0-3:** `KnowledgeBaseManager`에 `CompactKnowledgeIndex` 연동 옵션 추가
4. **P1-4~7:** 매직 넘버 구성화, 입력 검증, 캡슐화, 부수 효과 제거
5. **P2-8~11:** 모듈 분할, 위치 조정 등 구조 개선

---

## 7. 검증 필요 항목

수정 후 다음 테스트를 반드시 수행해야 함:

- [ ] `ast.parse` 구문 검증 (모든 파일)
- [ ] 20+ 클래스 임포트 테스트
- [ ] LNSAttention forward (마스크 있음/없음)
- [ ] CompactKnowledgeIndex add/search/직렬화
- [ ] Safetensors 저장/로드 (rule_generalizer 상태 포함)
- [ ] 4,000개 다국어 평가 재실행 (결과 일치 확인)
- [ ] `torch.save(model.state_dict())` 표준 호환성

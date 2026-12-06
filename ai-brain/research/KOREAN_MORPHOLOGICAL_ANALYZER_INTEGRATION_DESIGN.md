# 한국어 형태소 분석기 연동 방식 설계 (연구 설계, 미실행)

작성일: 2026-11-20. **이 문서는 연구 설계서이며, 실제 설치·사용은 별도 승인 후 진행한다.**
- 현재 시스템: 순수 Python 정규식 기반 휴리스틱 스팬 추출
- 연동 대상: Apache 2.0 / MIT 라이선스 형태소 분석기 후보
- 설치·훈련·운영 사용: 별도 승인 필요

## 1. 연동 목적

현재 `multi_event_context_probe.py`의 스팬 추출은 조사·동사 어미 기반 단순 매칭으로, 한국어 문법의 변형(조사 생략, 복합명사, 활용형 등)을 커버하지 못한다. 형태소 분석기를 연동해 행위자·술어·조건 스팬 추출의 정확도를 높인다.

**한계:** 형태소 분석기 연동만으로 전체 맥락 이해가 달성되지는 않는다. 독립 검토와 권리 확인 전에는 정확도 측정 불가.

## 2. 후보 분석기 비교 (라이선스 기준)

| 분석기 | 언어 | 라이선스 | 연동 방식 | 연구 적합성 |
|--------|------|---------|----------|------------|
| Hannanum | Java | Apache 2.0 | JVM 연동 / subprocess | 연구·상업 사용 유리 |
| KOMORAN | Java | Apache 2.0 | JVM 연동 / subprocess | 비교적 신규, 복합명사 분해 |
| Nori | Java | Apache 2.0 | JVM 연동 / subprocess | 루씬 기반, Apache 2.0 |
| Seunjeon | Java/Scala | Apache 2.0 | JVM 연동 / subprocess | mecab-ko-dic 기반 |
| UMorpheme | Python 2 | MIT | Python 임포트 | Python 2만, 유지보수 불확실 |
| KoNLPy | Python | GPL v3+ | Python 임포트 | 여러 분석기 래퍼, GPL 주의 |

**우선 순위:** Apache 2.0 라이선스 (Hannanum, KOMORAN, Nori, Seunjeon) 중 하나를 우선 검토. GPL v3+ (KoNLPy 등)는 파생물 동일조건 공유 요구로 사용 승인 시 추가 검토 필요.

## 3. 연동 아키텍처 설계

### 3.1 단계별 연동 계획

#### 1단계: 형태소 분석기 래퍼 클래스 추가 (미실행)

```python
# brain_engine/korean_morpho_wrapper.py (계획)
class KoreanMorphoAnalyzer:
    """형태소 분석기 래퍼. 실제 구현은 별도 승인 후."""
    
    def __init__(self, backend: str = 'hannanum'):
        self.backend = backend
        # 실제 인스턴스는 별도 승인 후 생성
    
    def pos(self, text: str) -> list[tuple[str, str]]:
        """형태소 분석: [(형태소, 품사), ...]"""
        raise NotImplementedError('별도 승인 후 구현')
    
    def extract_nouns(self, text: str) -> list[str]:
        """명사만 추출"""
        raise NotImplementedError('별도 승인 후 구현')
    
    def extract_verbs(self, text: str) -> list[str]:
        """동사만 추출"""
        raise NotImplementedError('별도 승인 후 구현')
```

#### 2단계: MultiEventContextProbe에 연동 (미실행)

`_extract_actor`, `_extract_predicate`, `_extract_condition` 메서드에 형태소 분석기 결과를 활용:

| 현재 방식 | 개선 방식 |
|----------|----------|
| 조사 기반 정규식 매칭 | 형태소 분석 결과 기반 명사·동사 추출 |
| 동사 어미 패턴 매칭 | 품사 태그 기반 동사/형용사 식별 |
| 고정 어휘 기반 조건 추출 | 어미 활용형 기반 조건 추출 |

#### 3단계: fallback 메커니즘 (미실행)

형태소 분석기 사용 불가 시 기존 정규식 기반 휴리스틱으로 fallback. 이는 환경 의존성을 줄이고, 연구 재현성을 높인다.

## 4. 연동 시 고려사항

### 4.1 라이선스 준수

- Apache 2.0: 원작자 표시, 라이선스 사본 포함, 변경 사항 명시
- MIT: 원작자 표시, 라이선스 사본 포함
- GPL v3+: 파생물에 동일 조건 공유 요구 (사용 승인 시 법무 검토 필요)

### 4.2 환경 의존성

- Java 기반 분석기: JVM 설치 필요, subprocess 호출 오버헤드
- Python 기반 분석기: 임포트 오류 가능성, 버전 호환성
- Fallback: 정규식 기반 휴리스틱 유지

### 4.3 연구 재현성

- 형태소 분석기 버전 고정
- 분석 결과의 결정적 출력 보장 (동일 입력 → 동일 출력)
- fallback 경로와 주 경로의 결과 차이 기록

## 5. 연동 전 확인 사항 (사용자 승인 필요)

| 확인 사항 | 현재 상태 |
|----------|----------|
| 형태소 분석기 사용 승인 | 미완료 |
| 라이선스 준수 검토 | 미완료 |
| JVM/Python 환경 준비 | 미완료 |
| 독립 한국어 검토 | 0건 |
| 권리 확인된 신규 평가 사례 | 0건 |

## 6. 예상 효과와 한계

**예상 효과:**
- 행위자 추출: 조사 생략 문장 처리 가능 (예: "가람 독서 모임 열림")
- 술어 추출: 활용형 동사·형용사 정확한 식별
- 조건 추출: 어미 활용형 기반 조건 표현 처리

**한계:**
- 형태소 분석기만으로 의미론적 모순·참조 해결 불가
- 독립 검토 없이는 정확도 측정 불가
- 외부 모델 미세조정은 별도 승인 전 금지

## 7. 다음 단계

1. 사용자 승인 후 형태소 분석기 선택 (Apache 2.0 후보 중 1개)
2. `brain_engine/korean_morpho_wrapper.py` 래퍼 클래스 구현
3. `MultiEventContextProbe`에 연동 및 fallback 구현
4. 독립 한국어 검토 및 권리 확인 후 정확도 측정

**현재 상태:** 설계 문서만 작성. 실제 코드 구현·설치·사용은 별도 승인 후.

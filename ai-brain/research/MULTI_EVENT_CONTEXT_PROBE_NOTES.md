# 다중 사건·질문 표적 연구 탐침: 설계와 한계 (2026-11-20)

## 무엇을 만들었는가

`ai-brain/brain_engine/multi_event_context_probe.py`는 원문 전체와 질문을 입력받아, **단일 술어 규칙이 아닌 다중 사건 후보를 동시에** 표현하는 연구 탐침이다. 실패 학습을 위해 보류 원인과 불확실성을 `failure_log[]`에 기록한다.

출력 구조:
- `events[]`: 사건별 술어·행위자·시간·조건 스팬, 극성·양태, 출처 구간, 주장 상태(`unknown` 고정), 신뢰도
- `relations[]`: 사건 간 전이/수정/보도/충돌 관계, 날짜 차이(`date_shift_days`)와 주장된 기간(`stated_shift_days`), 신뢰도
- `question_target`: 질문이 어느 사건의 무엇을 묻는지 (`target_event_id`, `requested_slot`, `confidence`)
- `speakers`: 기록상 화자 / 증언상 화자 / 검증 상태 (모두 미확정 기본값)
- `abstain`: 사건 후보 없음 또는 질문 표적 미확인 시 보류
- `failure_mode`: 보류 이유 (`no_events`, `no_target`, `empty_input`, `no_sentences`)
- `failure_log[]`: 각 단계별 실패/불확실성 기록 (학습 데이터 후보)

이 탐침은 **언어 전체 맥락을 이해하는 시스템이 아니다**. 합성·규칙 기반 스팬 추출 연구 도구이며, 독립 검증 데이터나 외부 평가 자료를 사용하지 않는다.

`ai-brain/brain_engine/probe_plan_integration.py`는 탐침 결과를 `verified_plan_loop.Step` 리스트로 변환한다. 각 사건·질문 표적·사건 관계를 별도 검증 단계로 만들고, 모든 단계는 `verifier='independent_reviewer'`를 가진다. 독립 검토자의 외부 확인 없이 `checked` 상태로 진입하지 않는다.

## 새로운 기능 1: 상대 시간 표현 해결 (`conversation_time`)

`probe(text, question, conversation_time)`에서 `conversation_time`을 '2월 10일' 형태로 받아, 원문의 '내일'·'모레'·'어제'·'오늘'을 기준 날짜 기준으로 절대 날짜 `(월, 일)`로 정규화한다.

시연 (`conversation_time='2월 10일'`):
- '오늘' → norm=(2, 10)
- '내일' → norm=(2, 11)
- '어제' → norm=(2, 9)
- `conversation_time`이 없으면 상대 표현은 정규화하지 않고 `None`으로 둔다 (임의 추론 금지)

## 새로운 기능 2: 질문 표적 의미 기반 매칭

표면 중첩만으로 표적 사건을 고르던 기존 방식에서 다음을 추가했다:
- **문자 n-gram 유사도**: 질문과 각 사건의 원문 구절 간 문자 2-그램 중첩 비율
- **한국어 동의어 정규화**: '독서'~'읽기', '운동'~'체육', '계획'~'일정', '연기'~'미루다' 등 9개 동의어 그룹
- **대용 표현 처리**: '그 모임', '이 사건', '해당 계획' 등에 약한 가산점
- **신뢰도 점수**: 최고 점수에 따라 `high|medium|low|none` 분류

## 새로운 기능 3: 날짜 변수 추출과 수치 비교

'2월 1일', '2월 15일' 같은 날짜 표현을 `(월, 일)` 튜플로 정규화하고, 두 사건 간의 일수 차이를 `date_shift_days`로 계산한다. 원문이 주장한 연기 기간('일주일'→7, '14일'→14 등)은 `stated_shift_days`로 별도 보존한다.

A008 스타일 시연 결과:
- e0: '첫 계획은 2월 1일로 잡혔습니다' → time='2월 1일', norm=(2,1), modality=plan
- e1: '계획을 2월 15일로 수정합니다' → time='2월 15일', norm=(2,15), modality=plan
- e2: '일주일 연기하겠다고 공지합니다' → modality=plan, stated_shift=7
- e3: '내일부터 시행합니다' → time='내일', modality=assertion
- 관계: e0→e1 before (date_shift=14), e0→e1 revises (date_shift=14), e1→e2 revises (stated_shift=7)
- claim_status: 모든 사건 `unknown` (텍스트만으로 진실 인증 불가)
- speakers: `unverified`

이 탐침은 14일(실제 날짜 차이)와 7일(원문 주장)을 **서로 다른 사건으로 분리 보존**하며, 텍스트만으로 어느 쪽이 진실인지 단정하지 않는다.

## 새로운 기능 4: 실패 학습

프로브 실행 중 관찰된 모든 불확실성을 `failure_log[]`에 기록:

| 단계 | 기록 예시 | 심각도 |
|------|----------|--------|
| `extract_event` | 술어 미확인 문장 건너뜀 | info |
| `select_target` | 표적 점수 0, 표적 미확인 | blocker |
| `probe` | 사건 후보 없음 | blocker |
| `probe` | 질문 표적 미확인 | blocker |

`failure_mode`는 `no_events` | `no_target` | `empty_input` | `no_sentences` 중 하나.

이 로그는 연구용 메타데이터이며, 자동으로 모델을 개선하지 않는다. 외부 모델 미세조정은 별도 승인 전 금지.

## 새로운 기능 5: 모순 탐지

같은 행위자·시간을 갖는 두 사건이 서로 다른 술어를 가지면 `contradicts` 관계를 생성한다. 이는 원문이 서로 다른 주장을 하고 있음을 구조적으로 보존한다.

## 새로운 기능 6: 한국어 형태소 분석기 연동 (1단계 완료)

`brain_engine/korean_morph.py`는 외부 라이브러리(konlpy 등) 없이 한국어 문장을 형태소 수준으로 분해하는 연구용 분석기다.

구현 내용 (1단계 완료):

- **자모 분해/조합**: 한글 음절을 초성·중성·종성으로 분해하고 조합한다 (`decompose_char`, `compose_char`).
- **조사 탐지**: 주격·보조격·목적격·처소격·향격·수단·강조 조사 사전 기반 탐지 (`PARTICLES`).
- **어미 탐지**: 동사·형용사 문장 끝 어미 사전 기반 탐지 (`PREDICATE_ENDINGS`).
- **행위자 후보**: 조사 앞의 명사구를 행위자 후보로 추출.
- **술어 후보**: 문장 끝 어미를 포함한 동사/형용사 어구를 술어 후보로 추출.
- **시간 표현 (확장됨)**: Korean TimeBank 기반 시간 표현 사전 확장 적용.
  - 절대 날짜: 'X월 Y일', 'YYYY년 X월 Y일', 'X년 X월 Y일' 등
  - 상대 시간어: '내일', '모레', '어제', '오늘', '월요일', '매주' 등
  - 기간 표현: '일주일', '3일', '매주' 등
  - `TimeExpression` 객체로 surface, expr_type, normalized, confidence 반환
- **조건 표현**: '으면', '려면', '을 때', '경우' 등 조건 표식 추출.
- **부정·양태**: 부정 표식과 계획·보고·소문 표식으로 극성과 양태 분류.
- **동의어 정규화**: '독서'~'읽기', '운동'~'체육', '계획'~'일정' 등 9개 동의어 그룹.

`MultiEventContextProbe`는 `KoreanMorphAnalyzer`를 인스턴스로 보유하며, `_extract_event`에서 형태소 분석 결과를 우선 사용하고, 없으면 기존 휴리스틱을 백업으로 사용한다.

한계: 실제 형태소 분석기(Kkma, Komoran, Mecaban 등)와는 결과가 다를 수 있으며, 오차가 존재한다. 독립 한국어 검토자의 검증이 반드시 필요하다.

## 새로운 기능 7: 자가 일관성 기반 신뢰도 지표 (2단계 완료)

`brain_engine/accuracy_measurement.py`의 `ConsistencyChecker`는 ARTICLE 프레임워크 (Dutta et al., AAAI 2025) 를 적용해 여러 휴리스틱 변형으로 같은 입력을 처리하고 일관성을 측정한다.

구현 내용:

- **6가지 변형 실행**: baseline, 동의어 미사용, 엄격 임계치, 완화 임계치, 기준 날짜 다름(2월 1일), 기준 날짜 다름(2월 20일)
- **일관성 점수**: 가장 빈번한 target_event_id 비율 (0.0 ~ 1.0)
- **일관성 등급**: high (≥0.8), medium (0.5~0.8), low (<0.5)
- **검토 필요 플래그**: 일관성이 낮은 항목은 독립 검토자의 우선 검토 대상으로 지정

한계: 일관성 ≠ 정확도이다. 확신이 있는 환각(consistent hallucination)을 잡지 못한다. 최종 정확도 측정 대체 용도로 사용할 수 없다.

## 새로운 기능 8: KLUE 참조 골드 데이터 스키마 매핑 (3단계 완료)

`brain_engine/klue_schema_mapping.py`는 KLUE-NLI (Park et al., NeurIPS 2021, CC BY-SA 4.0) 항목을 우리 연구 스키마로 매핑한다.

구현 내용:

- **KLUE-NLI 항목**: premise(전제), hypothesis(가설), label(entailment/contradiction/neutral)
- **매핑**: premise → source_text, hypothesis → question, label → mapped_claim_status
  - entailment → confirmed, contradiction → contradicted, neutral → unknown (보류)
- **참조 골드 용도**: 우리 연구 스키마와 KLUE-NLI 스키마가 다르므로 직접 평가 데이터로 사용할 수 없음. 참조 골드로만 사용.

한계: KLUE-NLI는 단일 문장 수준 추론이며, 우리 연구 스키마(다중 사건·질문 표적 분리)와 완전히 일치하지 않는다.

## 새로운 기능 9: 계획·위임·검증 루프 통합 (기존 기능 유지)

`ProbePlanIntegrator.integrate()`는 탐침 결과를 계획·위임·검증 단계 입력으로 변환한다:

- 각 사건 → `verify_event_<id>` 단계 (필수 evidence: 독립 검토자의 사건 경계·행위자·시간 확인)
- 질문 표적 → `verify_question_target` 단계 (필수 evidence: 독립 검토자의 표적·슬롯 확인)
- 사건 간 관계 → `verify_relation_<id>` 단계 (필수 evidence: 독립 검토자의 관계 유형·날짜 차이 확인)

모든 단계는 `verified_plan_loop.Step`으로 변환되며, `status='planned'` 상태에서 시작한다. 독립 검토자의 `verify()` 호출 없이는 `checked` 상태로 진입하지 않는다.

## 새로운 기능 10: 검토 프로토콜 다수결 + 중재자 절차 (4단계 완료)

`research/REVIEW_PROTOCOL_DRAFT_v1.md`에 다수결 + 중재자 절차를 구체화했다:

- **다수결 기준**: 2명(전원 일치), 3명 이상(과반수 ⌈N/2⌉명)
- **중재자 선정**: 검토에 관여하지 않은 제3의 독립 검토자
- **불일치 처리**: 필드별 불일치 식별 → 근거 비교 → 중재자 검토 → 기록 보존 → 규칙 개선
- **카파 계수 한계**: 12문항만으로는 불안정, 신뢰구간과 함께 보고
- **검토 보수 예외**: 독립성 원칙의 예외로 인정, 기록 보존

## 기존 연구와 비교

기존 `question_focus_abstention01`의 학생은 저장된 개발 지표에서 `paired_both_correct = 0.0` (3개 시드 모두)로, 질문 표적 판단기로 전이할 수 없음을 확인했다(`QUESTION_FOCUS_TRANSFER_BLOCKER.md`). 새 탐침은 단일 문장 선택이 아니라 **여러 사건을 동시에 보존하고 질문과 별개로 표적을 분리**하는 구조로 설계했다.

문헌 가설(구현·성능 증거 아님):
- Liu et al., ACL 2024 Findings: 사건을 개별 고립하면 사건 간 상관을 잃는다 → 다중 사건 동시 유지.
- Li et al., RepL4NLP 2025: 사건 쌍 관계 추출 → 시간·수정·충돌 관계 변수 명시.
- EMNLP 2025 multi-document event extraction: 지역 추출기 오류가 이후 추론으로 전파 → 출처 없는 단일 사실 병합 금지, 보류 규칙.

## 명시적 한계 (운영 승격 전 반드시 해결)

1. **스팬 추출이 휴리스틱**: 조사 기반 행위자 추출, 동사 어미 기반 술어 추출, 고정 어휘 기반 시간 추출은 한국어 문법의 변형을 커버하지 못한다. 오차 다수.
2. **날짜 정규화가 단순화됨**: 2026년 평년 달력을 가정하며, 실제 연도·윤년·월말 처리는 미확정이다. `conversation_time`이 없으면 상대 표현은 해결하지 못한다.
3. **질문 표적이 표면 중첩+n-gram 유사도에 의존**: 동의어 정규화와 n-gram 유사도를 추가했으나, 중간 추론·생략된 참조·복합 참조를 완전히 처리하지 못한다.
4. **claim_status가 항상 unknown**: 원문만으로 실제 발생 여부를 알 수 없으며, 외부 증거 없이 confirmed/contradicted로 단정하지 않는다. 이는 의도된 보수 설계이지만, 유용한 답변을 생성하지 못하게 할 수 있다.
5. **화자·출처 미확정**: 기록상 화자와 증언상 화자를 텍스트에서 힌트로만 분리하며, 실제 화자나 권리 여부는 검증하지 않는다.
6. **독립 검증 데이터 없음**: 합성 입력만으로 구조 테스트했을 뿐, 독립 한국어 검토자나 권리 확인된 신규 자료로 정확도를 측정하지 않았다. 정확도 수치는 존재하지 않음.
7. **모델 미세조정·운영 연결 금지**: 외부 소형 모델 가중치 다운로드·비교는 격리 로컬 연구에서만 허용되며, 이 탐침과 무관하게 별도 승인 전 운영 설치를 할 수 없다.

## 다음 단계

- 시간 추출 개선: `conversation_time` 파싱을 '2026년 2월 10일' 같은 완전 형태도 지원, 연도·윤년 처리 검토.
- 질문 표적 개선: 동의어 그룹과 n-gram 유사도를 확장하되, 외부 모델 미세조정은 승인 전 금지.
- 독립 한국어 검토자 확보 및 권리 확인된 신규 평가 자료 수집 (KLUE NLI 등은 후보일 뿐 사용 승인 아님).
- 정확도 측정: 봉인된 새 문항 집합에서 정밀도·재현율·틀린 확답률을 측정하고, 한계를 해결한 뒤에만 다음 단계로 진행.

## 새로운 기능 10: 불확실성 기반 Active Learning (3단계, 완료)

`brain_engine/active_learning.py`는 보류(abstain) 항목 중 불확실성이 높은 항목을 우선순위로 지정하는 모듈이다 (Settles, 2009 Active Learning).

구현 내용:

| 지표 | 설명 |
|------|------|
| 표적 불확실성 | 질문 표적 신뢰도에 기반 (high=0.2, medium=0.5, low=0.8, none=1.0) |
| 사건 불확실성 | 사건 추출 신뢰도의 평균 |
| 관계 불확실성 | 관계 추출 신뢰도의 평균 |
| 보류 불확실성 | 보류=true이면 1.0, 아니면 0.0 |
| 우선순위 점수 | 가중 합산 (보류에 0.5 가중치) |
| 우선순위 등급 | critical (≥0.8), high (≥0.6), medium (≥0.4), low (<0.4) |

한계: 독립 검토자를 대체하지 않는다. 독립 검토자 섭외 전까지는 '검토 우선순위 후보'로만 사용.

## 새로운 기능 11: 다중 변형 교차 검증 (2단계, 완료)

`brain_engine/multi_variant_cross_check.py`는 6가지 설정 변형으로 같은 입력을 처리해 일관성을 측정한다 (Dutta et al., AAAI 2025 ARTICLE).

구현 변형:

| 변형 | 설명 |
|------|------|
| baseline | 기본 설정 |
| no_synonym | 동의어 정규화 미사용 |
| strict_threshold | 표적 신뢰도 임계치 상향 |
| loose_threshold | 표적 신뢰도 임계치 하향 |
| different_base_date_early | 기준 날짜 '2월 1일' |
| different_base_date_late | 기준 날짜 '2월 20일' |

측정 지표:

| 지표 | 설명 |
|------|------|
| 일관성 점수 | 가장 빈번한 표적 ID 비율 (0.0~1.0) |
| 일관성 등급 | high (≥0.8), medium (0.5~0.8), low (<0.5) |
| 검토 필요 | 일관성이 낮으면 True |

한계: 일관성 ≠ 정확도. 확신이 있는 환각을 잡지 못한다.

## 새로운 기능 12: 약한 감독 학습 (1단계, 완료)

`brain_engine/weak_supervision.py`는 정답 라벨 없이 여러 약한 라벨링 함수(LF)로 잠정 라벨을 생성한다 (Ratner et al., 2016 Data Programming).

구현 LF (총 6개):

| LF | 설명 |
|----|------|
| lf_target_confidence | 표적 신뢰도에 따른 라벨 |
| lf_abstention | 보류 여부에 따른 라벨 |
| lf_relation_type | 관계 유형에 따른 라벨 |
| lf_event_count | 사건 수에 따른 라벨 |
| lf_contradiction | 모순 관계 존재 여부에 따른 라벨 |
| lf_time_normalized | 시간 정규화 가능 여부에 따른 라벨 |

결합 방식: 가중 다수결 (각 LF에 신뢰도 가중치 부여)

한계: 독립 검토자를 대체하지 않는다. 독립 검토자 섭외 전까지는 '참조 라벨 후보'로만 사용.

**현재 상태:** 연구 탐침 코드와 테스트 62건 구현 완료 (기존 48개 + 새 14개), CI 명령 추가, `git diff --check` 통과. 정확도 측정·운영 승격·독립 검토는 미완료.

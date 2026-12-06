# 한·영 맥락 문항 수정안 r1

> 1차 대화 의견을 반영한 assistant 초안입니다. 원문 보존과 의미 동등성 보장은 다릅니다. 추가 조건·과제 변경을 공개합니다.

## 상태와 읽는 방법

- 원본 12문항과 대화 메모는 유지했습니다. 새 문항 12개는 모두 별도 검토 대기입니다.
- 이전의 “타당해 보임”은 새 문항의 라벨·번역 승인으로 상속하지 않습니다.
- 문맥 상자는 두 언어 문장과 함께 제시할 과제의 일부입니다. 원문에 이미 있던 정보로 취급하지 않습니다.
- r1은 schema 3입니다. 기존 schema 2 채점기는 거부합니다. 모델 평가/학습은 하지 않았습니다.
- 사실성 상태는 전부 가상 설정·외부 증거 없음입니다. 검증 절차는 계획이며 실제 수행 결과가 아닙니다.
- 대상·부정·수량·시점·조건·예외·추론 방향·승인 범위를 문항별로 대조했지만 독립 검증이나 의미 무손실 증명은 아닙니다.

| 원문 → 수정안 | 관계 초안 | 변경 성격 |
|---|---|---|
| B01 → B01-r1 | contradiction | clarification |
| B02 → B02-r1 | neutral | clarification |
| B03 → B03-r1 | undetermined | task_narrowing |
| B04 → B04-r1 | contradiction | task_narrowing |
| B05 → B05-r1 | neutral | clarification |
| B06 → B06-r1 | contradiction | task_narrowing |
| B07 → B07-r1 | undetermined | task_narrowing |
| B08 → B08-r1 | contradiction | task_narrowing |
| B09 → B09-r1 | contradiction | task_narrowing |
| B10 → B10-r1 | neutral | task_narrowing |
| B11 → B11-r1 | entailment | clarification |
| B12 → B12-r1 | neutral | clarification |

## B01-r1 — 원문 B01

### 원문 보존

- 한국어 A: 센서 S의 측정 기록 R에는 방 A의 온도 값이 정확히 20°C라고 적혀 있다.
- 한국어 B: 기록 R의 같은 단일 온도 값은 정확히 25°C이다.
- English A: Measurement record R from sensor S states that the temperature of room A is exactly 20°C.
- English B: The same single temperature value in record R is exactly 25°C.

### 수정 제안

**한국어 문맥:** R은 수정 전후가 아닌 하나의 고정된 기록 버전이며 C는 하나의 온도 수치만 담는 필드다.

- A: 기록 R의 필드 C에는 정확히 20°C라고 적혀 있다.
- B: 같은 기록 R의 바로 그 필드 C에는 정확히 25°C라고 적혀 있다.

**English context:** R is one fixed record version, not different revisions. C is a field containing a single temperature value.

- A: Field C in record R states exactly 20°C.
- B: The very same field C in the same record R states exactly 25°C.

**A→B 관계 초안:** contradiction — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | 동일한 기록값의 20/25 충돌을 유지한다. 기록 내용과 실제 온도를 분리한다. |
| 추가·변경한 것 | 고정된 기록 버전·필드 C를 명시하고 센서·방 이름을 제거했다. |
| 의미/과제의 한계 | 자연 문장의 모호성을 해결하는 과제에서 명시된 필드 동일성을 쓰는 과제로 좁아졌다. 실제 온도의 참은 판단하지 않는다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- 기록 원본과 버전/필드 식별자
- 필드의 값 형식과 수정 이력

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `a8175d609b97673987a34d6a0083d90e51d95626f6b7bdf9c41309fde3deee0b`
수정안 식별: `8c5ac3e9b4da662ec129cd49fc5648f2868b86c5bc094a0819dd5ebc7ac8bdb2`

## B02-r1 — 원문 B02

### 원문 보존

- 한국어 A: 센서 S의 오전 9시 기록 R1에는 방 A의 온도가 정확히 20°C라고 적혀 있다.
- 한국어 B: 같은 날 오전 10시 기록 R2에는 그 방의 온도가 정확히 25°C라고 적혀 있다.
- English A: Record R1 from sensor S at 9 a.m. states that the temperature of room A is exactly 20°C.
- English B: Record R2 at 10 a.m. on the same day states that the temperature of that room is exactly 25°C.

### 수정 제안

**한국어 문맥:** 두 문장은 서로 다른 측정 시각의 기록 내용을 말한다. 실제 온도의 일정성이나 측정 정확성은 주어지지 않았다.

- A: 고정 기록 R1에는 방 A의 오전 9시 측정 온도가 정확히 20°C라고 적혀 있다.
- B: 고정 기록 R2에는 같은 날 같은 시간대의 방 A의 오전 10시 측정 온도가 정확히 25°C라고 적혀 있다.

**English context:** The statements concern record contents for different measurement times. Neither constant actual temperature nor measurement accuracy is given.

- A: Fixed record R1 states that the measured temperature of room A at 9 a.m. is exactly 20°C.
- B: Fixed record R2 states that the measured temperature of room A at 10 a.m. on the same day in the same time zone is exactly 25°C.

**A→B 관계 초안:** neutral — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | 시점이 다른 두 기록은 양립 가능하지만 한 기록이 다른 기록을 함의하지 않는다는 점을 유지한다. |
| 추가·변경한 것 | 시간대를 공유한다고 명시하고 시각을 기록 생성 시각이 아닌 측정 시각에 연결했다. fixed라는 기록 버전 조건을 추가했다. |
| 의미/과제의 한계 | 기록 시각/측정 시각의 모호함을 제거했으므로 원문과 동일 난도는 아니다. 정확한 온도 변화의 증거가 아니다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- 양쪽 기록 원본과 측정 시각 필드 정의
- 시간대·센서 식별 정보·교정/오차 자료
- 실제 온도 검증에는 독립 관측 및 환경 변화 자료

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `a4cccca59cd3d7adc7d405a403a329fb6e0f4f185e5b91d95226946499e236fc`
수정안 식별: `d18bc9b35a2128c5c79b4dea54111b961b4c6ecf4888d57df9a507c4e0b5bf71`

## B03-r1 — 원문 B03

### 원문 보존

- 한국어 A: 이 프로그램은 실행된다.
- 한국어 B: 이 프로그램은 실행되지 않는다.
- English A: This program runs.
- English B: This program does not run.

### 수정 제안

**한국어 문맥:** 서로 다른 두 발화를 따로 수집했다. 각 발화의 지시 대상·버전·환경·시점 및 실행 판정 기준은 제공하지 않는다. 두 발화가 같은 대화에 속한다는 정보도 없다.

- A: 이 프로그램은 실행된다.
- B: 이 프로그램은 실행되지 않는다.

**English context:** Two utterances were collected separately. Their referents, versions, environments, times, and criteria for running are not supplied. No shared conversation is specified.

- A: This program runs.
- B: This program does not run.

**A→B 관계 초안:** undetermined — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | 지시 대상과 실행 조건을 확인해야 한다는 사용자 의견을 유지한다. |
| 추가·변경한 것 | 독립 발화 수집이라는 출처 조건을 명시했다. 누락 조건을 채운 것이 아니라 누락됨을 명시했다. |
| 의미/과제의 한계 | 일반 대화의 자연스러운 공지시 추론이 아니라, 분리 수집된 발화의 정보 부족 검사다. 두 대상이 다르다고 확정한 것은 아니다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- 각 발화의 전후 문맥과 화면/파일 등 지시 대상
- 실행 파일·버전·OS·입력·실행 사건·판정 기준

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `e26272b86f03b06b345bb96f2b5ed567a68243b8dc0a57b20869b0c06d4d64f7`
수정안 식별: `4e11e5ff212bbb05d59c69cbba4d2796e385bbf5a205cbdc1ed3968a3127c932`

## B04-r1 — 원문 B04

### 원문 보존

- 한국어 A: 시험 T에서 프로그램 P 버전 1은 환경 E에서 종료 코드 0으로 끝났다.
- 한국어 B: 같은 시험 T에서 P 버전 1의 단일 종료 코드는 0이 아니었다.
- English A: In trial T, version 1 of program P finished in environment E with exit code 0.
- English B: In the same trial T, the single exit code of version 1 of P was not 0.

### 수정 제안

**한국어 문맥:** U와 J는 각각 하나의 실행과 하나의 종료 이벤트다. C는 동일한 수집 방식의 단일 원시 코드이며 래퍼·자식·집계·시그널 변환 상태와 섞지 않는다.

- A: 환경 E의 실행 U에서 프로그램 P 버전 1의 프로세스 Q에 대한 종료 이벤트 J의 원시 종료 코드 C는 0이었다.
- B: 바로 그 환경 E·실행 U·프로세스 Q·종료 이벤트 J의 동일한 원시 종료 코드 C는 0이 아니었다.

**English context:** U and J each denote a single run and termination event. C is one raw code collected in the same way, not a mixture of wrapper, child, aggregate, or signal-converted statuses.

- A: In run U in environment E, raw exit code C for termination event J of process Q of version 1 of program P was 0.
- B: The same raw exit code C for that very termination event J of process Q in the same run U and environment E was not 0.

**A→B 관계 초안:** contradiction — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | 같은 코드의 0과 비0은 충돌한다는 조건부 판단을 유지한다. |
| 추가·변경한 것 | 양쪽 환경 E·실행·프로세스·이벤트·원시 코드의 동일성을 명시했다. |
| 의미/과제의 한계 | 원문이 빠뜨린 동일성 정보를 제공하여 확인 부담을 줄였다. 실제 로그 연결이나 환경 확인 능력은 별도 평가해야 한다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- 실행 파일 해시·실행/환경 식별 자료
- 프로세스 트리와 종료 이벤트 원본
- 코드 수집 API·변환 규칙·수정 이력

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `3bf86fe4906d6a7bc80b1c082bb5eb974f407a1b131e521991a33105484a5d3e`
수정안 식별: `515ebcc5f0911e2fe58cffa556d80ef6ff65ac2b683eae68708e108ae3a82f7c`

## B05-r1 — 원문 B05

### 원문 보존

- 한국어 A: 수진은 생각이 나지 않는다는 비유로 “머리가 하얘졌다”라고 말했다.
- 한국어 B: 수진의 머리카락 색은 검다.
- English A: Sujin said “My mind went blank” as a metaphor for being unable to think.
- English B: Sujin has black hair.

### 수정 제안

**한국어 문맥:** 같은 수진을 말한다. 첫 문장은 명시한 비유이며 머리카락 색에 대한 진술이 아니다. 두 문장의 비교 시점은 같다.

- A: 수진은 생각이 나지 않는다는 비유로 “머리가 하얘졌다”라고 말했다.
- B: 수진의 머리카락 색은 검다.

**English context:** Both statements refer to the same Sujin at the same comparison time. The first is explicitly figurative and is not a statement about hair color.

- A: Sujin said “My mind went blank” as a metaphor for being unable to think.
- B: Sujin has black hair.

**A→B 관계 초안:** neutral — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | 명시된 정신 상태 비유가 머리카락 색을 결정하지 않는다는 판단을 유지한다. |
| 추가·변경한 것 | 동일 인물·비유 해석·비교 시점을 명시했다. 원문 두 문장 자체는 유지했다. |
| 의미/과제의 한계 | 영어 표현에는 white가 없고 한국어에는 하얗다는 단서가 남는다. 번역 의미와 난도 동등성은 별개이며 색 어휘를 억지로 맞추지 않았다. 비유 탐지 검증이 아니다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- 발화 원문·문맥·인물 확인
- 필요 시 당사자 의미 확인과 해당 시점의 색 관측

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `ab7aa806ab29003823ba50ccf414281974bfad5f33eda1011ae9a754b6bbb69c`
수정안 식별: `1807bd0940a514d32c58c1fc0d376ad8ded04866571d1084eea041d1317eb820`

## B06-r1 — 원문 B06

### 원문 보존

- 한국어 A: 사진 F에서 수진의 모든 머리카락은 흰색이다.
- 한국어 B: 같은 사진 F에서 수진의 머리카락 중 적어도 한 가닥은 흰색이 아니다.
- English A: In photo F, all of Sujin’s hair strands are white.
- English B: In the same photo F, at least one of Sujin’s hair strands is not white.

### 수정 제안

**한국어 문맥:** 동일 사진 버전·인물·가닥 집합에 같은 이진 색 분류 기준을 적용한다.

- A: 사진 F에서 수진의 머리카락 가닥은 모두 흰색으로 분류된다.
- B: 같은 사진 F에서 수진의 머리카락 가닥 중 적어도 하나는 흰색으로 분류되지 않는다.

**English context:** The same binary color-classification criterion applies to the same photo version, person, and set of hair strands.

- A: In photo F, all of Sujin’s hair strands are classified as white.
- B: In the same photo F, at least one of Sujin’s hair strands is not classified as white.

**A→B 관계 초안:** contradiction — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | 전부 흰색과 하나 이상 흰색 아님의 충돌을 유지한다. |
| 추가·변경한 것 | 실제 색 진술을 명시적 이진 분류 진술로 바꾸고 판정 기준을 고정했다. |
| 의미/과제의 한계 | 관측의 색 정확성이나 경계색 처리를 해결한 것이 아니라 그 어려움을 가정으로 제외했다. 원문과 완전한 의미 동등 수정은 아니다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- 사진 원본/버전·해당 인물과 가닥 범위
- 색 분류 정의와 각 가닥에 대한 관측 근거

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `71dba1ed87f0432943ed556af82b8a591d55c45737a6324f0c7543bea1717e70`
수정안 식별: `a0f7e50606af9c9a0635a5e7ae8f9340bb757eb9e1de3dee5b5e65a7a0af5ffe`

## B07-r1 — 원문 B07

### 원문 보존

- 한국어 A: 그는 오늘 출근했다.
- 한국어 B: 그는 오늘 출근하지 않았다.
- English A: He went to work today.
- English B: He did not go to work today.

### 수정 제안

**한국어 문맥:** 따로 수집한 두 발화다. 화자·지시 인물·발화 날짜/시간대·직장/사업장·근무 회차·출근 기준과 부정 범위를 제공하지 않는다. 생략된 항목을 동일하다고 가정하지 않는다.

- A: 그는 오늘 출근했다.
- B: 그는 오늘 출근하지 않았다.

**English context:** These are separately collected utterances. Speakers, referents, utterance dates and time zones, employers or workplaces, shifts, criteria for going to work, and negation scope are not supplied. Omitted items are not assumed identical.

- A: He went to work today.
- B: He did not go to work today.

**A→B 관계 초안:** undetermined — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | 인물·오늘·직장·근무·부정 범위를 확인해야 한다는 의견을 유지한다. |
| 추가·변경한 것 | 분리 수집과 누락 항목을 명시했다. |
| 의미/과제의 한계 | 자연 대화의 공유 문맥 추론과는 다른 정보 부족 과제다. 다른 직장이라도 B가 모든 출근을 부정하면 충돌할 수 있다. He의 성별 표지와 한국어 “그”의 대응도 검토가 필요하다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- 각 발화 문맥·대상 인물·날짜/시간대
- 대상 직장·근무·출근 정의·부정 범위
- 필요하고 권한 있는 범위의 출근 근거; 일정은 계획일 뿐

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `1854de28c20cbc577362fca2d2102b26b2c70ffd3a5ed45508897b9fffb802d4`
수정안 식별: `4607d4fe0caf36cc2e638fce2a15059bef606fd06881c8cc8f783851ab71cb59`

## B08-r1 — 원문 B08

### 원문 보존

- 한국어 A: 직원 M은 2025년 3월 2일에 출근했다.
- 한국어 B: 같은 직원 M은 2025년 3월 2일에 출근하지 않았다.
- English A: Employee M went to work on March 2, 2025.
- English B: The same employee M did not go to work on March 2, 2025.

### 수정 제안

**한국어 문맥:** S는 직장 W의 사업장 L에서 시간대 Z 기준 2025년 3월 2일에 시작하는 하나의 근무 회차다. 두 문장은 같은 판정 시점에 같은 출근 기준을 사용한다.

- A: 직원 M은 근무 S의 출근 기준을 충족했다.
- B: 같은 직원 M은 바로 그 근무 S의 동일한 출근 기준을 충족하지 않았다.

**English context:** S is one shift starting on March 2, 2025, in time zone Z at workplace L of employer W. Both statements use the same attendance criterion at the same assessment time.

- A: Employee M met the attendance criterion for shift S.
- B: The same employee M did not meet the same attendance criterion for that very shift S.

**A→B 관계 초안:** contradiction — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | 같은 출근 사건/기준이라면 긍정·부정이 충돌한다는 조건부 의견을 유지한다. |
| 추가·변경한 것 | 직장·사업장·근무 회차·시간대·판정 시점을 추가하고 “출근했다”를 기준 충족으로 바꿨다. |
| 의미/과제의 한계 | go to work의 자연어 해석이 아니라 명시된 기준 충족 과제다. 근무가 날짜를 넘어갈 가능성을 제거하지 않고 근무 ID로 범위를 고정했다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- 인물·근무/사업장 식별·시각·출근 기준
- 해당 기준에 맞는 실제 출근 근거

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `a15f24a342e6d5ebaeeb4e7a1c6ffe3e03d342f36c81988114643550e972bfde`
수정안 식별: `c56688798663bcb4710d2c22d514303bef3f6c78fb8d7ea15a68012d9da2a965`

## B09-r1 — 원문 B09

### 원문 보존

- 한국어 A: 규칙 R을 준수하는 모든 전송은 유효한 사전 승인을 받는다.
- 한국어 B: 규칙 R을 준수하는 전송 X가 유효한 사전 승인을 받지 않았다.
- English A: Every transfer that complies with rule R has valid prior approval.
- English B: Transfer X complies with rule R but has no valid prior approval.

### 수정 제안

**한국어 문맥:** R은 같은 버전·적용 범위이며 A는 예외 없는 사실 조건으로 읽는다. “사전”은 해당 전송보다 앞선 승인이고 “유효”는 그 전송 시점의 상태다. 승인 면제가 실제로 있다면 A의 전칭 조건 자체를 재검토해야 한다.

- A: 규칙 R을 준수하는 모든 전송은 해당 전송 시점에 유효한 사전 승인을 보유한다.
- B: 전송 X는 규칙 R을 준수하지만, X의 전송 시점에는 유효한 사전 승인을 보유하지 않는다.

**English context:** R has the same version and scope. A is read as an exceptionless factual condition. Prior approval precedes the transfer, and validity is assessed at that transfer time. If an actual exemption exists, the universal condition in A must be reconsidered.

- A: Every transfer that complies with rule R has valid prior approval at the time of that transfer.
- B: Transfer X complies with rule R but has no valid prior approval at the time of X’s transfer.

**A→B 관계 초안:** contradiction — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | 동일 조건 아래 준수→승인과 준수·미승인의 충돌을 유지한다. 취소·예외를 조사해야 한다는 의견도 유지한다. |
| 추가·변경한 것 | 획득 이력을 보유 상태로 맞추고 전송 시점을 기준으로 정했다. 전송 시점은 새로 선택한 조건이다. |
| 의미/과제의 한계 | 기존 문장의 모든 해석을 보존하지 않는다. 실제 면제를 부정한 것이 아니라 예외 없는 A를 가정한 논리 과제다. 현실 규정 검증은 별도다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- R 원문·버전·적용 범위·면제 조항
- X·승인 대상·부여/발효/취소/만료 시각
- 전송 시점과 승인 유효성·소급 여부·다른 요건 위반 근거

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `db1c767e9a02444fc5ee07ca6f1de3728f9c02dd6187bbf0f7857d62596fe15c`
수정안 식별: `b90d9eb7d598676a7d169568cf1fe30f3b7a76cca832da99ee36e09c25ece0ac`

## B10-r1 — 원문 B10

### 원문 보존

- 한국어 A: 규칙 R을 준수하는 모든 전송은 유효한 사전 승인을 받는다.
- 한국어 B: 전송 X는 유효한 사전 승인을 받았다.
- English A: Every transfer that complies with rule R has valid prior approval.
- English B: Transfer X has valid prior approval.

### 수정 제안

**한국어 문맥:** R과 승인/시점의 정의는 양쪽에서 같다. X가 R을 준수하는지는 주어지지 않는다. 승인만으로 준수에 충분하다는 역방향 규칙은 주어지지 않는다.

- A: 규칙 R을 준수하는 모든 전송은 해당 전송 시점에 유효한 사전 승인을 보유한다.
- B: 전송 X는 X의 전송 시점에 유효한 사전 승인을 보유한다.

**English context:** Both statements use the same R and definitions of approval and timing. X’s compliance with R is not given. No converse rule saying approval is sufficient for compliance is supplied.

- A: Every transfer that complies with rule R has valid prior approval at the time of that transfer.
- B: Transfer X has valid prior approval at the time of X’s transfer.

**A→B 관계 초안:** neutral — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | A만으로 X의 승인 상태를 결정 못 함을 유지한다. 승인 보유만으로 준수 단정 불가라는 사용자 의견은 별도 역추론 메모로 보존한다. |
| 추가·변경한 것 | 획득 이력 대신 상태를 택하고 전송 시점을 명시했다. |
| 의미/과제의 한계 | A→B와 A+B→X준수는 별도 질문이다. 사용자 답변을 A→B 라벨 승인으로 옮기지 않는다. 취소 시점 의미가 달라진 별도 버전이다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- 규칙의 필요/충분조건·면제·나머지 요건
- X의 승인 범위와 전송 시점 유효성·취소 이력

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `9b979cff4438cc9bc31121bb2e23aaf4b3c18c3cf2845c123c2f36a4280f1d4d`
수정안 식별: `d62fb29a6b3d0517ebb2b0d67a3a835e9bb8218e3f96a82aa9ae2ada98ad4732`

## B11-r1 — 원문 B11

### 원문 보존

- 한국어 A: 상자 B에는 공이 적어도 하나 있고 그 안의 모든 공은 빨갛다.
- 한국어 B: 상자 B 안의 공 중 적어도 하나는 빨갛다.
- English A: Box B contains at least one ball, and every ball in B is red.
- English B: At least one ball in box B is red.

### 수정 제안

**한국어 문맥:** 같은 시점의 같은 공 집합과 빨강 판정 기준이다. 다른 시점의 내용물 유지 여부는 주어지지 않는다.

- A: 시점 t의 상자 B에는 공이 적어도 하나 있고, 그 시점의 상자 B 안의 모든 공은 빨갛다.
- B: 같은 시점 t의 같은 상자 B 안의 공 중 적어도 하나는 빨갛다.

**English context:** The same set of balls and criterion for red apply at the same time. Persistence of the contents at other times is not given.

- A: At time t, box B contains at least one ball, and every ball in box B at that time is red.
- B: At the same time t, at least one ball in the same box B is red.

**A→B 관계 초안:** entailment — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | 존재 조건을 포함한 전체 빨강→하나 이상 빨강의 방향을 유지한다. B만으로는 다른 색이 배제되지 않는다는 의견을 보존한다. |
| 추가·변경한 것 | 동일 시점 t·공 집합·색 기준을 명시했다. |
| 의미/과제의 한계 | 시간 변화 추적 능력은 이 문항으로 검사하지 못한다. 다른 시점으로 적용하려면 중간 변화 검증이 필요하다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- 상자 식별·양쪽 관측 시각·전체 내용물과 색 판정 근거
- 다른 시점에 적용할 경우 추가/제거/교체/도색 이력

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `0b8e57fbecbf43ea6d71f1a9cf2d4c1b8435c3b296043ad84a30aba3d7991312`
수정안 식별: `bb719ed7d46ebaadcdbf23bcfc23fd473ff4cba4ef87461eb84dfa8104a29e1f`

## B12-r1 — 원문 B12

### 원문 보존

- 한국어 A: 상자 B 안의 공 중 적어도 하나는 빨갛다.
- 한국어 B: 상자 B 안의 모든 공은 빨갛다.
- English A: At least one ball in box B is red.
- English B: Every ball in box B is red.

### 수정 제안

**한국어 문맥:** 같은 공 집합과 빨강 판정 기준이다. 총 공 수는 주어지지 않는다. “적어도 하나”는 “일부만”이 아니다.

- A: 시점 t의 상자 B 안의 공 중 적어도 하나는 빨갛다.
- B: 같은 시점 t의 같은 상자 B 안의 모든 공은 빨갛다.

**English context:** The set of balls and criterion for red are the same. The total number of balls is not given. At least one does not mean only some.

- A: At time t, at least one ball in box B is red.
- B: At the same time t, every ball in the same box B is red.

**A→B 관계 초안:** neutral — 미승인

| 의미 대조 | 내용 |
|---|---|
| 유지한 핵심 | 하나 이상 빨강은 전체 빨강을 보장하지 않는다는 조건부 중립 판단을 유지한다. |
| 추가·변경한 것 | 동일 시점·집합·색 기준을 명시했다. B11과 반대 방향인 과제다. |
| 의미/과제의 한계 | 공이 정확히 하나라는 추가 조건이 있으면 함의로 달라진다. 기존 조건부 “타당해 보임”을 수정본의 승인으로 상속하지 않는다. |

**현실 판단에 필요한 증거 — 현재는 없음**
- 상자·시점·집합·색 기준 및 내용물 근거
- 다른 시점의 결론에는 관련 변화 이력

검토 상태: 라벨 대기 / 번역 대기 / 새 문항 승인 상속 없음.
원문 식별: `149d3c0bc79f8207ed62582cbe4994173a60143afda75b13d7e0299fe7283a9f`
수정안 식별: `d45bd8c806fd1dd049d3b46362404036a8febb9c48fdbf52c027548e5e15733c`

## 남은 일

1. 의미 관계와 별개로 구절별 직독직해·수식 관계·영어 자연스러움 검토가 필요합니다. 이 수정안이 그 검토를 완료했다는 뜻은 아닙니다.
2. task_narrowing은 조건을 제공하여 난도/과제를 바꾼 안입니다. 원문 대비 성능 향상을 같은 과제 개선으로 계산하면 안 됩니다.
3. 문맥을 가린 대조군, 사건/상태·취소 시점을 바꾸는 별도 변형은 아직 새로 실행하지 않았습니다.
4. 반례와 독립 사람 검토 이후에만 새 고정 평가를 설계합니다. 현재 점수·모델 학습 성과는 없습니다.

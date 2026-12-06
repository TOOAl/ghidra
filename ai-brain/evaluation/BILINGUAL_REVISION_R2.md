# r2 명료화 수정안 — B04·B06 및 B05 문맥 대조

> 두 문항의 별도 수정안입니다. 전체 12문항을 승인하거나 r1을 교체한 문서가 아닙니다.

## 적용 범위

- B04/B06만 r2 제안으로 작성. 다른 10개 문항은 r1을 유지합니다.
- r1의 사용자 의견과 승인 상태는 보존하고 새 문맥에 승인 상속하지 않습니다.
- schema 4이며 기존 채점 도구에는 입력할 수 없습니다. 모델 학습·추론·현실 검증은 하지 않았습니다.
- 전체 문맥을 먼저 읽고 구절 해석과 번역을 대조하는 원칙을 적용했습니다. 자동 의미 보존 증명이나 독립 검토는 아닙니다.

## B04-r2

**문제:** U and J each denote a single run and termination event는 each가 두 항목에 각각 실행과 이벤트 둘 다를 대응시키는 것으로도 읽힐 수 있다. 한국어의 “각각 하나의 실행과 하나의 종료 이벤트”와 명확성이 다르다.

| 언어 | r1 문맥 | r2 문맥 |
|---|---|---|
| ko | U와 J는 각각 하나의 실행과 하나의 종료 이벤트다. C는 동일한 수집 방식의 단일 원시 코드이며 래퍼·자식·집계·시그널 변환 상태와 섞지 않는다. | U는 하나의 실행을 가리키고, J는 그 실행 안의 하나의 종료 이벤트를 가리킨다. C는 동일한 수집 방식의 단일 원시 코드이며 래퍼·자식·집계·시그널 변환 상태와 섞지 않는다. |
| en | U and J each denote a single run and termination event. C is one raw code collected in the same way, not a mixture of wrapper, child, aggregate, or signal-converted statuses. | U denotes one run, and J denotes one termination event in that run. C is one raw code collected in the same way, not a mixture of wrapper, child, aggregate, or signal-converted statuses. |

**A/B는 변경 없음**
- ko A: 환경 E의 실행 U에서 프로그램 P 버전 1의 프로세스 Q에 대한 종료 이벤트 J의 원시 종료 코드 C는 0이었다.
- ko B: 바로 그 환경 E·실행 U·프로세스 Q·종료 이벤트 J의 동일한 원시 종료 코드 C는 0이 아니었다.
- en A: In run U in environment E, raw exit code C for termination event J of process Q of version 1 of program P was 0.
- en B: The same raw exit code C for that very termination event J of process Q in the same run U and environment E was not 0.

- 추가/명료화한 가정: each의 대응 범위를 명시적 두 절로 바꾸고 J가 U 안에 속함을 명시했다. 원래 의도를 명료화한 제안이며 동일성 증거를 확인한 것은 아니다.
- 유지한 것: A/B 문장은 두 언어 모두 그대로 유지. 같은 범위의 긍정/부정이 충돌한다는 조건부 관계 후보 유지.
- 반례와 경계: 서로 다른 실행이나 자식 프로세스의 코드를 비교하는 예는 여기서 명시한 동일 이벤트 가정을 바꾼다. 문장 내용이 실제로 맞는지는 원시 로그 연결 검증이 필요하다.
- A→B 후보: **contradiction**, 새 문맥 조건 아래 미승인 초안.
- 현실 검증 필요 증거:
  - 실행 파일 해시·실행/환경 식별 자료
  - 프로세스 트리와 종료 이벤트 원본
  - 코드 수집 API·변환 규칙·수정 이력
- r1 식별: `515ebcc5f0911e2fe58cffa556d80ef6ff65ac2b683eae68708e108ae3a82f7c`
- r2 식별: `ddd07eafac5e64c3d311a1954830464eb444bdc00e1248ed30d6d89527b4e1d0`

## B06-r2

**문제:** 이진 분류라고만 해도 미분류/오류/미관측을 별도 상태로 허용하는지 읽는 사람이 확신하지 못할 수 있다. not classified가 다른 색 판정인지 미분류인지 확인 필요.

| 언어 | r1 문맥 | r2 문맥 |
|---|---|---|
| ko | 동일 사진 버전·인물·가닥 집합에 같은 이진 색 분류 기준을 적용한다. | 동일 사진 버전·인물·가닥 집합에 같은 이진 색 분류 기준을 적용한다. 지정 집합의 모든 가닥에는 흰색 또는 비흰색 중 정확히 하나의 라벨이 부여되어 있으며 미분류 가닥은 없다. |
| en | The same binary color-classification criterion applies to the same photo version, person, and set of hair strands. | The same binary color-classification criterion applies to the same photo version, person, and set of hair strands. Every strand in the specified set has been assigned exactly one of two labels, white or non-white. No strand is unclassified. |

**A/B는 변경 없음**
- ko A: 사진 F에서 수진의 머리카락 가닥은 모두 흰색으로 분류된다.
- ko B: 같은 사진 F에서 수진의 머리카락 가닥 중 적어도 하나는 흰색으로 분류되지 않는다.
- en A: In photo F, all of Sujin’s hair strands are classified as white.
- en B: In the same photo F, at least one of Sujin’s hair strands is not classified as white.

- 추가/명료화한 가정: 라벨 부여가 전부 완료됐다는 조건을 새로 추가했다. 이진 기준만 명시한 r1보다 강한 가정이며 미분류·미관측 상태를 제외한다.
- 유지한 것: A/B 문장은 두 언어 모두 그대로 유지. 같은 범위의 긍정/부정이 충돌한다는 조건부 관계 후보 유지.
- 반례와 경계: 미분류 가닥이 있는 예는 새 완료 조건을 위반하므로 r2 안의 반례가 아니다. 실제 사진의 색이 라벨과 같은지는 별도 검증이다.
- A→B 후보: **contradiction**, 새 문맥 조건 아래 미승인 초안.
- 현실 검증 필요 증거:
  - 사진 원본/버전·해당 인물과 가닥 범위
  - 색 분류 정의와 각 가닥에 대한 관측 근거
- r1 식별: `a0f7e50606af9c9a0635a5e7ae8f9340bb757eb9e1de3dee5b5e65a7a0af5ffe`
- r2 식별: `1a20af7f9b777b665d44e76ceac8453baf5f2db4e2dd3d9578d752842dc23f86`

## B05 — 문맥에 따른 의미 대응, 단어 등식 아님

- 원문 영어 A: Sujin said “My mind went blank” as a metaphor for being unable to think.
- 한국어 A: 수진은 생각이 나지 않는다는 비유로 “머리가 하얘졌다”라고 말했다.
- 영어 B: Sujin has black hair.
- 한국어 B: 수진의 머리카락 색은 검다.
- 문맥 근거: A explicitly says the expression is a metaphor for being unable to think. The r1 context explicitly excludes a hair-color assertion.
- 의미 대응: 이 명시된 상황에서는 My mind went blank를 머리가 하얘졌다/아무 생각도 나지 않았다로 대응시킬 수 있다는 분석 초안이다.
- 피할 추론: white라는 표면 단어가 없다는 이유만으로 오역 판정하지 않는다. blank=white라는 단어별 등식도 만들지 않는다.
- 문맥 부족 변형의 처리: 명시된 비유 설명을 지운 변형이라면 실제 앞뒤 발화·상황·화자 의도를 다시 확인해야 한다. 없는 대화 장면을 만들어 근거로 삼지 않는다.
- 남은 위험: 의미 대응 가능성이 색 단서·어조·평가 난도의 동등성을 증명하지 않는다. 머리가 비었다는 표현은 비하로도 읽힐 수 있어 별도 주의.
- 원문/r1 표현은 바꾸지 않았고 번역·라벨 최종 승인도 하지 않았습니다.

## 다음 검토의 종료 조건

- 새 문맥에 빠진 대상·부정·수량·시점이 없는지 한·영 대응을 확인하고, 새 가정에 동의하는지 별도로 검토합니다.
- 미분류 상태나 다른 실행을 일부러 넣은 변형은 새 조건 밖의 과제로 구분합니다. 이를 원래 조건의 반례라고 집계하지 않습니다.
- 문구가 명료해진 것과 사람/모델이 실제로 더 잘 이해하는 것은 다릅니다. 난도나 성능 향상은 아직 측정하지 않았습니다.

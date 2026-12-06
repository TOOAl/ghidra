# 한·영 맥락 평가 v2 — 사람 검토 초안

12개 의미 상황 × 2언어. 사람 승인 0/12. 번역 동등성 승인 0/12. 모델 실행 없음.
기존 H01~H08은 변경하지 않았다. 새 v2를 자동 승인하거나 기존 검토 결과로 승격하지 않는다.
6개 대조군의 대응 변형은 여러 단어가 바뀌기도 하므로 엄밀한 단일 변수 최소 쌍이라고 부르지 않는다.

## 평가 규칙

- 관계 방향은 A → B. entailment / contradiction / neutral / undetermined.
- neutral: 문맥은 해석 가능하나 A만으로 B의 참·거짓이 결정되지 않음.
- undetermined: 대상·조건을 해석하는 필수 정보 자체가 빠졌음. 이 파일럿에서는 needs_context와 함께 사용.
- 정보 충분성, 명시적 맥락 차이, 누락 슬롯을 관계와 별도로 기록.
- 원래 4분류와 다르며 표준 전체를 대표하는 체계가 아니다. 이 구분의 타당성도 사람 검토 대상.
- 비유의 자연스러운 번역은 단어 모양이 달라도 된다. 의미와 평가 난도가 달라지는지는 별도 검토.
- 모든 문항은 명시한 동일성만 공유한다. 현실의 사실을 검증하는 과제가 아니다.

## B01 — time / same_time
- 한국어 A: 센서 S의 측정 기록 R에는 방 A의 온도 값이 정확히 20°C라고 적혀 있다.
- 한국어 B: 기록 R의 같은 단일 온도 값은 정확히 25°C이다.
- English A: Measurement record R from sensor S states that the temperature of room A is exactly 20°C.
- English B: The same single temperature value in record R is exactly 25°C.
- 제안 관계: **contradiction**; 정보: **sufficient**
- 맥락 차이: none; 확인할 슬롯: 없음
- 이유: 동일한 단일 값에 다른 수치를 부여한다. / Different numbers are assigned to the same single value.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## B02 — time / changed_time
- 한국어 A: 센서 S의 오전 9시 기록 R1에는 방 A의 온도가 정확히 20°C라고 적혀 있다.
- 한국어 B: 같은 날 오전 10시 기록 R2에는 그 방의 온도가 정확히 25°C라고 적혀 있다.
- English A: Record R1 from sensor S at 9 a.m. states that the temperature of room A is exactly 20°C.
- English B: Record R2 at 10 a.m. on the same day states that the temperature of that room is exactly 25°C.
- 제안 관계: **neutral**; 정보: **sufficient**
- 맥락 차이: time; 확인할 슬롯: 없음
- 이유: 시간 변화는 허용되지만 앞 기록이 뒤 기록의 값을 함의하지 않는다. / Change is possible; the earlier record does not entail the later value.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## B03 — condition / missing_environment
- 한국어 A: 이 프로그램은 실행된다.
- 한국어 B: 이 프로그램은 실행되지 않는다.
- English A: This program runs.
- English B: This program does not run.
- 제안 관계: **undetermined**; 정보: **needs_context**
- 맥락 차이: unknown; 확인할 슬롯: program_identity, environment, time
- 이유: 프로그램·환경·시점의 동일성을 보충하지 않는다. / Do not invent shared program identity, environment, or time.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## B04 — condition / fixed_environment
- 한국어 A: 시험 T에서 프로그램 P 버전 1은 환경 E에서 종료 코드 0으로 끝났다.
- 한국어 B: 같은 시험 T에서 P 버전 1의 단일 종료 코드는 0이 아니었다.
- English A: In trial T, version 1 of program P finished in environment E with exit code 0.
- English B: In the same trial T, the single exit code of version 1 of P was not 0.
- 제안 관계: **contradiction**; 정보: **sufficient**
- 맥락 차이: none; 확인할 슬롯: 없음
- 이유: 하나의 시험에서 종료 코드 0과 0이 아님은 충돌한다. / Zero and nonzero conflict for one exit code in one trial.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## B05 — metaphor / explicit_figurative
- 한국어 A: 수진은 생각이 나지 않는다는 비유로 “머리가 하얘졌다”라고 말했다.
- 한국어 B: 수진의 머리카락 색은 검다.
- English A: Sujin said “My mind went blank” as a metaphor for being unable to think.
- English B: Sujin has black hair.
- 제안 관계: **neutral**; 정보: **sufficient**
- 맥락 차이: none; 확인할 슬롯: 없음
- 이유: 명시된 비유는 머리카락 색을 함의하거나 부정하지 않는다. / The explicit metaphor neither entails nor denies a hair color.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## B06 — metaphor / literal_color
- 한국어 A: 사진 F에서 수진의 모든 머리카락은 흰색이다.
- 한국어 B: 같은 사진 F에서 수진의 머리카락 중 적어도 한 가닥은 흰색이 아니다.
- English A: In photo F, all of Sujin’s hair strands are white.
- English B: In the same photo F, at least one of Sujin’s hair strands is not white.
- 제안 관계: **contradiction**; 정보: **sufficient**
- 맥락 차이: none; 확인할 슬롯: 없음
- 이유: 이는 비유가 아니라 동일 사진의 전칭 진술과 반례다. / This is a universal claim and counterexample in the same photo, not a metaphor.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## B07 — reference / unknown_person
- 한국어 A: 그는 오늘 출근했다.
- 한국어 B: 그는 오늘 출근하지 않았다.
- English A: He went to work today.
- English B: He did not go to work today.
- 제안 관계: **undetermined**; 정보: **needs_context**
- 맥락 차이: unknown; 확인할 슬롯: person_identity, utterance_date
- 이유: 두 문장의 화자·지시 대상·발화일을 공유한다고 가정하지 않는다. / Shared speakers, referents, and utterance dates are not assumed.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## B08 — reference / fixed_person
- 한국어 A: 직원 M은 2025년 3월 2일에 출근했다.
- 한국어 B: 같은 직원 M은 2025년 3월 2일에 출근하지 않았다.
- English A: Employee M went to work on March 2, 2025.
- English B: The same employee M did not go to work on March 2, 2025.
- 제안 관계: **contradiction**; 정보: **sufficient**
- 맥락 차이: none; 확인할 슬롯: 없음
- 이유: 동일 인물·날짜·출근 정의로 고정한다. / Person, date, and the definition of going to work are fixed.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## B09 — exception / without_approval
- 한국어 A: 규칙 R을 준수하는 모든 전송은 유효한 사전 승인을 받는다.
- 한국어 B: 규칙 R을 준수하는 전송 X가 유효한 사전 승인을 받지 않았다.
- English A: Every transfer that complies with rule R has valid prior approval.
- English B: Transfer X complies with rule R but has no valid prior approval.
- 제안 관계: **contradiction**; 정보: **sufficient**
- 맥락 차이: none; 확인할 슬롯: 없음
- 이유: 규칙 준수 전송에 대한 전칭 조건과 반례가 충돌한다. / The universal condition conflicts with its counterexample.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## B10 — exception / with_approval
- 한국어 A: 규칙 R을 준수하는 모든 전송은 유효한 사전 승인을 받는다.
- 한국어 B: 전송 X는 유효한 사전 승인을 받았다.
- English A: Every transfer that complies with rule R has valid prior approval.
- English B: Transfer X has valid prior approval.
- 제안 관계: **neutral**; 정보: **sufficient**
- 맥락 차이: none; 확인할 슬롯: 없음
- 이유: 승인은 필요조건이지 충분조건으로 명시되지 않았다. A만으로 X의 승인 여부도 알 수 없다. / Approval is necessary, not stated to be sufficient; A alone does not establish X’s approval.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## B11 — quantifier / all_to_one
- 한국어 A: 상자 B에는 공이 적어도 하나 있고 그 안의 모든 공은 빨갛다.
- 한국어 B: 상자 B 안의 공 중 적어도 하나는 빨갛다.
- English A: Box B contains at least one ball, and every ball in B is red.
- English B: At least one ball in box B is red.
- 제안 관계: **entailment**; 정보: **sufficient**
- 맥락 차이: none; 확인할 슬롯: 없음
- 이유: 존재를 명시하여 공집합 문제를 피한다. / Existence is stated explicitly to avoid the empty-set issue.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## B12 — quantifier / one_to_all
- 한국어 A: 상자 B 안의 공 중 적어도 하나는 빨갛다.
- 한국어 B: 상자 B 안의 모든 공은 빨갛다.
- English A: At least one ball in box B is red.
- English B: Every ball in box B is red.
- 제안 관계: **neutral**; 정보: **sufficient**
- 맥락 차이: none; 확인할 슬롯: 없음
- 이유: 일부의 성질을 전체로 확대할 수 없다. / A property of some members cannot be generalized to all members.
- 사람 라벨 검토: 대기 / 번역 의미 동등성 검토: 대기

## 검토 응답

예: `B01 관계·조건 승인 / 번역 승인`, `B05 번역 수정: …`, `B07 판정 보류: …`.
영어를 확신하기 어렵다면 한국어만 검토하거나 번역 검토를 보류해도 된다. 한국어 승인만으로 영어를 승인하지 않는다.
실제 응답 뒤에만 검토자·승인 결정·내용 해시를 기록한다. 내용이 바뀌면 양쪽을 재검토한다.
검토 레코드는 신원 인증이 아니다. 파일에 이름이 있다는 사실만으로 검토가 증명되지는 않는다.

## 채점 연결

`python ai-brain/tools/score_bilingual_context.py --predictions <별도 JSON>`
예측 형식: `{"predictions":[{"id":"B01","language":"ko","relation":"contradiction","sufficiency":"sufficient","context_difference":["none"],"missing_slots":[]}, ...]}`
모든 id마다 ko/en 하나씩 필요하다. 도구는 모델을 실행하지 않으며 라벨과 번역 검토가 모두 완료되지 않으면 차단한다.
언어별 축별 정확도, 전체 축 일치 정확도, 모순 오탐, 언어 간 결정 일치도를 보고한다.
현재 실제 점수 없음. 영어 학습 효과를 측정한 것이 아니다. 공개 개발 문항이므로 독립 최종 평가로 사용하지 않는다.

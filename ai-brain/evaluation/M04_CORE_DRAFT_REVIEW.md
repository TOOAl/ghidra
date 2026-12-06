# M04 문의 초안과 원문 대조

## 진행 범위

사용자의 “맞는 것 같아.”는 계획에 대한 잠정적인 긍정 의견으로 보존한다. 최종 정답/번역/초안 승인이나 학습 허용으로 확대하지 않는다. 이번에는 기존 M04 문법 해석에서 요일을 가져와 고정 템플릿으로 이메일 초안을 작성하고, assistant가 직접 원문과 대조했다. 일반 자연어 생성기/자동 의미 검토기를 새로 구현한 것이 아니다.

## 원문

- Write an email to the coordinator asking whether a Friday slot is available.
- State that you are unavailable before noon.
- Do not claim that a booking has been confirmed.

## 초안

> Dear Coordinator,
>
> Since I am unavailable before noon, could you let me know whether any slots are available at or after noon on Friday?
>
> Thank you.

의미 풀이(유일한 번역/무오류 번역 보증 아님):
담당자님께, 저는 정오 전에는 시간이 안 되므로 금요일 정오 또는 이후에 이용 가능한 시간대가 있는지 알려주실 수 있을까요? 감사합니다.

## 원문·초안 대조 — assistant 수동 검토

| 항목 | 초안의 근거 | 검토 |
|---|---|---|
| 금요일 가능 여부 문의 | whether any slots are available ... on Friday? | 질문이며 예약 확정/수락 선언이 아님 |
| 정오 이전 불가 보존 | I am unavailable before noon | 개인 일정 제한을 보존함 |
| 사정과 요청 연결 | Since ..., could you ...? | 제한이 문의 이유로 연결됨 |
| 정오 포함 여부 | at or after noon | 정오 자체를 배제하지 않음 |
| 가용시간 확대 방지 | slots are available | 시간대 존재를 묻지 내가 오후 언제든 가능하다고 말하지 않음 |
| 예약 확정 주장 방지 | 전체 초안 수동 확인 | 확정됐다는 주장도, 확정되지 않았다는 현실 상태 주장도 없음 |

실제 분량 조건이 없으므로 현재 분량 적합성을 별도로 판정하지 않는다. 원문에 없는 활동/정확한 날짜/담당자 이름은 추가하지 않았다. '정오 또는 이후'는 사정에 맞춘 문의 범위 제안이지 원문이 지정한 유일한 답은 아니다.

## 실행 기록과 한계

M04_CORE_DRAFT_TRACE.json에 원문해시·해석·초안·검토 근거를 보존했다. CognitiveCycle에서 위임→결과수신을 실행하고 awaiting_review에 둔다. assistant의 수동 검토는 별도 필드에 기록하며 자동 의미 인증 또는 사용자의 승인으로 처리하지 않는다. review('accept')/학습후보 추가/학습 업데이트는 하지 않았다.

외부 LLM/로컬 모델/실제 이메일 발송 없음. 템플릿 생성과 수동 검토이며 우리 코어가 스스로 일반적인 이메일 의미를 이해·검토하는 능력을 입증하지 않는다. 이전에 검토한 예제를 다시 사용한 공개 pilot다.

사용자에게 초안과 검토 근거를 제시한 뒤 구체적인 추가 의견을 받는다. 이후 문맥/조건이 추가되면 해당 판단을 갱신한다.

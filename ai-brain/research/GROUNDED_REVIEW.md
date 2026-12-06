# 조건별 원문·결과 근거를 연결한 검토

## 코어 원칙

결과를 받았다는 사실과 조건을 만족한다는 판단은 별개다. 이번에는 검토자가 어떤 조건을 어떤 원문/결과 구절로 판단했는지 남기고 검토 대상 결과를 고정했다.

## 구현

CognitiveCycle 생성자의 task_source를 지정하면 원문 연결 모드다. 이 모드의 결과 수신에는 작업ID가 필수이고 기존 review 호출은 거부한다. review_identity로 현재 결과의 작업ID/계획개정/출력SHA256/출처 문자열을 받고 review_grounded(identity, decision, checks)를 호출한다.

각 조건에 condition_index/status/source_quote/output_quote/rationale가 필요하다. 등록 조건 순서와 개수, 인용문이 기록된 원문과 출력에 실제 존재하는지 검사한다. 항목이 하나라도 잘못되면 검토를 기록하지 않는다. unknown/violated 조건의 accept 금지 규칙도 유지한다.

이전 위임/계획/출력의 검토ID는 현재 결과에 사용하지 못한다. 근거가 바뀌어 needs_reassessment면 검토도 차단한다. 이 ID/해시는 출처 인증이 아니라 대응 확인이다.

중요: anchor_presence_verified=true는 구절 존재 검사일 뿐이다. 잘못 고른 인용문/틀린 논리라도 문자열이 존재하면 이 검사로 잡지 못한다. semantic_entailment_verified=false/evidence_independently_verified=false를 유지한다. '주장 없음'을 검사할 때 전체 출력 인용을 제공할 수 있으나 부재 판단 자체는 수동 검토다. 이 점을 자동 의미 검증으로 확대하지 않는다.

기존 task_source 없는 사이클의 review 계약은 호환 유지한다. 새 보증이 모든 기존 호출자에 적용되는 것은 아니다. 자연어에서 조건을 자동 추출하는 기능/서버·모델 연결/영속화/멀티스레드 원자성은 미구현이다. task_source와 인용문이 진짜 외부 원본인지도 별도 확인이 필요하다.

## M04 추적

M04_GROUNDED_REVIEW_TRACE.json은 기존 공개 M04 원문과 템플릿 초안을 사용한 별도 사이클 재현이다. assistant 수동 검토를 조건별로 입력하고 구절 존재/검토대상 일치를 검사했다. accept는 이 assistant 검토기록의 결정이며 사용자 초안 전체 최종 승인/독립적 의미 인증이 아니다. 기존 검토대기 추적은 변경하지 않았다. 학습후보/업데이트와 능력 향상 주장은 없다.

## 검사

신규8tests 및 관련8개 파일 총71tests 통과(GROUNDED_REVIEW_TEST_RESULTS.txt). 원문/출력에 없는 구절, 이전대상ID, 조건누락/순서, 근거갱신, legacy검토 우회, unknown승인차단 등을 검사했다. Python compile/diff 검사 통과. 원격 CI는 미실행이며 명령만 추가했다.

다음 실제 인지 평가에서는 단순히 인용문이 있는지를 넘어 해당 구절이 조건의 충족/위반/미확인을 정말 뒷받침하는지, 반례와 추가 문맥에서 판단을 고칠 수 있는지 평가해야 한다.

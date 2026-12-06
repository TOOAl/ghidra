# 발화 출처 독립 검토 준비 상태

작성자 검토 질문 10건(`evaluation/language_event_attribution_review_prompts_v1.json`, SHA-256 `315e5c7a90a0f6cfa124098e34352cf2894a84a4ba7690285e6d5d5e022ec3e1`)에 대한 빈 양식 `evaluation/language_event_attribution_review_template_v1.json`과 검증기 `tools/validate_attribution_review.py`를 작성했다. 현재 **검토 완료 0/10, 완료 false, 독립성 인증 false, 의미 인증 false, 학습 승인 false**. 입력한 검토자는 라벨(direct/reported/ambiguous/unknown), 구간, 이유, 이전 사례 노출 여부를 적는다. 구간 범위·ID·누락 등 구조만 검사하며 실제 인용 해석이나 이력 진위는 검사하지 않는다.

조작된 응답 10/10을 모두 direct로 채워도 `complete=true`라는 형식만 인정하고 독립성/의미 인증/학습 허가는 계속 false. `prior_exposure=no` 역시 자기 신고일 뿐 독립성 증명이 아니다. 저장소에는 답안이 있으므로 이 파일만으로 맹검이 되지 않는다. prompts 파일만 별도 독립 한국어 검토자에게 제공하고, 동일 사례 작성/이전 노출 여부와 이견을 별도로 검토해야 한다. 가능하면 **새 사례**를 별도 검토자가 만들어 표현 변형/인용 범위·보고 근거를 포함해야 한다. 검토자에게 신원정보·자격증명·앱 연결은 요구하지 않는다.

로컬 검증기 테스트 2건 및 `git diff --check` 통과, CI 설정에 형식 검사 추가(원격 CI 미확인). 외부 라벨·권리·출처 인증과 전체 맥락 이해는 아직 확보되지 않았다. 이 개발용 준비는 다음 단계 승격이 아니다.

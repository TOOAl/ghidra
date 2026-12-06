# 언어 공방 시작 요청: 본문을 읽기 전 거부

2026-11-08. 실제 버그 위험: 기존 POST 경로는 공방 요청의 Origin을 확인하기 **전에** `Content-Length`만큼 요청 본문을 읽었다. 다른 출처·거대한 본문·본문 없는 매우 큰 길이 헤더 때문에 메모리 사용 또는 요청 지연이 생길 수 있었다. `launch_brain.py`의 언어 공방 시작 경로 전용 `_language_workshop_request_check()`를 JSON 역직렬화 앞에 놓았다.

검사 순서: 같은 출처 Origin/Host → `application/json` Content-Type → 유효한 1~256바이트 Content-Length → **엄격한 UTF-8 디코딩/JSON 파싱** → 정확한 `{"confirm_development_only":true}` → 훈련 시작. 거부 상태: 다른 출처 403, 다른 타입 415, 너무 큰 길이 413, 확인 거부 400. 이 변경은 **공방 시작 경로에만 적용**한다. 기존 다른 API 전체의 요청 크기 제한·인증을 해결한 것은 아니다. 요청 헤더 Origin은 완전한 신원 인증 수단이 아니다.

`tools/test_language_workshop_request.py` 4개 테스트 통과(잘못된 UTF-8 거부·정상 JSON 디코딩 회귀 검사 포함) 및 자동 게이트에 추가(원격 실행 미확인). 실제 실행 중인 HTTP 서버에 본문을 보내지 않고 `Content-Length: 1000000000`을 선언했을 때 즉시 413, 다른 Origin 403, text/plain 415, 정상 헤더지만 확인이 false일 때 400 응답 확인. 모두 훈련을 시작하지 않았다. 헤더 변경 후에도 동일 출처/정확한 확인 본문으로 실제 API 훈련을 시작해 202 수락, 종료 후 `complete`·exit 0·4조건 결과·`model_installed=false`를 확인했다. 후속으로 이 경로만 기존의 `decode(errors='ignore')`를 피하도록 수정했다. 잘못된 UTF-8 바이트를 참 확인 본문 앞에 붙인 실제 HTTP 요청은 400으로 거부됐고, 학습 작업 상태는 기존 완료 기록 그대로였다. 이 정상 경로 확인은 작성자 개발 실험에 한정된다.

# 언어 공방: 종료코드와 완료 영수증을 분리한 오류 수정

2026-11-08. 새 실패 반례를 발견했다: 학습 자식 프로세스가 exit code 0을 반환했더라도 `result.json` 자체가 없거나 불완전하면 공방 메모리 상태가 `complete`로 남을 수 있었다. `LanguageWorkshop._run()`의 성공 조건을 `rc == 0` **그리고** `validate_receipt()` 성공으로 바꿨다. 누락/불완전 결과는 `failed` 및 `invalid_artifact_or_provenance`로 표시하며 UI에서 오류 이유를 숨기지 않는다. 기존 `may_install_weights=false`는 변하지 않는다.

자식 프로세스 시험: 정상 서버 종료 시 별도 실행 중인 테스트 자식 프로세스가 실제 종료됨, exit 2와 부분 영수증은 실패, **exit 0이지만 영수증 없음도 실패**. 동시 시작은 한 건만 수락. `tools/test_language_workshop.py` 14건 PASS. 공방 UI는 별도 스크립트 `web/language-workshop.js`의 모의 DOM 6개 경로 PASS (취소/성공/실패/진행/이상 승격 상태). 기존 서버가 새 HTML·JS를 HTTP 200으로 전달하며 서버 재시작 후 검증된 마지막 결과는 `complete`, `model_installed=false`로 확인했다.

한계: 자식의 exit code·파일 해시와 저장 예측의 재실행 일치는 작성자 개발 과제 내 계산의 검사다. 서명된 외부 감사, 평가군 미노출, 독립 라벨/권리, 모든 실제 브라우저·운영체제 장애를 보증하지 않는다. 개발 반례 6개는 여전히 네 조건 모두 0/6, 후보 승격 불가.

# 공방 완료 뒤 영수증 손상 검사 (2026-11-08)

관찰: 엄격 UTF-8 변경 후 정상 HTTP POST가 202로 시작되었고, 뒤이어 GET에서 `complete`, 종료코드 0, 네 조건의 `development_results`, `model_installed=false`를 확인했다. 이는 작성자 개발 실험의 실행 확인일 뿐 독립 언어 능력 검증이 아니다.

발견한 오류: 실행 중 완료된 작업의 `result.json`이 **나중에 삭제되거나 JSON이 손상**되면 이전 `status()`는 완료 상태를 그대로 보여줄 수 있었다. `LanguageWorkshop.status()`가 완료 상태에서 누락 영수증을 `failed/missing_artifact`로, 읽을 수 없는 영수증을 `failed/unreadable`로 표시하도록 수정했다. 결과를 노출하지 않고 설치 상태는 계속 false다. 기존의 해시 불일치·무효 영수증 거부도 유지한다. 손상된 원본을 자동 삭제하거나 새 영수증을 만들지 않는다.

추가 회귀 검사 1건(누락·손상 두 경우)과 격리 HTTP GET 검사 1건을 포함하여 로컬 Python 관련 검사 27건 통과, Node 모의 DOM 6경로 통과, `git diff --check` 통과. 실제 서버를 새 코드로 재시작한 후 저장 영수증의 HTTP 복원은 `complete`·네 조건·설치 false·`restored_receipt=true`를 확인했다. 실제 저장 증거는 훼손하지 않고 별도 임시 폴더의 HTTP 서버로 누락·손상 영수증이 각각 `failed/missing_artifact`, `failed/unreadable`이 되는 것을 확인했다. 외부 브라우저에서의 접속·시각 검사는 별도다.

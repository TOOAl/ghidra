# 복원 점검의 원래 경고 누락 — 재현·수정

## 발견한 문제

④의 복사 무결성과 journal/현재 파일 검사만으로는 저장 당시 정책 경고를 전부 확인하지 못했다. 복사 전 원본에 이미 기한 초과나 교체 후 취소 요청이 기록돼 있어도, 정상 완료된 journal과 일치 파일만 보면 복원 fixture_checks_passed가 될 수 있었다. 정책 영수증의 작업 ID와 journal의 작업 ID도 직접 대조하지 않았다.

이는 같은 해시로 잘 복사됐다는 것과, 원래 작업이 경고 없이 완료됐다는 것을 혼동할 수 있는 빈틈이다. 실제 사용자 파일 사건이 아니라 새로 만든 격리 fixture 테스트에서 재현했다.

## 수정 전 재현

5개 경계 사례를 추가해 기존 코드에서 실행했다. 총15개 복원 테스트 중 다음 3개가 FAILED였다(원문 터미널 결과에서 확인, 이 문서는 요약 기록).
- test_late_cancel_warning_not_erased_by_copy
- test_late_completion_warning_not_erased_by_copy
- test_policy_operation_id_must_match_journal

세 경우 기대 needs_attention 대신 fixture_checks_passed가 반환됐다. 함께 추가한 불완전 journal/대상-기록 불일치 2개는 기존 코드도 검출했다. 따라서 5개 모두 기존 결함이었다고 하지 않는다.

테스트는 원본의 정책 기록 등을 의도적으로 변경한 다음 새 해시 목록을 만들어 복사했다. 전송 중 변조를 모사한 것이 아니라 '문제가 담긴 원본이 정확하게 복사된 경우'를 검사한 것이다.

## 수정

- atomic.inspect_fixture에서 확인한 journal의 operation_id를 점검 결과에 포함한다.
- 복원 위치에서 정책 상태·기한·취소 경고·원래 작업 상태/오류를 확인한다.
- 정책의 operation_id와 journal의 operation_id가 불일치/미확인이면 정상 통과하지 않는다.
- 경고가 있으면 needs_attention으로 남기고 추가 정상 smoke demo는 생략한다. 파일이 깨졌다고 단정하거나 경고를 제거해 자동 정상화하지 않는다.
- 취소/기한 등 경고 내용을 결과 report.stored_policy_check에 남긴다.

## 수정 후 증거

복원15개 및 관련9개 테스트 파일 총120개 통과. SAVE_RESTORE_REGRESSION_RESULTS.txt 참조. 정상 임시 데모는 M11_SAVE_RESTORE_RECHECK.json에 별도 보존했다. 이전115개 로그와 당시 데모는 덮어쓰지 않았다.
같은 호스트/신뢰 단일 작성자/임시 fixture 범위다. 실제 USB·타OS·정전·전체 두뇌·모델 추론 검증 아님. 작업 기록 위조 방지/완전한 정책 의미 검증/미관측 장애 전체 탐지의 보증도 아니다.

## 원칙

복사 성공과 저장 작업의 성공을 분리한다. 새 위치에서 실행됐다는 이유로 기존 경고를 지우지 않는다. 한 번 통과한 검사도 경계 사례를 추가해 실패 가능성을 다시 찾는다.

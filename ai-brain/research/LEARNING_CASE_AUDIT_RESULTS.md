# 사례 감사 도구: 첫 구현과 검사 결과

## 이번 구현

- `tools/audit_learning_cases.py`: `evaluation/learning_retention_transfer_contract.json`을 읽어 사례 목록 JSON의 구조를 검사한다. 표준 라이브러리만 사용한다.
- `tools/test_audit_learning_cases.py`: assistant 작성 도구 시험용 fixture와 오류 주입 검사. fixture는 독립 의미 평가 자료가 아니다.

검사 항목:
1. 필수 필드, 열거값, 일부 필드의 기본 자료형/빈 문자열.
2. 글의 지지/반박 인용이 실제 문자열의 Python 문자 offset과 일치하는지.
3. 지지/반박 인용 존재 여부와 textual_status의 형식적 일관성.
4. 기존 expected_status는 글 내부 판정의 별칭으로 한정. 현실 판정으로 대체하면 오류.
5. 현실의 corroborated/counterevidence/contested 표기에 증거 기록이 있는지.
6. 현실 증거 기록에 출처·주장·인용·주장 시점·관측 시점·출처 의존 그룹·한계가 적혀 있는지.
7. 사례 ID 중복과 잘못된 pair 참조.
8. 미검토·노출 이력 누락·미해결 대안 해석·필수 현실 검증 미수행을 차단 사유로 표시.

글의 supported와 현실의 not_checked가 공존하는 것은 정상이다. 자동으로 같은 상태로 맞추지 않는다.

## 실행 결과

실행: `python ai-brain/tools/test_audit_learning_cases.py -v`

**8개 unittest 통과.** 인용/상태 오류, 근거 없는 현실 확인 표기, 필수 검증 미수행, 중복/끊긴 연결, 잘못된 입력, 출처 의존 기록 누락, 검토 라벨만으로 평가 승인하지 않는지 검사했다. 두 Python 파일 compile 및 git diff --check도 통과했다. 로컬 검사이며 원격 CI 실행은 없다.

## 출력과 종료 코드

실행 예: `python ai-brain/tools/audit_learning_cases.py 사례목록.json`

- `structural_pass`: 구현된 형식 검사의 통과 여부.
- `errors`: 구조 오류.
- `blockers`: 사례 기록에서 드러난 일부 검토/평가 차단 사유.
- `evaluation_ready`: 현재 초안 단계에서는 항상 false.
- 종료 0은 구조 통과일 뿐 평가/학습/행동 허가가 아니다. 구조 오류는 1, JSON 읽기·파싱 실패는 2.

## 아직 하지 못하는 것

이 도구는 문장 의미·함의·출처 진위·권리·최신성·실제 독립성을 인증하지 않는다. 아무 문자열을 적어 필수 필드를 채우는 조작을 막는 도구도 아니다. review_status=reviewed라는 자기 표기가 독립 검토의 증명이 될 수 없으므로 평가 승인은 하지 않는다.

인용 존재 여부만 검사하므로, 결론이 여러 문장의 추론이나 허용 배경에만 의존하는 사례는 현재 포맷이 충분하지 않을 수 있다. 그 경우 인용을 억지로 만들지 말고 포맷 확장 전 사례를 보류한다. 시각 문자열의 달력 유효성, 복제 출처 자동 탐지, pair의 의미 동등성, 모든 계약 차단 조건의 자동 검사는 아직 미구현이다. 현실 평가용 정답 구축 프로토콜도 아직 없으므로 해당 scope는 별도 차단한다.

새 학습 0, 모델 평가 0, 일반 언어 이해 향상 입증 없음. 다음은 독해/현실 확인이 갈리는 소수 사례를 **개발 진단용**으로 기록하고 사례별 가정과 반례를 검토하는 일이다. 외부 기출·해설을 독립 평가로 재분류하지 않는다.

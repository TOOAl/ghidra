# 검토 응답과 자료 묶음의 연결 보강

## 해결한 구체적 오류

기존 128건 패킷과 새 부정문 명료화 24건 패킷 모두 R0001부터 ID를 사용한다. ID만으로 응답을 합치면 서로 다른 질문에 판단이 연결될 수 있다. 또한 기존 검토 CLI는 128건 경로에 고정되어 있었다.

새 도구 `tools/validate_h1a_review_packet.py`는 두 패킷을 명시적 경로로 지원한다. 기존 데이터와 생성기는 바꾸지 않았다.

- 응답 파일은 packet_manifest_sha256과 review를 가진 봉투 형식이다.
- 패킷 manifest가 지정한 구성 파일 해시를 확인하고, 응답의 manifest 해시도 대조한다.
- 다른 패킷의 응답, 패킷 파일 변경, 이전 응답 이후 manifest 변경을 거부한다. manifest의 공백만 바뀌어도 새 바이트 버전으로 취급하므로 기존 응답은 자동 재연결하지 않는다.
- 응답 생성은 새 파일만 허용한다. 기존 검토 파일을 덮어쓰지 않는다.
- 패킷 파일명에 경로 탐색이나 직접 구성 파일의 symlink를 허용하지 않는다. 악성 저장소에 대한 완전한 보안 경계는 아니다.

해시는 파일 연결과 우발적 변경을 검사할 뿐 작성자 신원·출처 진위·독립성·의미 정답을 증명하지 않는다. 누군가 manifest와 응답을 함께 다시 작성하면 이 도구만으로 진위를 확인하지 못한다. 전자서명이나 인증 서버를 구현한 것이 아니다. 원래 소스 파일 전체의 재검증도 이 도구의 범위가 아니다.

## 사용 절차

저장소 루트에서 24건 패킷에 대한 새 응답 파일을 만든다. 아래 응답 파일명은 예시이며, 실제 완료 응답은 아직 없다.

```sh
.venv/bin/python ai-brain/tools/validate_h1a_review_packet.py \
  --packet ai-brain/state/language_understanding/h1a_negation_clarification01 \
  --init-response review-response.json
```

생성된 파일의 review.responses를 작성한다. 이 파일에는 작성자 정답을 복사하지 않는다. 판정 의미와 근거 기록 원칙은 `H1A_SEMANTIC_REVIEW_PROTOCOL.md`를 따른다. 응답의 packet_manifest_sha256은 다른 패킷에 맞추려고 수동 변경하지 않는다.

```sh
.venv/bin/python ai-brain/tools/validate_h1a_review_packet.py \
  --packet ai-brain/state/language_understanding/h1a_negation_clarification01 \
  --responses review-response.json
```

128건 패킷은 --packet 경로를 `ai-brain/state/language_understanding/h1a_semantic_review01`로 바꾸고 별도 응답 파일을 만든다. 기존의 봉투 없는 응답을 자동 추정해 연결하지 않는다. 과거 응답이 있다면 어떤 버전을 보고 작성했는지 확인한 뒤 명시적으로 이관해야 한다.

exit 0은 구조 검사 성공이다. pending이 남아 있어도 exit 0일 수 있으므로 complete와 counts를 함께 읽는다. exit 2는 패킷/응답 거부다. 전부 작성하더라도 semantic_certified, training_authorized, evaluation_ready, independence_verified는 false다.

## 로컬 시험

새 검사 7개 + 이전 검사 47개 = 54개 통과. 다음 음성 대조를 포함했다.

1. 공통 ID를 가진 다른 패킷 응답 거부.
2. 원문·질문 파일 또는 기본 응답 양식 변경 거부.
3. manifest 버전 변경 후 이전 응답 거부.
4. 부적절한 파일 경로와 구성 파일 symlink 거부.
5. CLI 재생성 시 기존 응답 파일 보존 및 exit 2.
6. 패킷과 응답을 읽는 동안 원자료 무변경 확인.
7. 두 패킷의 pending 수 128/24 및 비인증 상태 확인.

시험용 응답은 임시 디렉터리에서만 생성·제거했다. 실제 검토 결과로 저장하지 않았다. 기록은 `state/language_understanding/h1a_review_binding01/TESTS.txt`와 verification.json이다. py_compile와 git diff --check 통과. 원격 CI 미실행, 추가 학습 0회, 실제 독립 검토 완료 0건.

## 이제 필요한 것은 무엇인가

파일·응답 연결 준비는 보강했다. 하지만 이 도구를 더 검사한다고 질문의 의미가 자동으로 확정되지는 않는다. 다음 실질 판단은 24건의 작은 명료화 묶음에서 다음을 읽고 이견을 기록하는 것이다.

- 부정된 관계의 주체/대상을 묻는 표현이 자연스럽고 명료한가?
- ‘글이 조건 없이 긍정한’이 글의 서술 범위를 표현하며 현실 사실 확인으로 오해되지 않는가?
- 주체/대상이라는 용어를 쓰지 않은 자연스러운 질문에서도 같은 구별이 가능한가?

검토자는 작성에 관여했는지와 답안을 미리 봤는지를 기록해야 한다. 사용자가 일부 항목을 검토하면 그것은 해당 항목의 실제 사용자 피드백이지만, 자동으로 모든 항목의 독립 검토 완료로 확대하지 않는다. 작성 에이전트의 재검사는 계속 자기 점검으로 부른다. 이견이 있으면 원답을 방어해 통과시키기보다 수정·제외 사유로 남긴다.

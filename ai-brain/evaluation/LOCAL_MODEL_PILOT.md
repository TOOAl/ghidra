# 최소 로컬 실행 프로토콜과 모델 연결

## 목표·현재 상태

외부 API 없이 폴더 안의 모델·실행기를 사용하여 한·영 4요청의 **개발용 연결 점검**을 한다.
정확도 평가·학습·운영 두뇌 갱신은 하지 않는다. 수정안 정답과 번역은 여전히 별도 검토 대기다.

실제 수행: manifest 미지정 상태에서 preflight를 실행했고 `BLOCKED: No model/runtime manifest selected`로 차단됐다.
실제 GGUF/llama-server 추론은 이번 작업에서 실행하지 않았다. 단위 테스트의 가짜 모델/응답/권리 레코드는 LLM 실행 증거가 아니다.

## 구성 — 모두 ai-brain 폴더 안의 상대경로

```text
ai-brain/
  evaluation/local_pilot_protocol.json
  evaluation/local_model_manifest.example.json
  evaluation/local_model_manifest.json       # 직접 검토하여 새로 작성
  evaluation/bilingual_context_revision_r2.json
  models/<선택한 모델>.gguf
  runtime/<현재 OS용 llama-server와 필요한 라이브러리>
  licenses/<모델·실행기·의존성의 이용조건/고지>
  tools/run_local_model_pilot.py
  state/local_model_runs/<실행별 고유 디렉터리>/
```

실행물·모델·라이선스 문서의 기대 SHA-256을 manifest에 고정한다. `additional_files`에 필요한 의존 파일도 포함한다.
모델 파일의 hash를 계산한 사실과 신뢰할 만한 출처의 정본임을 대조한 것은 다르다. 출처 URL·정확한 변형·라이선스를 확인한다.

## 먼저 해야 할 권리 검토

1. 공식 출처에서 모델/실행기를 선택하고 해당 버전의 이용조건과 고지를 폴더 내부에 보존한다.
2. 로컬 추론 허용과 개인 외장하드 복사 허용을 각각 검토한다. 재배포·상업 이용·후속 학습은 별도 검토다.
3. template를 **별도 파일** `evaluation/local_model_manifest.json`으로 복사하여 실제 상대경로와 SHA-256을 채운다.
4. 실제 확인 후에만 다음 선언을 채운다. 이름이나 문자열만으로 권리·사람 검토가 인증되지는 않는다.
   - 최상위 `status`: `reviewed_for_local_portable_use`
   - `rights.status`: `reviewed`
   - `rights.reviewer`, `model_source_url`, `runtime_source_url`
   - `local_inference_permitted`, `portable_copy_permitted`: 실제 확인 결과에 따라 true
5. 모델/실행기 라이선스는 별도 파일 두 개 이상으로 지정한다. 의존성도 그 이용조건에 따라 보존한다.

템플릿은 실행 가능하거나 승인된 manifest가 아니다. 도구는 다운로드/권리 승인/모델 선택을 자동으로 하지 않는다.
**파일을 우리가 모두 보관하는 것과 제3자 모델의 지식재산권을 독점 소유하는 것은 다르다.** 실제 이용조건을 넘는 소유·재배포 권리를 약속하지 않는다.

## 실행 방법

아래 명령은 `ai-brain` 폴더에서 실행한다. Python 3.10 이상이 필요하며 Python 자체도 목적지에서 준비해야 한다.

```sh
# 기본값: 사전 점검만. manifest 없으면 종료 코드 2로 차단됨.
python tools/run_local_model_pilot.py

# 실제 검토한 manifest로 경로·권리 선언·파일 해시·입력 예산 확인
python tools/run_local_model_pilot.py --manifest evaluation/local_model_manifest.json

# 명시적 동의 후에만 로컬 서버를 시작하고 4요청 전송
python tools/run_local_model_pilot.py --manifest evaluation/local_model_manifest.json --execute
```

서버를 기존에 켜둘 필요가 없다. 지정한 실행기를 직접 시작하고 임시 loopback 포트에서 readiness를 기다린다.
서버 인자: 지정 GGUF, alias portable-pilot, 127.0.0.1, CPU, context 4096, threads 2, parallel 1.
llama-server 버전이 인자를 지원하지 않으면 시작 실패로 기록하고 다른 엔진·외부 API·규칙 답변으로 대체하지 않는다.
서버 stdout/stderr는 수집하지 않는다(DEVNULL). 실패 원인은 시작 상태·종료 코드와 요청 오류로 기록하며,
더 자세한 실행기 진단은 신뢰할 수 있는 환경에서 별도로 수행해야 한다.

출력 위치는 `state/local_model_runs` 내부만 허용하고 고유 디렉터리를 새로 만든다.
절대경로·상위 이동·심볼릭링크를 거부한다. 출력에 운영 vault/기억 경로를 지정할 수 없다.
이동 후 경로를 현재 폴더에서 다시 구성하므로 이전 드라이브 문자에 의존하지 않는다.

## 입력·출력 계약

- protocol에 데이터셋 파일 SHA-256을 고정하며 문항 파일이 바뀌면 실행 전에 차단한다. 수정본은 검토 후 별도 protocol 버전으로 다룬다.
- 기본 입력은 B04-r2/B06-r2 × ko/en = 4요청. gold/candidate/검토자·해설·정답은 프롬프트에서 제외한다.
- 원문 context/A/B만 입력한다. 모델은 다음 JSON만 반환하도록 요청받는다.

```json
{
  "relation": "contradiction",
  "context_quotes": ["입력에서 정확히 인용한 구절"],
  "questions": [],
  "external_verified": false
}
```

- relation은 entailment/contradiction/neutral/undetermined 중 하나다. undetermined에는 확인 질문이 있어야 한다.
- 인용이 실제 입력에 있는지 검사한다. 인용이 있다는 사실은 결론을 정당화하거나 환각이 없다는 증거가 아니다.
- 추가 필드·명령·마크다운·잘린 생성·가짜 인용·외부 검증을 했다는 응답은 계약 오류로 기록한다.
- 모델 응답은 문자열/JSON 데이터로만 저장한다. 코드·명령·도구 호출·자동 교재·운영 기억으로 실행/반영하지 않는다.
- 오류를 고쳐 정답처럼 만들거나 동일 요청을 몰래 재시도하지 않는다. timeout/HTTP/형식 오류를 별도 보존한다.

## 실행 영수증·오류 기록

- `receipt.json`: protocol·dataset·manifest·runner 해시, 모델/실행기/라이선스 목록과 기대 해시, Python/OS/아키텍처, 상대경로 인자, 오류/종료 상태.
- `case_*.json`: 실제 입력/요청, 제한 내 원시 응답과 모델 텍스트, 파싱 결과 또는 오류, 시간, finish_reason.
- 응답 크기 상한 초과/통신 중단 등으로 원문 전체를 얻을 수 없는 경우에는 전체 응답을 보존했다고 하지 않는다.
- ko/en 판단 차이를 진단으로 표시한다. 일치해도 함께 틀릴 수 있고, 불일치만으로 편향이라고 판정하지 않는다.
- 환경/기록에는 민감정보가 있을 수 있다. 기본 테스트는 합성 사례뿐이며 영수증은 Git에서 제외하지만 외장하드 복사에는 함께 보존한다.

종료 코드: 0=preflight 통과 또는 계약 오류 없는 진단 완료, 2=사전 조건 차단, 3=실행/요청/계약/정리 오류, 130=사용자 중단.
**0은 정답·무편향·무환각·성능 통과를 뜻하지 않는다.** 실행 요약의 scored/trained/production_promoted는 항상 false다.

## 편향·환각 안전장치와 한계

| 방어 | 실제 하는 일 | 하지 못하는 일 |
|---|---|---|
| 로컬 전송 | http.client로 127.0.0.1 고정, proxy/redirect 사용 안 함, API 키 없이 요청 | 실행기 자체의 네트워크·파일 접근을 OS 수준으로 차단하지는 않음 |
| 실행 환경 | API 키·proxy 등 부모 환경 전체를 넘기지 않음, 실행별 HOME/cache 사용, offline 환경 플래그 | 악성 실행기·공유 OS의 공격·모든 동적 의존성 위험 제거 아님 |
| 증거 경계 | 합성 입력·명시 문맥만, 외부 검증 주장 거부 | 모델이 형식을 지키며 틀린 판단을 하는 것은 가능 |
| 출력 격리 | JSON 데이터만, 별도 상태 폴더, 실행 코드/운영 기억 갱신 없음 | 출력 내용이 의미적으로 안전하거나 참이라는 보증 아님 |
| 언어 대조 | ko/en 동일 문항의 관계 차이 보고 | 성별·문화·주제 편향 전체 평가 아님 |
| 보류 처리 | 질문 없는 undetermined 거부, 정확도 점수 없음 | 불필요한 보류를 정답으로 인정하지 않으며 별도 검토 필요 |
| 버전/실패 보존 | 해시·원문 응답·오류 기록, 자동 fallback 없음 | 실패 원인이 자동으로 밝혀지는 것은 아님 |

전용 방화벽/오프라인 호스트·신뢰할 수 있는 런타임을 사용해야 엄격한 외부 통신 차단을 주장할 수 있다.
해시 검사 후 파일 변경 가능성, 임시 포트 선택 경쟁, 호스트 공격을 완전히 제거한 보안 실행기는 아니다.
런타임 내부에서 실제 로드한 메모리까지 독립적으로 입증하는 장치는 없다.
메모리/디스크의 하드 격리 한도는 구현하지 않았다. CPU·토큰·요청 수는 제한하지만 GGUF가 큰 경우 OOM 가능성이 있다.
시작 대기와 HTTP socket timeout이 있으며 악성/고장 런타임에 대한 엄격한 전체 wall-clock/자식 프로세스 격리 보증은 아니다.

## 외장하드 이식

1. 해당 OS/아키텍처에서 CPU GGUF 추론이 가능한 모델 크기를 정하고 목적지의 자원을 확인한다.
2. 모델·실행기·동적 라이브러리·라이선스·protocol·manifest·문항·코드·영수증을 **폴더 전체**로 보존한다.
3. 서버가 종료됐는지 영수증과 프로세스를 확인하고 복사한다. 서버 사용 중 파일을 바꾸거나 복사하지 않는다.
4. `PORTABLE.md`의 manifest/ship/verify 절차를 사용한다. 새 PC에서 기존 manifest로 해시를 재검사한다.
5. 목적지에서 preflight 후 별도의 실제 연결 점검을 한다. 다른 OS에는 해당 플랫폼 실행기와 의존성이 필요하고,
   이를 바꿨다면 새로운 artifact manifest를 검토해 만든다. 전 모델 결과의 동일성을 보증하지 않는다.

additional_files 목록의 완전성을 자동 증명하지는 않는다. Python·OS 드라이버·시스템 라이브러리는 호스트 의존성이 남을 수 있다.
현재는 디렉터리 이동과 해시 보존을 단위 테스트했을 뿐, 실제 외장하드·Windows/macOS 모델 실행을 검증하지 않았다.

## 다음 평가 단계 — 아직 구현/수행하지 않은 것

사람이 검토한 문항의 새 고정 평가, 주제/표현/인물 속성의 대응 대조, 불필요 보류율·모순 오탐/미탐·의미 보존 검토,
개발/최종 평가 분리, 중복/누출 점검을 추가한다. 이 smoke test 결과만으로 실제 시스템에 승격하지 않는다.

## 이번 구현 검증 결과

신규 테스트 22개와 기존 문항/학습/준비도/런타임/포터빌리티 단위 검사 등 총 106개 통과. 신규 검사는 가짜 파일·가짜 응답·mock 프로세스 등을 사용한다. relocation 테스트는 공백 경로로 복사한 fixture의 해시/상대경로 검사다. 실제 모델 실행이나 USB/다른 OS 호환성 검증은 아니다. 실제 preflight는 미지정 manifest를 차단했으며 출력 영수증을 남겼다.

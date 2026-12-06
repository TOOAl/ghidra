# 자동 후보의 제한 요청 검사 — 첫 어댑터

## 이번 구현

공통 시작기에 `--probe-runtime`을 추가했다. 일반 시작/--check-runtime은 여전히 모델 POST를 하지 않는다. 새 명령은 자동 계획의 후보 중 Ollama에서 현재 로드돼 있다고 보고한 모델을 대상으로, 별도 정책으로 허용된 경우에만 최대 한 번 짧은 요청을 시도한다. 네이티브 프로세스를 시작하거나 모델을 내려받지 않는다.

이는 자동 선택 전체가 아니라 후보 검증의 첫 어댑터다. OpenAI 호환 서비스/새 모델 로드/설치 실행기 탐색/모델 자원 요구량 검증은 미구현이다. 프로필 없는 일반 대화의 자동 모델 선택은 아직 차단 상태를 유지한다.

## 명시적인 시험 허용

`state/runtime_probe_policy.json`의 형식:

```json
{"schema": 1, "allow_loaded_model_probe": true, "excluded_models": []}
```

운영 파일은 자동으로 생성하지 않았다. 파일이 없거나 구조가 틀리거나 허용값이 false면 POST하지 않는다. 이는 시험 허용 정책이며 특정 엔진/모델을 매번 사용자가 고르는 프로필과 다르다. 후보는 자동 발견 목록과 로드된 모델 목록의 교집합에서 이름순으로 하나만 고른다. 이름순은 품질/자원 최적 순위가 아니다. 제외된 후보는 시험하지 않는다.

## 어댑터의 검사와 제한

- 고정 loopback Ollama URL만 사용. 환경 프록시를 무시하고 리다이렉트를 거부한다.
- /api/ps를 두 번 확인해 시험 직전에도 모델이 로드됐다고 보고하는지 확인한다. 이는 원자적 lease가 아니다. 그 직후 모델이 내려가면 /api/chat이 재로드를 유발할 가능성을 배제하지 못한다.
- 일반 사용자 기억/질문을 전송하지 않고 짧은 고정 시험문을 보낸다. stream=false, 요청 출력8tokens, context512를 지정한다.
- 각 HTTP 호출 소켓 timeout3초/응답 최대64KiB. 이는 전체 경과시간 상한이 아니다. 천천히 오는 응답/서버 내부 처리/토큰 제한 미준수까지 강제로 막지 못한다. 서버 작업 중단이나 RAM/VRAM 상한을 보증하지 않는다.
- 모델 ID 일치·done=true·비어 있지 않은 응답 구조를 확인한다. 'OK'라는 의미를 정확히 이해했는지, 답의 진실성, 실제 백엔드/가중치 실행은 인증하지 않는다.
- 요청을 시도한 시점 model_request_sent=true이며 서버가 받았다는 인증은 아니다. 실패/타임아웃은 failed_or_unconfirmed로 남긴다.
- 성공도 response_observed / this_request_only, execution_verified=false, production_selection_authorized=false다. 자동 선택/상태 승격 또는 이전 환경 성공 캐시를 만들지 않는다.
- --probe-runtime은 UI를 시작하지 않고 응답관측시 exit0, 차단/실패시 exit2. exit0은 의미 정확성/실행 보증 코드가 아니다.

## 검증

신규9tests 및 관련12개 파일 총157tests 통과(RUNTIME_VALIDATION_TEST_RESULTS.txt). 허용정책 부재/false/제외/로드전후변화/요청상한/타임아웃/잘못된응답/CLI미허용시UI미실행 등을 모사했다. HTTP transport의 실제 네트워크/리다이렉트/시간 제한 실험을 수행한 것은 아니다. Python compile과 diff 검사 통과. 원격 CI는 실행하지 않았다.

실제 모델/GPU/Ollama 서비스/Windows/macOS 실기는 이번에 실행하지 않았다. 운영 허용 정책도 생성하지 않았다. 따라서 실제 모델을 시험했다고 보고하지 않는다.

직전 실제 응답은 수동 전사 후 response_automatic_plan_delivery_check.json exact_match=true. 플랫폼 자동 인증이 아니다.

## 다음

서버측 취소/소유 프로세스 정리와 자원 제한을 갖춘 실행 어댑터, 실제 자원요구량·백엔드 지원 관측, 환경별 실기 시험을 연결한다. 현재의 소켓/토큰 요청 제한을 운영체제 격리나 무오류 자동 실행으로 확대 해석하지 않는다.

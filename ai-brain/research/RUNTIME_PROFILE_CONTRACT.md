# 명시적 실행 프로필과 거부 사유

## 이번 변경

PortableSLMBridge는 이제 첫 엔진/첫 모델을 자동 선택하지 않는다. 기본 설정 경로는 models_dir.parent/state/runtime_profile.json이며 생성자 profile_path로 다른 파일을 명시할 수 있다. 파일이 없거나 유효하지 않으면 기억 검색·정리 또는 규칙 기반 코드합성으로 대체하고 모델 POST를 보내지 않는다. 엔드포인트 GET 탐색은 기존처럼 수행한다.

설정 형식(schema 1, 네 필드만 허용):

```json
{
  "schema": 1,
  "engine_id": "llama_cpp",
  "model": "사용자가 선택한 정확한 모델 ID",
  "min_available_gib": 1.5
}
```

위 1.5는 형식 설명용 숫자이지 모델 권장값이나 실측 요구량이 아니다. 운영 파일을 자동 생성하지 않았다. min_available_gib는 유한한 양수이며 사용자가 검토한 정책상 RAM 여유 하한이다. 실행기가 보고한 모델 ID와 정확히 일치해야 한다. 허용 engine_id는 llama_cpp/ollama/lm_studio이고 기존 고정 loopback 엔드포인트를 사용한다. 임의 외부 URL 허용은 이번 범위가 아니다.

## 계약

- profile_missing / profile_unreadable / profile_invalid: 설정 부재·읽기/파싱 실패·구조 검증 실패.
- memory_unknown: OS 메모리 관측이 미확인. 임의 고정 RAM으로 대체하지 않는다.
- memory_below_profile_floor: 선언한 RAM 하한에 못 미침.
- selected_model_or_endpoint_unavailable: 선택한 엔진/모델을 조회하지 못함. 다른 모델/엔진으로 조용히 바꾸지 않는다.
- eligible_for_request: 프로필 형식과 관측 RAM 하한을 충족했다는 뜻. 모델 로드·추론·내용 정확성 검증 완료가 아니다.

선택 결과에는 selection_basis=explicit_profile, 선택 프로필과 관측 근거/한계를 남긴다. 기존 online은 이제 프로필/메모리 조건과 선택한 모델 목록을 충족한 요청 후보가 있다는 뜻이며 실제 추론 성공은 아니다. 두 요청 경로(기억응답/코드합성)는 online=false일 때 POST하지 않는다.

모델 파일 크기/해시/권리/실행기 버전/컨텍스트 길이/VRAM/컨테이너 한도/동시작업/TOCTOU는 아직 이 선택 계약으로 검증하지 않는다. 장치 보유 여부가 곧 CUDA·Metal 백엔드 호환성이라는 가정도 하지 않는다. 이 정책 하한만으로 자원 적합성 전체를 보증하지 않는다. 엔진 시작기/launch 스크립트는 아직 별도이며 GGUF 자동 로드 경로까지 없앤 것이 아니다.

## 검증 및 실패 이력

신규 tools/test_runtime_profile.py 11tests 및 관련9개 파일 총133tests 통과(RUNTIME_PROFILE_TEST_RESULTS.txt). 누락/잘못된형식/미선택모델/메모리미확인/실제0/목록순서변경/두 요청경로 POST 차단 등을 검사했다. 여러 잘못된 값은 subTest이며 별도 테스트 수로 부풀리지 않았다.

기존 mock 로컬 HTTP 합성 통합검사는 임시 명시 프로필과 모사 RAM을 설정하도록 변경했으며13checks 통과했다(RUNTIME_PROFILE_MOCK_INTEGRATION.txt). 이는 실제 LLM 실행이 아니다.

첫 회귀에서 기존 모니터 검사의 '목록조회 복구=online' 가정이 실패했다(RUNTIME_PROFILE_INITIAL_FAILURE.txt). 검사를 삭제하지 않고 '목록 복구 + 프로필 없으므로 요청 차단' 두 조건을 검사하도록 바꿨다. 실제 모델추론·타OS 실기·원격 CI는 실행하지 않았다.

직전 응답은 수동 전사 후 초안과 일치를 확인했다(response_runtime_discovery_delivery_check.json). 자동 캡처/플랫폼 인증은 아니다.

## 다음 경계

실행기 시작 스크립트와 이 선택 정책을 일치시키고, 모델·실행기·상태의 이식 가능한 명시 인터페이스로 연결한다. 특정 PC 사양을 설계의 필수 전제로 요구하지 않는다. 어떤 환경에서도 작동하는 두뇌라는 목표의 일부 안전장치이지 목표 달성 선언이 아니다.

## 후속 시작 정책

시작스크립트가 첫 GGUF를 자동실행하던 경로는 이후 제거했다. 공통 run_brain.py 및 STARTUP_CONTRACT.md 참조. 명시적 네이티브 엔진 어댑터 구현은 남았다.

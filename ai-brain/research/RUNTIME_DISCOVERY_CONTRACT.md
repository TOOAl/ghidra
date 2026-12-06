# 환경 발견과 실행 검증의 경계

## 목표 / 범위

어떤 환경으로 옮겨도 상태와 검증 원칙을 유지하며 실행 경로를 선택하는 두뇌가 목표다. 이번 작업은 장치 발견과 엔진 목록 조회를 실행 검증으로 오인하지 않도록 상태를 분리하는 단계다. 전체 실행기 어댑터/명시 프로필 전환 완료가 아니다.

## 구현

host_probe._detect_accelerator:
- Apple Silicon 아키텍처는 Metal `candidate`, NVIDIA 이름 조회는 `device_observed`다.
- 두 경우 모두 backend_verified=false/runtime_verified=false. 하드웨어 단서가 모델 실행기의 CUDA/Metal 지원 증거는 아니다.
- 도구 부재는 unknown이지 GPU 부재 또는 CPU 실행 성공 증거가 아니다. 도구 실패는 error 및 예외 유형을 기록한다.
- 기존 accelerator/accel_mode는 호환을 위해 유지하고 accelerator_observation을 추가했다. 환경 참고 점수에서 미검증 가속기 후보 보너스를 제거했다.

slm_bridge.detect_active_engine:
- 모델 목록 조회 성공은 models_listed이며 ready가 아니다. discovery_status, inference_verified=false, backend_verified=false 추가.
- 기존 online=true는 과거 소비자 호환을 위한 '목록이 있는 엔드포인트 발견'이다. 추론 성공 판정으로 사용하면 안 된다.
- 첫 목록 모델을 쓰는 기존 동작은 아직 유지하되 selection_basis=legacy_first_listed_unverified로 노출한다. 명시 자원/모델 프로필 선택으로 대체한 것은 아니다.
- GGUF 파일 발견만으로 엔진/추론 성공 상태가 되지 않는다. fallback은 memory_fallback_not_model_inference다.

answer_with_memories:
- 비어 있지 않은 응답을 받은 경우 request_observation.status=nonempty_response_received, scope=this_request_only를 반환한다.
- 이 상태는 실제 추론을 독립 증명하거나 내용 정확성/백엔드/다음 요청 성공을 인증하지 않는다. semantic_correctness_verified=false이고 발견 결과의 inference_verified도 false로 유지한다.
- 엔진 요청 실패/빈 출력은 memory_fallback과 이유를 기록한다. 기억 검색 결과가 모델 추론 성공을 대신하지 않는다.
- 이번 request_observation은 기억 응답 경로에 적용했다. 코드합성 경로는 기존 via/이유 계약을 유지하며 전 경로 통합은 남았다.

## 검증

신규9tests 및 관련8개 파일 총122tests 통과. RUNTIME_DISCOVERY_TEST_RESULTS.txt 참조. Windows/macOS 실기, GPU 실기, 실제 모델 실행은 수행하지 않았다. HTTP 응답과 장치 명령은 mock으로 검증했다. Python compile 및 diff whitespace 검사도 최종 통과했다.

편집 중 최초 py_compile에서 닫는 괄호가 주석 뒤에 들어간 SyntaxError가 발생했다. 괄호 위치 수정 후 compile과 전체 위 테스트 통과. 이 실패를 없었던 것으로 보고하지 않는다.

직전 실제 final은 수동 전사하여 response_host_unknown_fix_delivery_check.json exact_match=true를 확인했다. 이는 제공한 전사문 대 초안 일치이며 자동 캡처/플랫폼 인증은 아니다.

## 다음

1. 첫 모델 자동선택 대신 명시 모델/실행기 프로필과 호환성 거부 사유 계약.
2. 시작기·엔진·기억 fallback을 실행 경로로 분리하고 상태·경로 이식 계약에 연결.
3. 모사와 실기를 구별한 환경 매트릭스. 단일 PC 사양을 설계의 전제로 요구하지 않음.

UI의 모든 엔진 설명, CPU 관측, 코드합성, 임의 외부 소비자가 새 상태를 올바르게 쓰는지까지 검증한 것은 아니다.

문서 초안 제목에 요청하지 않은 일본어가 섞이는 오류가 발생해 한국어 제목으로 수정했다. 최종 문서/응답에는 남기지 않는다. 사후 수정이지 사전 예방 성공은 아니다.

## 후속 상태

이 문서 작성 당시 남아 있던 브리지 첫모델 자동선택은 후속 명시프로필 구현으로 제거했다. RUNTIME_PROFILE_CONTRACT.md 참조. 시작스크립트 통합은 여전히 미완료다.

# 환경 자동 인식과 검증 계획 — 1차 구현

## 사용자 교정에 따른 방향

사용자: “시스템을 자동 인식하게 만드는 것이 더 효과적이지 않을까?”

명시 프로필을 최종 사용 방식으로 삼지 않는다. 자동 관측→후보 발견→조건 검증→제한된 실행 확인→선택이 목표다. 이번에는 수동 프로필이 없어도 환경과 발견한 모델 후보를 바탕으로 다음 검증 항목을 생성하도록 구현했다. 모델 자동 선택·실행까지 완료한 것이 아니다.

## 변경

- `brain_engine/environment_plan.py`: 관측값과 후보로부터 검증 계획을 생성하는 순수 함수. OS/아키텍처/메모리/가속기 관측과 후보 출처를 유지한다.
- `slm_bridge.detect_active_engine`: 고정 loopback 세 엔드포인트 모델목록에서 모든 후보를 모아 automatic_plan을 생성한다. 프로필 유무와 무관하다. 현재는 실행 중인 서비스 탐색이며 디스크 전체의 설치 실행기/버전/기능 탐색은 아니다.
- `run_brain.py`: --check-runtime 및 일반 시작 JSON에 automatic_plan을 포함한다. 이전의 'profile_missing'만으로 끝나지 않고 발견된 후보와 후속 검증 항목을 볼 수 있다.
- 후보마다 runtime_protocol / model_resource_requirements / bounded_load_and_response_test를 요구한다. 메모리 미관측이면 memory_observation도 요구한다. 메모리 관측 성공만으로 모델 적합성을 추정하지 않는다.
- 입력 목록 순서와 무관한 엔진ID/모델ID 정렬과 중복 제거. 성능순위/최적모델 추천이라고 부르지 않는다.
- 후보는 needs_validation이며 selected_model=null, model_request_authorized=false, execution_verified=false다. 이번 계획 생성은 모델 POST/다운로드/네이티브 시작을 하지 않는다.
- 순수 계획 API에 excluded_engines/excluded_models를 받아 제외 사유를 생성한다. 이 정책 인자는 현재 API에서만 사용 가능하다. 운영 정책 파일/UI 연결 및 기존 명시 프로필 요청 경로에 대한 공통 강제는 아직 구현하지 않았다. 네트워크/메모리 상한 등의 다른 정책은 구현 완료가 아니다.

## 현재의 중요한 제한

자동 실행을 안전하게 허용할 검증기가 아직 없으므로, 명시 프로필이 없으면 기존 요청 경로는 여전히 차단된다. automatic_plan은 이 차단을 우회하지 않는다. 이것이 궁극 설계가 아니라 미완성 단계임을 명시한다. 기존 명시 프로필 호환 동작도 유지한다.

실행기 버전/모델 요구량/컨테이너 한도/지원 백엔드/디스크 공간/제한 실행 및 정리 검증은 아직 계획 항목일 뿐이다. 이들을 실행한 것처럼 상태를 올리지 않는다. 계획은 매 발견 호출마다 새로 만들고 이전 환경 성공 캐시를 사용하지 않는다. 환경 fingerprint나 자동 실기 재검증 기능을 완성했다는 뜻은 아니다.

## 검증

신규8tests 및 관련11개 파일 총148tests 통과: AUTOMATIC_ENVIRONMENT_PLAN_TEST_RESULTS.txt. 프로필 없는 브리지 후보발견/POST미호출, 관측미확인, 자원관측≠적합성증명, 제외정책/잘못된정책, 순서독립/중복제거, 환경변화 후 재계획, 빈후보 대체경로 검사.

장치/HTTP는 모사이며 실제 모델/GPU/타OS 실기/전체 UI 실행은 수행하지 않았다. Python compile, diff whitespace 검사 통과. CI 테스트 명령만 추가했고 원격 실행하지 않았다.

직전 방향 교정 답변은 response_automatic_direction_observed.txt에 수동 전사했다. 그 답변의 사전 초안이 없어 초안 일치 판정은 불가(response_automatic_direction_delivery_check.json). 자동 캡처/플랫폼 인증은 아니다. 사전검사 기록을 소급해 만들지 않았다.

## 다음 구현

실행기 정보·모델 요구량을 자동 관측하는 어댑터와 제한된 실행 검증기를 연결한다. 운영 정책에서 허용한 후보만 시험하고, 성공/실패/미확인 및 정리 결과를 구별한 뒤 선택하도록 한다. 특정 PC 사양 제공을 자동 인식 설계의 선행조건으로 삼지 않는다.

# 환경 관측의 미확인 계약 — 1차 구현

## 상위 목표와 이번 범위

환경이 바뀌어도 지식·기억·상태와 검증 원칙을 보존하며 실행을 이어가는 두뇌가 목표다. 이번에는 어떤 환경인지 모를 때 고정 숫자를 관측값으로 가장하던 경로부터 수정했다. 모든 OS용 어댑터나 전체 코어 분리를 구현한 것은 아니다.

## 구현한 계약

`brain_engine/host_probe.py`의 memory 관측은 다음을 반환한다.
- status: measured / unknown / unsupported / error
- total_bytes / available_bytes 및 기존 호환 필드 total_gb / available_gb
- method / reason / unit / availability_basis / limitation
- runtime_verified=false

관측하지 못하면 수치 필드는 null이다. unsupported는 해당 OS 어댑터가 없다는 뜻, unknown은 필요한 관측 자료 부재, error는 API/파싱/값 검증 실패다. UI에서는 이들을 실제 0으로 바꾸지 않고 '미확인'으로 표시한다. 실제 관측 available=0은 유효 값으로 유지한다.

Linux는 MemTotal/MemAvailable 및 kB 단위를 확인하고 MemFree를 같은 의미로 대신 쓰지 않는다. macOS는 페이지 크기를 출력에서 확인하고 free pages만 집계하며 availability_basis=free_pages_only 및 한계를 기록한다. 이는 Linux MemAvailable과 같은 측정 정의가 아니다. Windows는 API 반환 실패와 값 범위를 확인한다. Windows/macOS 분기는 모사 자료로 검사했으며 실기 검증으로 보고하지 않는다.

기존 *_gb 키는 호환을 위해 유지하지만 실제 단위는 1024^3의 GiB로 명시한다. OS 메모리 스냅샷이며 컨테이너 한도/프로세스별 가용량/모델 로드 가능성을 검증하지 않는다.

## 소비자와 UI의 변경

- probe_host는 memory 구조를 포함하고, 미확인 메모리로 blueprint 메모리 적합성을 계산하지 않는다.
- 디스크 관측 실패도 0으로 바꾸지 않고 null로 둔다. 메모리/디스크가 미확인이면 환경 점수는 null/unknown.
- 측정됐더라도 환경 점수는 heuristic 참고치이며 runtime_verified=false. 모델의 메모리 요구 예시는 illustrative_ram_estimate_only로 표시한다.
- 환경 평가의 무제한 실행/스왑 구동 보장 문구를 제거하고 실제 모델 실행 검증이 별도임을 명시했다. 다른 화면/모듈의 모든 과장 문구를 감사 완료한 것은 아니다.
- web/app.js와 web/ui-v3.js에서 null→80점, null→70% 같은 낙관적 fallback을 제거했다. 0점/0%는 그대로 보존한다. 미확인 막대 폭0은 관측값0과 다르므로 텍스트/aria-label로 구별한다.
- index.html의 관측 전 기본 화면도 RAM/CPU/OS/점수를 미확인으로 변경했다. 무제한 실행 표현을 기본값으로 쓰지 않는다. 캐시 버전을7.1로 변경했다.
- launch_brain의 콘솔은 None을 숫자처럼 출력하지 않고 unknown으로 표시한다.

## 검증 증거

- tools/test_host_observation.py 신규18tests 통과: 미지원/자료 부재/API 오류, 단위/범위, 0보존, Windows/macOS 모사, 소비자 전파, 초기 HTML, 두 JS 텔레메트리 DOM stub 검사 등.
- 관련12개 테스트 파일 총172개 통과: HOST_OBSERVATION_TEST_RESULTS.txt. Node가 있는 환경에서 두 UI 코드의 helper와 렌더 블록을 최소 DOM에 실행했다. 전체 브라우저 E2E/실제 서버 화면 점검이 아니다.
- 두 JS node --check와 host_probe/launch_brain py_compile 통과. 원격 CI는 실행하지 않았고 테스트 명령만 추가했다.
- ENVIRONMENT_MEMORY_AFTER_FIX.json에는 미지원 OS 모사 결과(null/unsupported)와 현재 샌드박스 Linux의 별도 실제 메모리 관측을 보존했다. 사용자 PC 사양으로 해석하지 않는다. 이전 ENVIRONMENT_UNKNOWN_MEMORY_REPRO.json은 수정 전 증거로 유지한다.

## 남은 작업

CPU 수/가속기 감지, 런타임 선택/시작 스크립트, 실제 실행 적합성, 컨테이너 한도는 아직 독립적인 관측·검증 계약으로 모두 바꾸지 않았다. 이번 수정이 모든 모델의 자동 시작을 차단하거나 모든 환경에서 실행 가능함을 보증하지 않는다.
다음에는 장치 감지와 실행기 호환/로드/동작 검증을 분리하고, 추정·관측·검증 상태를 실제 엔진 선택 계약에 연결한다. 환경 미확인을 모델 준비 완료로 바꾸지 않되 특정 사용자 PC 사양 제공을 설계의 전제로 요구하지 않는다.

모델 추론/학습/타OS 실기/실제 외장하드 시험은 이번에 수행하지 않았다. 환경 적응 계층의 일부 안전장치를 구현한 결과다.

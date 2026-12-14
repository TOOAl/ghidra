# 공통 시작 경로와 CPU 모델 정책

## 목표와 범위

기본 기억 UI는 Python 표준 라이브러리만으로 동작하며 GPU가 필수 요구사항이 아니다.
정상 시작은 폴더에 이미 보관된 CPU 실행기·GGUF와 관측 RAM이 모두 적합할 때만
관리형 로컬 모델을 시도한다. 조건이 불명확하거나 실행·준비가 실패하면 모델 요청을
보내지 않고 기억 모드로 남는다. 외부 서비스나 인터넷에서 모델·실행기를 받아오지 않는다.

## 시작 경로

ai-brain 폴더에서 (기본 UI는 Python 3.10 이상):

- Linux/macOS: `sh start_brain.sh` (대체: `sh start_mac_linux.sh`)
- Windows: `start_brain.bat` (대체: `start_windows.bat`)
- 공통 직접 실행: `python run_brain.py --host 127.0.0.1 --port 8765`
- 발견/계획만: `python run_brain.py --check-runtime`

플랫폼별 래퍼는 해당 OS·CPU 아키텍처의 준비된 venv를 확인하고, 없으면
`runtime/python`에 함께 둔 Python을 사용하며, 둘 다 없을 때만 시스템 Python으로
돌아간다. 현재 체크아웃의 `runtime/`에는 `.gitkeep`만 있으므로 번들 Python은 아직
없고, 이 소스 상태만으로는 Python 설치 없는 실행을 보증하지 않는다. UI 기본 바인드는 loopback이다.
래퍼는 브라우저를 자동으로 열거나 일시정지하지 않는다. Windows의 `%TEMP%` Ghidra
helper 경로는 안내에만 사용한다. 원격으로 UI를 노출하려면 `--host`를 명시해야 하며,
인증/보안은 별도 검토가 필요하다.

## 관리형 CPU 모델 시작 정책

1. `state/runtime_profile.json`이 있으면 사용자 정책을 보존한다. 이 경우 관리형
   llama-server를 시작하거나 프로필을 대체하지 않는다. 명시 프로필이 선택한 외부
   엔진은 사용자가 소유하며 UI 종료 시 자동 종료하지 않는다.
2. 프로필이 없을 때만 OS에 맞는 정규 파일
   `runtime/llama-server`(POSIX) 또는 `runtime/llama-server.exe`(Windows)와
   `models/*.gguf`를 찾는다. 심볼릭 링크, 하위 폴더 모델, 다운로드 후보는 선택하지 않는다.
3. OS가 보고한 가용 RAM을 관측한다. Linux에서는 읽을 수 있는 cgroup 한도를 가용량에
   함께 반영한다. 관측이 미확인/오류이면 기억 모드다.
4. 각 파일의 시작 RAM 하한은 `ceil_quarter(1.5 × GGUF 크기 + 1.5 GiB + 컨텍스트 여유)`
   로 추정하며 기본 컨텍스트는 2,048 토큰이다. 이 값은 보수적 사전 선택 휴리스틱이지
   실제 모델 적합성 보증이 아니다. 하한을 넘는 후보 중 가장 큰 파일 하나를 고른다.
   후보가 없거나 어느 것도 맞지 않으면 기억 모드다.
5. 비어 있음을 확인한 loopback `127.0.0.1:8080`에서 서버를 실행하고 항상
   `--n-gpu-layers 0`을 전달한다. 따라서 관리형 GGUF 실행은 CPU 경로이며 GPU가 필요
   없다. 포트가 사용 중이면 기존 서비스를 채택하거나 종료하지 않고 기억 모드로 남는다.
6. 준비 확인은 `/v1/models`의 모델 목록이 선택 모델 전용 alias와 일치하는지까지만
   본다. 프로필을 만들기 전에 RAM을 다시 측정하고, 로드 후 가용량이 1.5 GiB 미만이거나
   미확인이면 관리형 서버를 종료하고 기억 모드로 남는다. 임시 프로필로 기존 브리지의
   메모리 가드도 계속 적용한다. 실행 중 그 가드가 막히면 소유한 서버를 종료하고 임시
   프로필을 제거한다. 서버 준비는 추론 요청·응답·정확성 검증이 아니다. 답변 요청이
   실패하면 기존 기억 fallback으로 돌아간다.
7. UI가 종료되고 진행 중인 UI 작업이 정리된 뒤 관리형 프로세스만 종료한다. 관리형
   프로필은 임시 디렉터리에 두며 앱 상태에 사용자 프로필을 쓰지 않는다.

누락·RAM 부족·알 수 없는 자원·포트 충돌·실행 실패·제한 시간 내 준비 실패는 모두
기억 모드로 안전하게 전환된다. 실행 중인 외부 Ollama/LM Studio를 자동 시작·중지하거나
저장소 위치를 바꾸지 않는다. `OLLAMA_MODELS`는 기존 사용자 설정을 보존하고 미설정일
때만 드라이브 `models/`를 기본값으로 설정한다. 이 설정은 외부 서버 격리를 보증하지 않는다.

## CPU 의존성 준비

기본 기억 UI와 관리형 llama.cpp 서버 경로는 Python 표준 라이브러리와 미리 넣은 네이티브
실행기만 필요하다. 선택형 NumPy/PyTorch 개발 기능용 Python 환경은 명시적으로 준비한다:

- 오프라인 wheelhouse: `setup_portable.sh --prepare-cpu` 또는 `setup_portable.bat --prepare-cpu`
- 사용자가 허용한 패키지 인덱스 접근: 위 명령에 `--allow-network` 추가
- 오프라인 휠 위치: `runtime/wheelhouse/cpu/`
- CPU 의존성: `requirements-cpu.txt`, 새 OS/아키텍처별 격리 venv에 설치
- 준비 과정은 Python 3.11–3.15를 요구한다. 기본 UI만 쓰는 Python 3.10 호환성과는 별도다.
- 성공 후에도 관리형 GGUF 추론에는 별도 `runtime/llama-server[.exe]`와 실제
  `models/*.gguf`가 필요하다. 설치기는 이 파일들을 다운로드하지 않는다.

패키지 설치 기본값은 네트워크 차단이다. 기존 환경을 덮어쓰지 않고, CPU 전용 Torch 검증이
실패하면 새로 생성한 venv만 제거한다. venv는 생성 PC의 기본 Python 설치 경로에 의존할 수
있다. 다른 PC에서 실행되지 않으면 래퍼는 시스템 Python으로 폴백한다. 따라서 이 검사는
OS/CPU별 폴더 준비이지 다중 PC 이식 보증이 아니다.

## 상태 보고와 검사 의미

`run_brain.py`는 발견/계획 JSON을 출력한다. `--check-runtime`은 GET 검색과 side-effect-free
CPU 계획만 수행하며 native 엔진 시작이나 모델 POST는 하지 않는다. CPU 후보 또는 사용자
프로필의 요청 후보가 있으면 exit 0, 둘 다 없으면 exit 2다. exit 0은 시작 성공·추론 응답·
내용 정확성을 뜻하지 않는다. 일반 UI 시작 때만 CPU 관리자가 실제 실행을 시도한다.

보고서와 `/api/status`는 `native_engine_started`, `model_request_sent`, `inference_verified`,
CPU 선택 사유와 준비 상태를 따로 유지한다. 모델 목록이 확인되어도 `inference_verified`는
거짓이다. 미확인 정보를 성공으로 바꾸거나 사용자 프로필을 자동 생성하지 않는다.

## 현재 검증 상태

- `tools/test_cpu_runtime.py`: 18/18, `tools/test_cpu_dependencies.py`: 15/15,
  `tools/test_launch_cpu_runtime.py`: 6/6 통과. 모두 mock 메모리·프로세스·pip runner를
  사용하며 실제 llama-server나 패키지 설치를 수행하지 않는다.
- `tools/test_host_observation.py`: 21/21 (cgroup RAM 제한 적용·미확인 처리 포함),
  `tools/test_startup_contract.py`: 12/12, `tools/test_runtime_profile.py`: 13/13,
  `tools/test_runtime_discovery_contract.py`: 9/9, `tools/test_environment_plan.py`: 8/8 통과.
- 공방/경량 진입점/호환성 묶음: 47 passed, 1 skipped, 4 DeprecationWarning.
  언어·코딩 어댑터와 통합 허브의 테스트 결과이며, 실제 Windows UI↔backend 연동이나 G:
  실행 증거는 아니다. 경고는 외부 연구 데이터의 오래된 문자열 escape에서 발생했다.
- `python3 -S tools/check_offline_readiness.py --verbose`: 8/8. 표준 라이브러리 기본
  경로에서 CPU 런타임 추가가 Torch를 자동 import하지 않는 것을 확인했다.
- `python3 tools/verify_windows_bootstrap.py`: 53/53 정적·알고리즘 게이트 통과.
  네이티브 Windows cmd.exe 실행 결과는 아니며, Windows 런처 통합 테스트는 이 Linux
  sandbox에서 skip됐다.
- 관련 파일 `compileall`, POSIX `sh -n`, 새 CPU 모듈·테스트의 Ruff E/F/I(E501 제외),
  수정된 launcher/host_probe의 Ruff E/F 및 `git diff --check` 통과.
- 이 sandbox의 `--check-runtime`은 exit 2, `cpu_llama_server_missing`,
  `profile_missing`을 보고했다. 저장소에 사용할 GGUF/llama-server가 없고, 측정된 가용
  RAM도 관측 시점 약 0.3 GiB라 모델 후보를 만들지 않았다.
- 런처는 `runtime/python`의 OS용 인터프리터를 우선 확인하도록 바뀌었지만, 현재
  `runtime/`에는 `.gitkeep`만 있어 시스템 Python 3.10+ fallback이 필요하다. 기존
  `PortablePythonBundler`를 격리 실행해 보니 `success=true` 뒤에도 `sys.prefix=/usr`,
  표준 라이브러리가 `/usr/lib/python3.11`에 남았다. 그 결과는 외장하드용 독립 런타임이
  아니다.
- 이식량 산정(2026-11-08): `brain_portability.py --ship` 사전점검은 실제 제외 규칙 기준
  24.4K 항목·5,644,684,336 B payload, 10% reserve 564,468,434 B, 대상 볼륨 최소
  6,209,152,770 B 여유를 요구했다. 샌드박스 볼륨은 499,486,720 B 여유뿐이었고
  외장 드라이브가 연결되지 않아 복사 전 사전점검이 정상 중단됐다. 이 수치는 캐시·상태가
  바뀌면 달라지는 시점별 snapshot이다.
  payload 중 `.cache/` 약 4.22 GB, `research/` 약 667 MB, `state/` 약 453 MB다.
  이전 파일시스템 검사에서 27/28 게이트 통과했지만, 물리 외장 매체 검증은 아직이다.
- 새 `tools/build_frozen_app.py`는 PyInstaller onedir 패키지(인터프리터 포함)를 대상
  OS·아키텍처에서 빌드하도록 추가했다. 기본 빌드는 사용자 state·모델·추론 서버를
  제외하며, 명시적으로 전달한 데이터는 별도 복사한다. GGUF가 있으면 라이선스 고지 파일을
  요구한다. 포함된 `tools/test_frozen_bundle.py`는 빈 PATH/호스트 임시 경로로 패키지를
  복사 실행해 UI와 `/api/status`의 실제 HTTP 응답, 드라이브 내부 임시 경로를 확인한다.
- 기본 `/usr/bin/python3.11`의 PyInstaller probe는 `libpython3.11.so.1.0` 부재로 실패했다.
  이어 임시 CPython 3.11.14 shared 빌드와 PyInstaller 6.22.3을 사용해 Linux x86_64 onedir를
  실제 생성했고, 빌더 내 frozen smoke test가 통과했다. 시험은 PATH에서 호스트 Python을
  숨기고 격리 HOME/TMP를 사용해 UI와 `/api/status` HTTP 응답, 앱 폴더의 `runtime/tmp`,
  호스트 profile/temp 미사용을 확인했다. 이는 Linux x86_64 핵심 UI 시험만 뜻한다.
  Windows/macOS·다른 아키텍처·실물 외장 매체 검증은 아직 아니며 CI Actions 결과도 확인
  전이다. 기본 패키지에는 llama-server와 GGUF가 없어 추론 경로가 활성화되지 않으며,
  생성형 응답은 실행·검증되지 않았다. `llama-server --version`만으로도 모델 추론 성공을
  증명할 수 없다.

CPU 시작 테스트는 mock 검증일 뿐이다. 대상 PC에서 `runtime/llama-server[.exe]`와
`models/*.gguf`를 갖춘 뒤 실제 적합성·시작·API 응답을 검증해야 한다. 오프라인 의존성
설치 CLI는 실행했으나 `runtime/wheelhouse/cpu` 부재로 venv 생성 전에 exit 2로 거부했다.
네트워크 접근은 하지 않았고, 실제 Torch/NumPy 설치 성공은 확인되지 않았다. G: 외장
매체는 sandbox에 연결되지 않아 G:의 파일시스템·여유 공간·실행 권한, 전체 이식 후 상태
일관성 및 공방 UI↔backend 실제 연동은 대상 Windows PC에서 별도 확인해야 한다.

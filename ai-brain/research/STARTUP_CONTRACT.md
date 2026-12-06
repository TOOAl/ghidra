# 공통 시작 경로와 명시적 엔진 정책

## 목표와 결정

환경 변화에도 기억·상태·검증 원칙을 유지하는 두뇌가 목표다. 이번에는 브리지의 명시적 모델 선택 정책을 시작 스크립트가 우회하던 경로를 제거했다. 새 네이티브 엔진 어댑터를 완성한 것은 아니다.

두 시작 스크립트는 공통 `run_brain.py`를 호출한다. 첫 GGUF 탐색·llama-server 자동 실행·분리된 백그라운드 프로세스 생성은 제거했다. 네이티브 실행기는 사용자가 명시적으로 별도 시작해야 한다. 현재 프로필은 모델 ID/엔진/RAM 하한만 선언하며 네이티브 실행 명령을 포함하지 않는다.

## 사용

ai-brain 디렉터리에서:

- Linux/macOS: `sh start_mac_linux.sh`
- Windows: `start_windows.bat`
- 공통 직접 실행: `python run_brain.py --host 127.0.0.1 --port 8765`
- 발견/선택 검사만: `python run_brain.py --check-runtime`

UI 기본 바인드는 loopback이고 실제 주소를 브라우저에서 연다. 기존 Windows 래퍼의 브라우저 자동 열기/pause/Ghidra venv 존재 안내도 공통 래퍼로 단순화하며 제거했다. Ghidra 도구 설치 자체는 변경하지 않았다. UI를 원격으로 노출하려면 --host를 명시해야 하며 인증/보안은 별도 검토가 필요하다.

## 계약

run_brain은 고정된 루트에서 브리지와 같은 state/runtime_profile.json을 사용해 GET 발견/선택 검사를 수행하고 JSON 보고서를 출력한다. 보고서는 native_engine_started=false/model_request_sent=false/inference_verified=false와 선택 사유를 포함한다. 미확인 상태를 성공으로 바꾸지 않는다.

--check-runtime은 요청 후보가 있으면 exit0, 없으면 exit2. 이는 모델 실행/내용 정확성 성공 코드가 아니다. 검사 중 GET은 수행하지만 모델 POST/서버 시작은 하지 않는다. 브리지 생성자가 models 디렉터리를 준비할 수 있으므로 무조건 무변경 검사라고 부르지 않는다.

일반 시작에서는 모델 선택이 차단돼도 UI/기억 경로를 시작한다. launch_brain.py를 현재 Python 인터프리터와 인자 배열로 실행하고 자식 종료 코드를 전달한다. POSIX 래퍼는 exec, Windows 래퍼는 exit /b로 상태를 보존한다. OLLAMA_MODELS는 저장 경로 선호 설정일 뿐 이미 실행 중인 외부 Ollama 서비스의 경로나 격리를 보증하지 않는다.

운영 프로필을 임의로 생성하지 않는다. 모델을 사용하려면 해당 OS에서 호환되는 엔진을 명시적으로 시작하고, RUNTIME_PROFILE_CONTRACT.md 형식으로 선택한다. 별도 시작한 엔진은 이 래퍼의 소유 프로세스가 아니며 자동 종료하지 않는다.

## 검증

신규7tests + 관련10개 파일 총140tests 통과(STARTUP_CONTRACT_TEST_RESULTS.txt). 미확인 모델 검사exit2/선택후보exit0에서 UI 미실행, 모델차단이어도 UI 인자전달 및 자식exit7 전달, 잘못된 포트, JSON 보고서 계약을 검사했다.

POSIX 스크립트는 실제 sh로 공백 경로에서 실행하되 fake python3를 사용해 인자전달/exit23을 확인했다. 실제 UI/모델 실행 시험은 아니다. Windows는 정적 소스 검사만 했고 cmd.exe 실기 검증은 하지 않았다. sh -n, Python compile, git diff --check 통과. 원격 CI 실행 없이 테스트 명령만 추가한다.

직전 final은 수동전사 정정 후 원문/초안과 대조해 exact_match=true. 초기 전사에서 원문에 없는 일본어 혼입 오류가 있어 원문대로 정정했다. 플랫폼 자동 캡처/인증이 아니며 사전 예방 성공도 아니다.

## 남은 경계

네이티브 바이너리·모델 파일·컨텍스트·OS/아키텍처 호환성 및 상태 경로를 포함하는 명시적 실행 어댑터, 프로세스 소유권/정리, 컨테이너 한도 및 실기 환경 매트릭스는 남았다. 지금은 암묵적 실행을 없앤 것이지 모든 환경에서 모델을 자동 실행하는 기능이 완성된 것이 아니다.

## 후속 검사 어댑터

`--probe-runtime`은 별도 정책 허용하에 로드된 Ollama 후보에 짧은 POST를 시도한다. 기존 일반시작/--check-runtime의 GET-only 계약은 유지한다. RUNTIME_VALIDATION_CONTRACT.md 참조.

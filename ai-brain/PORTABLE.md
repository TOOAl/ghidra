# 외장하드 이식 절차

처음 시작하는 사람은 [쉬운 이식·검사 안내서](PORTABLE_BEGINNER_GUIDE.md)부터 읽으세요.

> **실행 방식:** Windows/macOS는 각 컴퓨터에 설치된 OS 그대로 사용합니다. 외장하드는 AI Brain 프로그램·모델·데이터를 보관하는 드라이브이며, Windows/macOS 부팅용 디스크가 아닙니다.

`git clone`은 코드만 가져옵니다. 학습 모델, 생성 스킬, 누적 상태, 원문 기억,
사용자가 보관한 실행 파일은 git에 없을 수 있으므로 **폴더 전체**를 옮겨야 합니다.

## “완전 이전”과 “설치 없는 실행”은 별도 목표

- **현재 파일·데이터의 보존 사본**은 아래 `brain_portability.py --ship`으로 `ai-brain/` 폴더
  전체를 복사합니다. 추적 파일뿐 아니라 git-ignore 데이터, 숨은 `.cache/`, state, vault,
  모델 자산, vendor 및 미추적 파일도 포함합니다. 루트 `.git/` 이력, `.toolchain/`,
  자격증명, `__pycache__`, `.pyc`, `state/brain.lock`은 의도적으로 제외합니다. 외부 `OLLAMA_MODELS`
  경로나 별도 Ghidra/JDK 설치본이 있다면 이 폴더 밖이므로 별도 조사·보존해야 합니다.
- **호스트 Python 없이 실행**하는 PyInstaller onedir는 별도 실행 앱이지 전체 백업이 아닙니다.
  `.cache/`, 전체 연구 데이터셋, vendor/toolchain과 선택형 Ghidra/학습 통합은 포함하지
  않습니다. 전체 자료 보존과 무설치 실행을 모두 원하면 전체 사본과 대상 OS/아키텍처별
  실행 앱을 함께 보관하세요. 현재 `assemble_external_drive.py`는 선택된 공유 디렉터리와
  pinned 모델을 외장 루트에 조립하지만, 전체 보존 사본을 대신하지 않습니다.

2026-11-08 최신 `--ship` 사전점검의 payload 추정치는 **5,645,310,017 B**(약 5.26 GiB),
reserve **564,531,002 B** 포함 필요 공간은 **6,209,841,019 B**였습니다. `/tmp` 가용 공간은
**469,184,512 B**로 **5,740,656,507 B** 부족해 exit 1로 복사 전에 중단됐고 목적지는 생성되지
않았습니다. 이 공간검사에서 실패했으므로 `--ship`은 원본 해시 manifest를 생성하지 않았습니다.
직후 별도 크기 재측정은 24,416개 파일, payload **5,645,314,831 B**, 필요 **6,209,846,315 B**,
가용 **469,176,320 B**였습니다. 이어진 전체 감사의 A/B/C 분류는 **1,549/17,042/5,825개**
(합계 **24,416개**)였고,
격리 재배치 시 payload **5,645,327,139 B** + reserve **564,532,714 B** = **6,209,859,853 B**가
필요했지만 가용 공간은 **469,135,360 B**뿐이어서 감사가 **27/28, exit 1**로 끝났습니다.
최종 감사 때 부족분은 **5,740,724,493 B**였습니다. 실행 중 writer가 있어 이 값들은 고정되지
않습니다. `state/` 파일 988개가 있으며 사용자 지시에 따라 준비 중 writer를 계속 실행하고,
실제 이식 직전에만 정지합니다. 샌드박스 `/` 볼륨은 ext4 하나뿐이고 외장 장치는 마운트되지
않았습니다. 실제 복사·대상 해시 대조·이동 위치 실행은 하지 않았습니다. 32 GB 이상 exFAT
드라이브를 권장합니다. FAT32는 파일당 4 GB 제한이 있고, `noexec` 마운트에서는 네이티브 앱을
실행할 수 없습니다.

## 이동 전

1. 모든 준비·검증이 끝나고 **실제 이식을 시작할 때만** 두뇌 서버·추론 서버·자동 학습
   writer를 정지합니다. 이식 직전 state/DB를 일관되게 snapshot하고 WAL·journal을 함께
   보존한 뒤 source manifest와 필요한 용량을 다시 측정합니다. 복사 중에는 writer를 재개하지
   않습니다. 사용자가 별도로 승인하기 전에는 실행 중 프로세스를 정지하지 않습니다.
2. 원본을 별도 보관하고 목적지의 여유 용량을 확인합니다. 여러 OS에서 데이터만 보관할 때는
   exFAT, Windows 전용이면 NTFS가 후보입니다. FAT32에는 파일당 4GB 제한이 있어 모델용으로
   피하세요. 다만 exFAT/NTFS는 POSIX 파일별 실행비트를 보존하지 않을 수 있고, `--ship`은
   manifest의 실행비트까지 비교합니다. frozen Linux/macOS 앱은 `AI_Brain` 네이티브 파일도
   실행 가능해야 하므로 `sh start_brain.sh`만으로 해결되지 않습니다. 실제 드라이브에서
   권한·마운트 `noexec`·앱 실행을 확인하기 전에는 실행 가능한 완전 이식으로 판정하지 마세요.
3. 검증합니다(두뇌 폴더에서):

   ```sh
   python tools/test_portability.py
   python tools/brain_portability.py
   ```

`brain_portability.py` 기본 실행은 전수 해시 뒤 임시 위치에 전체 복사·스모크를 합니다.
실제 복사량에 10% 또는 256 MiB(더 큰 값) 여유를 더한 공간이 필요하며, 부족하면
복사 전에 중단합니다. `--ship`도 목적지 볼륨의 여유 공간을 같은 방식으로 확인합니다.
파일을 쓰는 서버·학습 프로세스를 멈추기 전에는 manifest 해시나 복사를 실행하지
마세요. 목적지 공간이 충분한지 먼저 별도로 확인하세요.

## 복사·대조·실행 확인

아직 존재하지 않는 목적지 폴더를 지정합니다. 공백이 있는 경로는 따옴표로 감쌉니다.

```sh
python tools/brain_portability.py --ship "E:/외장 두뇌/ai-brain"
```

원본에서 SHA-256·크기·실행비트·보존 등급을 확정한 뒤 복사하고 대상과 대조합니다.
마지막으로 대상 경로에서 오프라인 게이트 10개를 실행합니다. 실패하면 원본을
삭제하지 마세요. 기존 목적지는 덮어쓰지 않습니다. 심볼릭링크는 거부합니다.

별도로 만든 복사본도 **이동 전에 원본에서 만든** 목록과 대조할 수 있습니다:

```sh
# 아래 <PRIVATE_PATH> 는 저장소·원본 폴더 밖의 비공개 위치로 바꿉니다.
python tools/brain_portability.py --manifest "<PRIVATE_PATH>/brain_manifest.json"
python tools/brain_portability.py --verify "E:/외장 두뇌/ai-brain" --manifest-file "<PRIVATE_PATH>/brain_manifest.json"
python tools/brain_portability.py --smoke "E:/외장 두뇌/ai-brain"
```

manifest는 개인정보·모델 내용 자체가 아닌 파일명과 해시를 포함합니다. 외부에
공개하지 마세요. 원본 폴더 안에는 쓰지 않으며, 기존 경로도 덮어쓰지 않습니다.
`.git/config`, `.git/credentials`, `.git-credentials`, `.netrc`는 보안상 제외하며,
중첩된 모델·데이터 저장소의 나머지 `.git` 객체는 함께 목록화합니다. 정상적으로
두뇌를 실행하면 상태가 바뀌므로 이전 스냅샷과의 불일치는 정상일 수 있습니다.
검사 후 쓰기 시작한 상태와 이동 직후 상태를 구분하세요.

## 코드 빌드 키트와 완성 외장 패키지는 다릅니다

이전에 만든 `../AI_Brain_Portable_LIGHT*.zip` 파일들은 오래된 코드 snapshot이므로
현재 빌드에 사용하지 마세요. 최신 코드만 포함하는 Windows/macOS/Linux 빌드 키트는
다음처럼 새 파일로 만듭니다:

```sh
python tools/build_light_zip.py --output "../AI_Brain_Portable_BUILD_KIT_MULTI_OS_2026-11-08_CI8.zip"
```

키트에는 앱 소스, OS별 빌드 도구, 고정 의존성 목록, 설정, 이 쉬운 안내서, 작은 Ghidra
smoke-test 표본이 들어갑니다. `state/`, `models/`, `vault/`, `data/`, `.cache/`, vendor,
사용자 분석 표본과 native 실행 바이너리는 포함하지 않습니다. 개인 기억 자료는 이 ZIP에
들어가지 않고 공개 저장소나 Drive로 보내지 않습니다. `BUNDLE_MANIFEST.json`에서 포함 파일의
크기와 SHA-256을 확인할 수 있습니다.

이 파일은 **Windows PC에 소스 빌더를 가져가는 코드 키트**이지 외장하드용 완성 패키지가
아닙니다. 고정 공개 모델과 네이티브 앱/Ghidra runtime은 각 OS에서 따로 준비해야 합니다.
다른 운영체제에서 바로 실행할 수 있는 결과가 아니며, 최종 외장 조립에는 실제 대상 PC의
로컬/self-hosted runner와 대상 매체가 필요합니다. 기존 출력 ZIP은 덮어쓰지 않으므로
재생성할 때 새 파일 이름을 고르세요.

## 현재 릴리스 경로: in-process Transformers 앱과 공유 외장 루트

현재 frozen 릴리스 계약은 **Qwen/Qwen3-0.6B를 Transformers/PyTorch CPU로 AI Brain 프로세스 안에서 실행**하는 것입니다. 별도 Ollama, `llama-server`, 모델 서브프로세스 또는 네트워크 추론 엔드포인트를 사용하지 않습니다. 이전 GGUF/llama-server 문단은 이 릴리스 경로에 적용되지 않습니다.

### 외장하드가 연결된 PC에서 현재 OS용 패키지를 한 번에 만들기

`tools/build_external_drive_package.py`는 로컬 private state/vault/data를 공개 저장소에 올리지 않고 새 외장하드 폴더로 조립하는 자동화 경로입니다. 로컬 Python 3.11 빌드 환경을 만들고, 고정 SHA-256 계약의 Qwen 모델과 Ghidra 배포본을 검증해 가져오며, 현재 PC와 같은 OS·아키텍처용 AI Brain 앱과 Ghidra worker를 빌드·smoke-test한 다음 외장 루트에 조립하고 해시 검증합니다. target PC에는 Python·Java·pip·별도 모델 서버가 필요하지 않습니다.

```sh
python3.11 tools/build_external_drive_package.py \
  --shared-data . \
  --output "/Volumes/AI_BRAIN/AI_Brain_Portable" \
  --confirm-data-quiesced \
  --allow-partial
```

Windows에서는 저장소의 `ai-brain` 폴더에서 `py -3.11 tools\build_external_drive_package.py --shared-data . --output "E:\AI_Brain_Portable" --confirm-data-quiesced --allow-partial`처럼 실행합니다. `--confirm-data-quiesced`는 state/DB writer가 실제로 정지된 뒤에만 지정합니다. 이 도구는 기존 output을 덮어쓰지 않으며, scratch 용량이 부족하거나 모델·Ghidra·smoke·해시 검증 중 하나라도 실패하면 성공 패키지로 표시하지 않습니다. 외부 네트워크는 공개된 고정 모델/빌드 의존성/Ghidra 배포본을 받는 데만 사용하며 개인 state/vault/data를 전송하지 않습니다.

위 예시의 `--allow-partial` 결과는 **현재 OS/아키텍처에서만 실행되는 패키지**이며 Windows/macOS/Linux를 모두 지원하는 결과가 아닙니다. 다중 OS 완성본은 Windows x86_64, 최소 한 macOS, 최소 한 Linux의 네이티브 앱과 대응 Ghidra runtime이 각각 필요합니다. 한 대의 PC는 다른 OS용 바이너리를 cross-build할 수 없으므로, 그 native artifact 폴더들을 `--app TARGET=DIR` 및 `--ghidra TARGET=DIR`로 추가 공급해야 합니다. `--allow-partial`을 생략하면 이 완전 target 집합이 없을 때 모델 다운로드나 빌드를 시작하기 전에 중단합니다.

빌드 PC에는 Python 3.11과 인터넷, 빌드·모델 임시 파일용 충분한 scratch 공간이 필요합니다. 완성 패키지를 만들 때만 실행 중인 AI Brain/학습/DB writer를 정지해야 합니다. 실제 외장 매체, 다른 OS의 native artifact, 로컬 모델 다운로드, Windows/macOS 실기 테스트는 이 sandbox에서 실행할 수 없으므로 여기서 완성 패키지를 만들었다거나 이식이 검증됐다고 주장하지 않습니다.

### 모델을 한 번 준비하고 OS별 앱을 네이티브 빌드 (저수준 수동 경로)

모델은 로컬 HF 형식 snapshot에서만 스테이징합니다. 이 도구는 모델을 내려받지 않으며 `brain_engine/model_contract.py`의 revision과 파일별 SHA-256을 검사합니다. 실패한 실험 LoRA는 복사하지 않습니다.

```sh
SHARED_ROOT="/path/to/ai-brain-shared-data"
python tools/stage_brain_base_model.py \
  --source "/path/to/local/Qwen3-0.6B-snapshot" \
  --output "$SHARED_ROOT/models/brain_model"
```

각 앱은 그 앱과 동일한 OS·아키텍처에서 빌드해야 합니다. 빌드 전용 Python 환경에서 고정된 PyInstaller 및 추론 의존성을 설치합니다. `requirements-build.txt`는 PyTorch, Transformers, Hugging Face Hub, Tokenizers, Safetensors의 버전도 고정합니다.

```sh
BUILD_ROOT="/tmp/ai-brain-native-build" # ai-brain 소스 폴더 바깥의 새 경로
SHARED_ROOT="/path/to/ai-brain-shared-data"
TAG="linux-x86_64"                      # 현재 빌드 호스트에 맞는 태그
python3.11 -m venv "$BUILD_ROOT/venv"
"$BUILD_ROOT/venv/bin/python" -m pip install -r requirements-build.txt
"$BUILD_ROOT/venv/bin/python" tools/build_frozen_app.py \
  --output "$BUILD_ROOT/apps/$TAG/AI_Brain" \
  --model-source "$SHARED_ROOT/models/brain_model"
```

빌더는 `onedir` 앱에 Python과 CPU 추론 코드를 넣고, 제공된 모델을 앱 안에 복사하지 않습니다. 빌드 기본 smoke test는 격리된 shared-data 루트에서 frozen 앱의 실제 로딩과 **비어 있지 않은 응답**을 확인합니다. 이는 추론 실행 확인이지 의미적 정확성 검증은 아닙니다. `--allow-memory-only`와 `--skip-smoke-test`는 개발용이며 release 조립 입력으로 사용하지 않습니다. 빌드 출력은 기존 경로를 덮어쓰지 않고 `ai-brain/` 소스 트리 바깥에 있어야 합니다.

### OS별 Ghidra 런타임과 외장 드라이브 조립

각 대상에서 네이티브 Ghidra ZIP/TAR 또는 이미 풀린 `ghidra_*` 디렉터리로 런타임을 패키징합니다. worker 빌드 의존성은 `requirements-ghidra-worker.txt`에 있습니다.

```sh
TAG="linux-x86_64"
python tools/package_ghidra_runtime.py \
  --distribution "/path/to/native-ghidra.zip" \
  --output "/tmp/ai-brain-native-build/ghidra/$TAG" \
  --target "$TAG"
```

빌드 아티팩트를 모은 뒤, 외장 드라이브에서 새 출력 경로를 지정해 앱·대응 Ghidra 런타임·공유 데이터를 조립합니다. 완전 release는 Windows x86_64, macOS 하나 이상, Linux 하나 이상과 각 앱에 대응하는 네이티브 Ghidra 런타임을 요구합니다. `--allow-partial`은 테스트 조립에만 사용합니다.

```sh
python tools/assemble_external_drive.py \
  --app windows-x86_64=/artifacts/windows-x86_64/AI_Brain \
  --app macos-arm64=/artifacts/macos-arm64/AI_Brain \
  --app linux-x86_64=/artifacts/linux-x86_64/AI_Brain \
  --ghidra windows-x86_64=/artifacts/windows-x86_64/ghidra-runtime \
  --ghidra macos-arm64=/artifacts/macos-arm64/ghidra-runtime \
  --ghidra linux-x86_64=/artifacts/linux-x86_64/ghidra-runtime \
  --shared-data "$SHARED_ROOT" \
  --output "/Volumes/AI_BRAIN/AI_Brain_Portable"

python tools/assemble_external_drive.py \
  --verify "/Volumes/AI_BRAIN/AI_Brain_Portable"
```

`--shared-data` 루트에는 검증된 `models/brain_model`과 공유할 데이터가 있어야 합니다. 조립기는 `state/`, `models/`, `vault/`, `data/`, `brain_knowledge/`, `brain_snapshots/`, `skills/`, `specimens/`, `config/`, `evaluation/`, `research/alternative_datasets/`의 숨김 항목을 포함해 복사합니다. 알려진 실패 LoRA 디렉터리 `models/brain_specialist/`는 제외하고, 모델은 pinned 계약으로 복사 후 다시 해시 검증합니다. 상대 심볼릭 링크는 원본 공유 루트 안에서 해석될 때만 보존하며 목적지 파일시스템이 링크를 보존하지 못하면 조립을 중단합니다. 최상위 `.git/`은 기본 제외이며 요청 시에만 `--include-git`으로 추가합니다.

출력 루트는 `apps/<tag>/AI_Brain/`, `runtime/ghidra/<tag>/`, `models/brain_model/`, 공유 상태·데이터 및 루트 launcher/manifest를 포함합니다. frozen 앱이 Python을 자체 포함하므로 이 조립 계약은 별도 `runtime/python/`을 요구하지 않습니다. 외장 루트 launcher는 OS에 맞는 앱 패키지의 `start_brain.sh` 또는 `start_brain.bat`을 호출해 PyInstaller 런타임 경로도 적용합니다. `--verify-shared-data`를 추가하면 조립 시점의 mutable state/vault/data 해시까지 비교하므로 이후 사용으로 데이터가 바뀐 뒤에는 실패하는 것이 정상입니다.

### 이 샌드박스에서의 확인 범위

이전 관련 회귀 묶음은 58 passed, 2 skipped였고, Windows `cmd.exe` 전용 테스트는 Linux 샌드박스에서 skip됐습니다. 이번 패키징·추론 준비 관련 선택 테스트는 **142 passed**입니다. 모델 스테이저가 아직 없는 출력 부모 디렉터리를 안전하게 처리하도록 보완하고 회귀 테스트도 추가했습니다. 변경 파일 Ruff `E,F,I`, Python 구문 검사, 두 패키징 CLI의 `--help`, `git diff --check`를 통과했습니다. 전체 pytest 3,173개는 실행하지 않았습니다.

이번 확인에서 저장소 ignore 대상인 `.cache/isolated_model/`의 Qwen3 snapshot을 찾았습니다. 1,503,300,328-byte weight와 설정·tokenizer·license 등 pinned contract의 **8개 SHA-256이 모두 일치**했습니다. `stage_brain_base_model.py`의 실제 스테이징과 frozen-app model manifest 검증은 `/dev/shm` 임시 경로에서 통과했고 임시 복사본은 삭제했습니다. 정식 `models/brain_model/`로 영구 스테이징하지 않았고, 모델 추론·PyInstaller 앱 빌드도 실행하지 않았습니다. 공개 모델 파일의 해시 검증은 private state 복사의 일관성이나 외부 전송 권한과는 별개입니다.

마지막 RAM 관측은 cgroup 총량 **3,997,061,120 B (3.723 GiB)**, 가용 **1,363,423,232 B (1.27 GiB)**였습니다. 이 모델의 앱 런타임 사전검사에는 가용 RAM **5.75 GiB**가 필요하므로 실제 로딩·응답 시험은 실행하지 않았습니다. `/`의 가용 저장공간은 **146,104,320 B (약 139 MiB)**이고 외장 드라이브는 마운트되지 않았습니다. 현재 `data_expansion.py` writer도 계속 실행 중이므로 private state의 일관된 snapshot/복사는 수행하거나 writer를 정지하지 않았습니다.

따라서 이 선택 테스트 통과는 **완성 패키지 검증이 아닙니다.** PyInstaller 앱과 standalone Ghidra runtime, Windows/macOS 네이티브 artifact, 실제 외장하드 조립, 외장 매체에서의 무설치 실행·기억 저장/복원은 여전히 미검증입니다. 이 작업환경에서 실기 동작이나 의미적 정답성을 주장하지 않습니다.

## Ghidra 패키지의 검증 경계

`package_ghidra_runtime.py`는 안전한 ZIP/TAR 추출 또는 로컬 추출 디렉터리 입력을 받아 불필요한 `Ghidra/Dev`를 제외하고 네이티브 decompiler, processor 데이터 및 독립 PyGhidra worker를 패키징합니다. 성공 산출물의 `GHIDRA_RUNTIME_MANIFEST.json`에는 target, 실행 파일, smoke receipt와 파일 해시가 들어갑니다. smoke는 호스트 Python/Java 환경변수와 PATH를 제거한 빌드 환경에서 실행되도록 설계됐지만, 아직 이 샌드박스에서 실제 OS별 산출물을 만들지 않았으므로 대상 PC 의존성·물리 매체 동작은 별도 검증 대상입니다.

macOS Gatekeeper, 네이티브 OS 라이브러리 호환성, 외장 파일시스템의 실행 비트·심볼릭 링크 지원, `noexec` mount, 실제 RAM 여유는 코드 manifest만으로 보증되지 않습니다. 최종 “이식 완료” 판정은 모든 대상 OS에서 외장 드라이브로 실행하고 모델 응답·Ghidra 분석·기억 저장/재시작 복원까지 확인한 뒤에만 내립니다.


## 무엇이 보존되는가

- **A**: 일반 코드·문서 및 초기 파일. 등급 A는 git 추적 여부를 증명하지 않습니다.
  manifest는 미추적 작업 파일도 포함합니다.
- **B**: `state/`의 누적 상태(JSON/JSONL/DB/WAL 포함), `models/`, `.cache/` 모델·분할
  파일·중첩 저장소, `runtime/`, `data/`, 평가 산출물, `research/alternative_datasets/`,
  `vendor/` 오프라인 휠, 중첩 `ai-brain/`, 생성 스킬, `vault/` 전체와 분석 샘플.
  재생성 가능하다고 입증하지 못한 파일은 보수적으로 보존합니다.
- **C**: 알려진 검색 캐시(`state/wiki_index.db`), 잠금 파일, Python 바이트코드와
  분석 캐시. 바이트코드·잠금 파일은 복사하지 않습니다. `.toolchain/`도 복사하지
  않으며 대상 PC에서 재구축해야 합니다.

도구의 `TIER_*` 상수가 기계 판독 가능한 등급 계약이며, 생성되는 JSON manifest가
해당 시점의 실제 파일 목록입니다. 새 모델과 런타임이 실제로 존재하는지도 목록에서
확인하세요. **빈 models 폴더가 있다는 것은 모델이 설치되었다는 뜻이 아닙니다.**

## 실행 모드와 잔여 한계

- 일반 소스 체크아웃은 호스트 Python 3.10+가 필요합니다. 무설치 대상용 릴리스는 위의 native PyInstaller onedir 앱을 사용합니다. 앱은 CPU PyTorch와 Transformers를 포함하고, 모델·사용자 상태는 외장 루트의 공유 경로에서 읽고 씁니다.
- 실행 모델은 고정된 `Qwen/Qwen3-0.6B` base checkpoint입니다. 모델 파일 계약과 실행 smoke는 identity·로딩·응답 유무를 확인하지만, 전문 모델 성능이나 의미적 정답성을 인증하지 않습니다. 실패한 LoRA adapter는 release에서 제외합니다.
- `tools/assemble_external_drive.py`는 사전 빌드·검증된 native app과 Ghidra runtime을 조립하는 도구입니다. 교차 빌드, Ghidra/Python 다운로드, OS 설치 매체 또는 bootable USB는 만들지 않습니다.
- 앱과 Ghidra는 대상 OS/아키텍처의 네이티브 산출물이 필요합니다. 외장 드라이브의 실행비트·심볼릭 링크·`noexec`, Windows/macOS 보안 정책과 호스트 RAM은 실제 장치에서 확인해야 합니다.
- 전체 보관본을 만드는 `brain_portability.py --ship`과 다중 OS 실행 패키지를 만드는 `assemble_external_drive.py`는 목적이 다릅니다. 하나가 다른 쪽을 대체하지 않습니다.

## 이전 GGUF/llama-server 설계 기록

저장소의 과거 평가 문서와 일부 학습 기록에는 GGUF, Ollama 또는 `llama-server`를 가정한 이전 실험 설명이 남아 있습니다. 해당 내용은 현재 frozen release 경로의 실행 계약이 아닙니다. 현재 릴리스는 pinned Transformers 모델을 AI Brain 프로세스 안에서 실행하며 별도 모델 서버를 요구하지 않습니다. 과거 결과는 이 새 경로의 실기·정확성 검증 증거로 간주하지 않습니다.

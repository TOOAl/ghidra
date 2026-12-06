# 외장하드 이식 절차

`git clone`은 코드만 가져옵니다. 학습 모델, 생성 스킬, 누적 상태, 원문 기억,
사용자가 보관한 실행 파일은 git에 없을 수 있으므로 **폴더 전체**를 옮겨야 합니다.

## 이동 전

1. 두뇌 서버·추론 서버·자동 학습 프로세스를 모두 종료합니다. 복사 중 파일 변경은
   지원하지 않습니다. DB의 WAL·journal도 함께 보존합니다.
2. 원본을 별도 보관하고 목적지의 여유 용량을 확인합니다. 권장 포맷은 exFAT 또는
   NTFS입니다. FAT32에는 4GB 이상의 모델을 담을 수 없습니다.
3. 검증합니다(두뇌 폴더에서):

   ```sh
   python tools/test_portability.py
   python tools/brain_portability.py
   ```

## 복사·대조·실행 확인

아직 존재하지 않는 목적지 폴더를 지정합니다. 공백이 있는 경로는 따옴표로 감쌉니다.

```sh
python tools/brain_portability.py --ship "E:/외장 두뇌/ai-brain"
```

원본에서 SHA-256·크기·실행비트·보존 등급을 확정한 뒤 복사하고 대상과 대조합니다.
마지막으로 대상 경로에서 오프라인 게이트 7개를 실행합니다. 실패하면 원본을
삭제하지 마세요. 기존 목적지는 덮어쓰지 않습니다. 심볼릭링크는 거부합니다.

별도로 만든 복사본도 **이동 전에 원본에서 만든** 목록과 대조할 수 있습니다:

```sh
python tools/brain_portability.py --manifest "../brain_manifest.json"
python tools/brain_portability.py --verify "E:/외장 두뇌/ai-brain" --manifest-file "../brain_manifest.json"
python tools/brain_portability.py --smoke "E:/외장 두뇌/ai-brain"
```

manifest는 개인정보·모델 내용 자체가 아닌 파일명과 해시를 포함합니다. 외부에
공개하지 마세요. 정상적으로 두뇌를 실행하면 상태가 바뀌므로 이전 스냅샷과의
불일치는 정상일 수 있습니다. 검사 후 쓰기 시작한 상태와 이동 직후 상태를 구분하세요.

## 무엇이 보존되는가

- **A**: 일반 코드·문서 및 초기 파일. 등급 A는 git 추적 여부를 증명하지 않습니다.
  manifest는 미추적 작업 파일도 포함합니다.
- **B**: `models/`, `runtime/`, 생성 스킬, 원문 기억, 분석 샘플, 누적 JSON·DB·WAL.
  재생성 가능하다고 입증하지 못한 파일은 보수적으로 보존합니다.
- **C**: 알려진 검색 캐시(`state/wiki_index.db`), Python 바이트코드.
  바이트코드는 복사하지 않습니다. `.toolchain/`도 복사하지 않습니다.

도구의 `TIER_*` 상수가 기계 판독 가능한 등급 계약이며, 생성되는 JSON manifest가
해당 시점의 실제 파일 목록입니다. 새 모델과 런타임이 실제로 존재하는지도 목록에서
확인하세요. **빈 models 폴더가 있다는 것은 모델이 설치되었다는 뜻이 아닙니다.**

## 새 PC에서의 한계와 준비

- 이 도구는 Python, 운영체제, CPU/GPU 호환성을 만들어주지 않습니다.
  목적지 PC에 적절한 Python과 해당 OS·아키텍처용 llama-server가 필요합니다.
- `.toolchain/jdkenv` 같은 Python 가상환경은 호스트 종속적이므로 이식하지 않습니다.
  Ghidra 배달 스크립트는 기본적으로 드라이브의 `.toolchain/`을 사용합니다.
  `BRAIN_TOOLCHAIN_DIR`로 변경할 수 있습니다. 다른 호스트에서는 캐시를 재구축해야
  하며, 필요한 배포본과 의존성이 없다면 네트워크가 필요합니다.
- Windows 배달 스크립트는 아직 시스템 TEMP를 사용합니다. 모든 보조 도구까지
  호스트에 흔적을 남기지 않는다는 보장은 **아직 없습니다**.
- POSIX 실행비트가 보존되지 않으면 `bash start_mac_linux.sh`처럼 인터프리터로
  실행하세요. llama-server 등 네이티브 바이너리는 별도 실행 권한·마운트 정책이
  필요합니다. `noexec` 매체에서는 동작하지 않을 수 있습니다.
- 현재 자동 검증은 Linux에서 한글·공백 경로 재배치, 권한 제거, 모델 없는 기동,
  파일 무결성을 확인합니다. Windows/macOS 실기, 실제 USB 매체, GPU 추론,
  실제 GGUF 응답 및 전체 Ghidra 기능을 보증하지 않습니다.
- 새 클론에는 학습된 모델이나 원래 드라이브의 누적 기억이 없습니다. 이 도구가
  없는 데이터를 복원하거나 dormant 기능을 활성 기능으로 바꾸지는 않습니다.

## 격리된 로컬 언어모델 연결 점검

`evaluation/LOCAL_MODEL_PILOT.md`의 protocol/manifest/runner를 사용한다. 모델·런타임·라이선스·의존 파일을 폴더 내부에 두고 해시를 검증한다. Git에서 제외된 `state/local_model_runs/` 영수증·원시 응답과 사용자 manifest도 폴더 복사 시 보존해야 한다.
로컬 추론 허가와 개인 외장하드 복사 허가는 별도 확인하며 제3자 IP 소유권 취득을 뜻하지 않는다. OS/아키텍처별 실행기·Python·의존성 준비와 목적지 실제 실행 확인이 필요하다. 도구는 API 키/외부 서비스나 설치된 기존 모델 서버에 의존하지 않지만 호스트 OS/Python 의존성은 남는다.

## 시작 정책 후속 변경

두 OS 래퍼는 run_brain.py를 공유하며 첫 GGUF 자동선택/llama-server 자동시작을 하지 않습니다. 엔진 별도 명시시작 및 state/runtime_profile.json 선택 필요. 설정이 없어도 기억 UI는 시작합니다. --check-runtime의 exit0은 요청후보 발견일 뿐 추론성공이 아닙니다. research/STARTUP_CONTRACT.md 참조.

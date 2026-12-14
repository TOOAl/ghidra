# AI Brain 외장 디스크: 안전하게 풀고 확인하기

이 안내서는 Windows, macOS, Linux에서 외장 디스크용 AI Brain 패키지를 확인하는 일반 절차입니다. 컴퓨터마다 드라이브 문자, 프로세서 종류, 보안 설정이 다를 수 있으므로 실제 화면을 확인하고 진행하세요.

## 무엇이 완성 패키지인가요?

완성 패키지에는 Windows·macOS·Linux용 네이티브 앱, 각 대상에 맞는 Ghidra 실행 파일, 고정된 Qwen3-0.6B 모델, 시작 파일, manifest와 이 안내서가 들어갑니다. 이는 운영체제를 부팅하는 USB가 아니라 이미 실행 중인 컴퓨터에서 사용하는 프로그램입니다.

`BUILD_KIT` ZIP은 앱을 빌드하는 소스 재료일 뿐, 외장 디스크에서 바로 실행하는 완성품이 아닙니다. 최종 다운로드 파일은 `AI_Brain_Portable_MULTI_OS.tar.gz`이며 같은 이름 뒤에 `.sha256`이 붙은 체크섬 파일이 함께 제공됩니다.

## 외장 디스크에 압축 풀기

먼저 최종 `.tar.gz` 파일과 대응하는 `.sha256` 파일을 받습니다. GitHub Actions의 다운로드 ZIP 안에 둘 다 들어 있으면 다운로드 ZIP만 새 임시 폴더에 풀어 최종 파일을 찾습니다. 개인 데이터가 포함된 폴더나 파일은 이 공개 빌드에 업로드하지 않습니다.

### Windows

1. 파일 탐색기에서 사용할 외장 드라이브를 확인합니다. 포맷을 요구하는 창이 나오면 취소하세요. 포맷은 기존 파일을 지울 수 있습니다.
2. PowerShell을 열고 최종 파일이 있는 폴더로 이동합니다. 다음 명령으로 SHA-256을 계산해 `.sha256` 파일 첫 번째 값과 비교하세요.

   ```powershell
   Get-FileHash .\AI_Brain_Portable_MULTI_OS.tar.gz -Algorithm SHA256
   ```

   한 글자라도 다르면 압축을 풀지 마세요.
3. 아래 명령에서 외장 디스크의 실제 드라이브 문자를 입력합니다. `AI_Brain_Portable` 폴더가 이미 있으면 덮어쓰지 말고 먼저 새 폴더 이름을 정하세요.

   ```powershell
   $driveLetter = Read-Host '외장 드라이브 문자 입력 (예: D)'
   $targetRoot = $driveLetter + ':\'
   if (-not (Test-Path $targetRoot)) { throw '외장 드라이브를 찾을 수 없습니다.' }
   if (Test-Path (Join-Path $targetRoot 'AI_Brain_Portable')) { throw '대상 폴더가 이미 있습니다. 덮어쓰지 마세요.' }
   tar -xzf .\AI_Brain_Portable_MULTI_OS.tar.gz -C $targetRoot
   ```

### macOS 또는 Linux

다운로드한 `.tar.gz` 파일의 SHA-256을 동봉된 `.sha256`과 비교하세요. 외장 디스크가 연결된 위치를 직접 확인하고, 그 안에 `AI_Brain_Portable` 폴더가 아직 없을 때만 압축을 풉니다.

```sh
sha256sum AI_Brain_Portable_MULTI_OS.tar.gz
# macOS에서 sha256sum이 없다면:
shasum -a 256 AI_Brain_Portable_MULTI_OS.tar.gz
# 아래 경로는 실제로 확인한 외장 디스크 위치로 바꾸세요.
tar -xzf AI_Brain_Portable_MULTI_OS.tar.gz -C "/path/to/external-drive"
```

압축을 푼 뒤 `AI_Brain_Portable/EXTERNAL_DRIVE_MANIFEST.json`, `apps`, `runtime`, `models`, `PORTABLE_BEGINNER_GUIDE.md`가 있는지 확인합니다. 누락된 항목이 있거나 manifest 검증이 실패하면 실행하지 마세요.

## 각 운영체제에서 별도로 시험하기

각 운영체제와 프로세서 조합을 실제 대상 컴퓨터에서 따로 확인해야 합니다. Windows 시험이 성공해도 macOS 또는 Linux 시험이 성공했다는 뜻은 아닙니다. manifest의 `app_targets`에 해당 컴퓨터와 맞는 대상이 있어야 합니다.

1. 해당 운영체제의 시작 파일을 실행합니다. Windows에서는 `start_windows.bat`, macOS/Linux에서는 터미널에서 `sh ./start_mac_linux.sh`를 실행합니다.
2. 개인 정보가 아닌 간단한 질문으로 앱이 시작되고 모델이 실제로 답하는지 확인합니다. “모델을 찾을 수 없음”, 런타임 fallback 또는 Ghidra 오류가 나오면 성공으로 보지 말고 멈춥니다.
3. 인터넷 연결을 끈 상태에서도 모델이 실행되는지 시험합니다. 이 확인은 오프라인 실행 여부만 보여 주며 답변의 정확성을 증명하지는 않습니다.
4. 기억 기능을 시험할 때는 비공개 정보 대신 안전한 테스트 문장을 사용합니다. 앱을 정상 종료하고 다시 열어 테스트 문장이 남는지 확인합니다.
5. 준비된 안전한 샘플 파일로 Ghidra 분석을 확인합니다. 출처를 모르는 실행 파일은 열지 마세요. 대상 runtime의 `GHIDRA_RUNTIME_MANIFEST.json`에서 smoke-test 결과도 확인합니다.
6. 운영체제의 안전한 제거 기능으로 외장 디스크를 분리했다가 다시 연결한 뒤 기본 검사를 반복합니다.

## 완료 기준

패키지 시험은 다음 항목을 모두 실제로 확인한 뒤에만 완료입니다.

- 최종 아카이브 SHA-256과 외장 폴더 manifest 검증이 통과함
- Windows, macOS, Linux 대상 컴퓨터 각각에서 맞는 네이티브 앱이 실행됨
- 인터넷을 끈 상태에서 공유 모델이 답하고 Ghidra가 준비된 샘플을 분석함
- 테스트 기억이 정상 종료·재시작 뒤에도 유지됨
- 외장 디스크를 안전하게 분리·재연결한 뒤에도 확인이 통과함

CI 빌드 성공이나 소스 파일 체크섬만으로는 실제 외장 디스크와 대상 컴퓨터 검증을 대신할 수 없습니다. 문제가 생기면 포맷하거나 기존 파일을 지우지 말고 오류 메시지를 보존하세요.

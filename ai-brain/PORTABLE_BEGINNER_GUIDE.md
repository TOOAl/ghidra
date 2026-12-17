# AI Brain 외장 디스크: 안전하게 풀고 확인하기

이 안내서는 Windows, macOS, Linux에서 AI Brain 외장 디스크 패키지를 확인하는 방법입니다. 이 USB/외장 디스크는 운영체제를 부팅하는 장치가 아니라, 이미 켜진 컴퓨터에서 실행하는 프로그램입니다.

## 어떤 패키지를 받아야 하나요?

GitHub Actions에서 받은 `AI_Brain_Portable_MULTI_OS_EXFAT.tar.gz`와 같은 이름 끝에 `.sha256`이 붙은 체크섬 파일을 사용합니다. `BUILD_KIT` ZIP은 빌드용 재료이며, 완성 패키지가 아닙니다.

새 exFAT 호환 패키지는 외장 디스크에 심볼릭 링크를 직접 만들지 않습니다. Windows 앱은 외장 디스크에서 바로 실행하고, macOS/Linux 앱과 Ghidra 파일은 압축된 보관 파일로 저장됩니다. macOS/Linux에서 처음 시작할 때 해당 컴퓨터의 로컬 캐시 폴더로 풀립니다. 모델과 공유 데이터는 외장 디스크에 남습니다.

## 먼저 확인하기

1. 사용할 외장 디스크의 드라이브 문자/이름이 맞는지 확인합니다. 드라이브 글자는 컴퓨터마다 다를 수 있습니다.
2. 새 패키지는 exFAT 외장 디스크를 지원합니다. 기존 자료가 있는 디스크는 포맷하지 마세요. 포맷하면 자료가 지워질 수 있습니다.
3. 압축을 풀 대상에는 20GB 이상의 여유 공간을 권장합니다. 공간이 부족하면 기존 파일을 직접 지우지 말고 다른 드라이브를 사용하거나 보호자에게 도움을 요청하세요.
4. 이미 `AI_Brain_Portable` 폴더가 있으면 덮어쓰지 마세요. 새 위치를 정하거나 먼저 도움을 요청하세요.

## 다운로드한 파일 확인하기

### Windows

PowerShell에서 다운로드한 파일이 있는 폴더로 이동한 다음 아래를 붙여 넣습니다. 경로를 바꿀 때는 실제 파일이 있는 폴더를 사용하세요.

```powershell
$archive = Join-Path (Get-Location) 'AI_Brain_Portable_MULTI_OS_EXFAT.tar.gz'
$sidecar = "$archive.sha256"
if (-not (Test-Path -LiteralPath $archive) -or -not (Test-Path -LiteralPath $sidecar)) {
    throw '완성 패키지나 체크섬 파일을 찾지 못했습니다. 여기서 멈추세요.'
}
$expected = ((Get-Content -LiteralPath $sidecar -Raw).Trim() -split '\s+')[0].ToLowerInvariant()
$actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $expected) {
    throw '체크섬이 다릅니다. 압축을 풀지 말고 도움을 요청하세요.'
}
'CHECKSUM OK'
```

계산이 끝날 때까지 기다립니다. 마지막에 `CHECKSUM OK`가 나와야 합니다.

### macOS 또는 Linux

```sh
sha256sum AI_Brain_Portable_MULTI_OS_EXFAT.tar.gz
# macOS에 sha256sum이 없으면:
shasum -a 256 AI_Brain_Portable_MULTI_OS_EXFAT.tar.gz
```

계산한 값이 `.sha256` 파일의 첫 번째 값과 정확히 같아야 합니다. 다르면 압축을 풀지 마세요.

## 외장 디스크에 압축 풀기

### Windows

1. 파일 탐색기에서 `AI_Brain_Portable_MULTI_OS_EXFAT.tar.gz`를 선택합니다. Windows가 파일 이름 끝의 `.gz`를 숨기면 화면에는 `.tar`로 보일 수 있습니다.
2. 위쪽의 **압축 풀기**를 누릅니다. 압축을 풀 위치로 실제 외장 디스크 안의 새 폴더를 지정합니다. 현재 예시의 드라이브 문자를 그대로 따라 하지 말고 자신의 드라이브를 확인하세요.
3. 압축이 끝나면 `AI_Brain_Portable` 폴더 안에 `EXTERNAL_DRIVE_MANIFEST.json`, `start_windows.bat`, `apps`, `runtime`, `models`, `native_payloads`가 있는지 확인합니다.
4. 새 패키지에서 심볼릭 링크 오류가 다시 나오면 **건너뛰기**를 누르지 마세요. 작업을 취소하고 어떤 파일을 받은 것인지 확인하도록 도움을 요청하세요.

PowerShell에서 `tar.exe`가 없다고 나오면 그 명령을 반복하지 마세요. 파일 탐색기의 **압축 풀기**를 사용하면 됩니다.

### macOS 또는 Linux

외장 디스크의 실제 연결 위치를 확인하고 그 안에 `AI_Brain_Portable` 폴더가 아직 없는지 확인한 뒤 실행합니다.

```sh
tar -xzf AI_Brain_Portable_MULTI_OS_EXFAT.tar.gz -C "/실제로-확인한/외장-디스크-경로"
```

## 각 운영체제에서 실행하기

운영체제와 프로세서가 맞는 컴퓨터에서 각각 확인해야 합니다. Windows에서 성공해도 macOS나 Linux에서 성공했다는 뜻은 아닙니다.

- **Windows:** `AI_Brain_Portable` 폴더의 `start_windows.bat`를 더블클릭합니다. Windows 앱은 외장 디스크에서 실행되고, 서버가 준비되면 같은 컴퓨터의 웹브라우저가 자동으로 열립니다. 검은 실행 창은 앱을 쓰는 동안 닫지 마세요. 브라우저가 자동으로 열리지 않으면 같은 컴퓨터에서 `http://127.0.0.1:8765`를 직접 열어 보세요.
- **macOS/Linux:** 외장 디스크의 `AI_Brain_Portable` 폴더에서 터미널을 열고 `sh ./start_mac_linux.sh`를 실행합니다. 처음 시작할 때 해당 운영체제용 앱과 Ghidra 파일을 컴퓨터의 로컬 캐시로 풀기 때문에, 컴퓨터에도 충분한 여유 공간이 필요합니다. 모델과 공유 데이터는 계속 외장 디스크를 사용합니다.

처음에는 개인정보가 없는 간단한 질문으로 앱을 확인하세요. 심볼릭 링크, 체크섬, 모델 또는 Ghidra 오류가 나오면 멈추고 오류 화면을 보존하세요. 보안 기능을 끄거나 포맷하거나, 모르는 파일을 실행하지 마세요.

정확한 답변 품질은 시작에 성공했다고 증명되는 것이 아닙니다. CI에서 패키지를 만들고 검사한 결과도 실제 외장 디스크나 사용자 컴퓨터에서 실행한 물리 테스트를 대신하지 않습니다.

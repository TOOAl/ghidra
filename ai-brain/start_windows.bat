@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

:: Shared data and toolchain roots; preserve explicit user configuration.
if not defined AI_BRAIN_DATA_ROOT set "AI_BRAIN_DATA_ROOT=%~dp0"
if not defined BRAIN_TOOLCHAIN_DIR set "BRAIN_TOOLCHAIN_DIR=%AI_BRAIN_DATA_ROOT%\runtime\ghidra\windows-x86_64"

:: Reuse the drive-local Ghidra helper venv for diagnostics, but do not force it as the brain runtime.
set "GHIDRA_HELPER_PY=%GHIDRA_PYTHON%"
if not defined GHIDRA_HELPER_PY (
    if defined BRAIN_TOOLCHAIN_DIR (
        set "GHIDRA_HELPER_PY=%BRAIN_TOOLCHAIN_DIR%\jdkenv\Scripts\python.exe"
    ) else (
        set "GHIDRA_HELPER_PY=%~dp0.toolchain\jdkenv\Scripts\python.exe"
    )
)
set "GHIDRA_WORKER=%BRAIN_TOOLCHAIN_DIR%\worker\ghidra_facts_pyghidra.exe"
if exist "%GHIDRA_WORKER%" (
    echo [AI Brain] Offline Ghidra worker: %GHIDRA_WORKER%
) else if exist "%GHIDRA_HELPER_PY%" (
    echo [AI Brain] Ghidra helper Python: %GHIDRA_HELPER_PY%
) else (
    echo [AI Brain] Optional Ghidra setup: tools\fetch_ghidra_dist.bat
)

:: Prefer the OS-specific frozen app. It needs no host Python installation.
set "OFFLINE_APP_DIR=%~dp0apps\windows-x86_64\AI_Brain"
set "OFFLINE_APP=%OFFLINE_APP_DIR%\AI_Brain.exe"
if exist "%OFFLINE_APP%" (
    if not exist "%OFFLINE_APP_DIR%\start_brain.bat" (
        echo [AI Brain] The native app's platform launcher is missing.
        exit /b 2
    )
    goto :run_frozen_app
)
if exist "%OFFLINE_APP_DIR%\." (
    echo [AI Brain] The native app package exists but its executable is missing.
    exit /b 2
)

:source_runtime
:: Prefer a self-contained runtime staged beside the brain.
set "PY_EXE="
set "PY_ARGS="
set "PYTHON_RUNTIME=%AI_BRAIN_DATA_ROOT%\runtime\python\windows-x86_64"
set "BUNDLED_PY_HOME=%PYTHON_RUNTIME%"
set "BUNDLED_PY=%PYTHON_RUNTIME%\python.exe"
if not exist "%BUNDLED_PY%" set "BUNDLED_PY=%PYTHON_RUNTIME%\bin\python.exe"
if not exist "%BUNDLED_PY%" (
    set "BUNDLED_PY=%~dp0runtime\python\python.exe"
    set "BUNDLED_PY_HOME=%~dp0runtime\python"
)
set "ORIGINAL_PYTHONHOME=%PYTHONHOME%"
set "ORIGINAL_PYTHONPATH=%PYTHONPATH%"
if exist "%BUNDLED_PY%" (
    set "PYTHONHOME=%BUNDLED_PY_HOME%"
    set "PYTHONPATH="
    "%BUNDLED_PY%" -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>&1
    if errorlevel 1 (
        set "PYTHONHOME=%ORIGINAL_PYTHONHOME%"
        set "PYTHONPATH=%ORIGINAL_PYTHONPATH%"
    ) else (
        set "PY_EXE=%BUNDLED_PY%"
    )
)

:: Fall back to a supported Python launcher or executable already on the host.
if not defined PY_EXE (
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3 -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>&1
        if not errorlevel 1 (
            set "PY_EXE=py"
            set "PY_ARGS=-3"
        )
    )
)

if not defined PY_EXE (
    where python3 >nul 2>&1
    if not errorlevel 1 (
        python3 -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>&1
        if not errorlevel 1 set "PY_EXE=python3"
    )
)

if not defined PY_EXE (
    where python >nul 2>&1
    if not errorlevel 1 (
        python -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>&1
        if not errorlevel 1 set "PY_EXE=python"
    )
)

:: Prefer a prepared venv for this OS/architecture when it still runs on this PC.
set "BRAIN_ARCH=%PROCESSOR_ARCHITECTURE%"
if defined PROCESSOR_ARCHITEW6432 set "BRAIN_ARCH=%PROCESSOR_ARCHITEW6432%"
for /d %%D in ("%~dp0runtime\venvs\windows-%BRAIN_ARCH%-py*") do call :try_cpu_environment "%%~fD"

if not defined PY_EXE (
    echo [Error] Python 3.10 or newer was not found.
    echo         Stage runtime\python or provide Python on PATH before going offline.
    exit /b 2
)

echo [AI Brain] Starting the portable brain...
echo [AI Brain] Interpreter: %PY_EXE% %PY_ARGS%
echo [AI Brain] Root:        %~dp0
echo [AI Brain] UI:          http://127.0.0.1:8765
echo [AI Brain] Model mode:  bundled CPU model if RAM preflight passes; otherwise memory

call :start_browser_monitor

echo.
if defined PY_ARGS (
    "%PY_EXE%" %PY_ARGS% "%~dp0run_brain.py" --host 127.0.0.1 --port 8765 %*
) else (
    "%PY_EXE%" "%~dp0run_brain.py" --host 127.0.0.1 --port 8765 %*
)
exit /b %errorlevel%

:run_frozen_app
if not exist "%AI_BRAIN_DATA_ROOT%\runtime\tmp\." (
    mkdir "%AI_BRAIN_DATA_ROOT%\runtime\tmp" >nul 2>&1
    if errorlevel 1 (
        echo [AI Brain] Cannot create the drive-local runtime temp directory.
        exit /b 2
    )
)
set "TEMP=%AI_BRAIN_DATA_ROOT%\runtime\tmp"
set "TMP=%TEMP%"
set "JAVA_HOME="
set "JDK_HOME="
set "JRE_HOME="
set "JDK_JAVA_OPTIONS="
set "JAVA_TOOL_OPTIONS="
set "_JAVA_OPTIONS="
set "JAVA_OPTS="
set "JAVA_OPTIONS="
set "CLASSPATH="
set "GHIDRA_HOME="
set "GHIDRA_INSTALL_DIR="
set "GHIDRA_JAVA_HOME="
set "GHIDRA_PYTHON="
set "GHIDRA_WORKER="
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONEXECUTABLE="
set "PYTHONUSERBASE="
set "PYTHONSTARTUP="
set "VIRTUAL_ENV="
set "CONDA_PREFIX="
echo [AI Brain] Starting bundled Windows x64 app from the external drive...
call :start_browser_monitor
call "%OFFLINE_APP_DIR%\start_brain.bat" %*
exit /b %errorlevel%

:try_cpu_environment
if defined CPU_ENV_FOUND exit /b 0
if not exist "%~1\Scripts\python.exe" exit /b 0
"%~1\Scripts\python.exe" -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 exit /b 0
set "PY_EXE=%~1\Scripts\python.exe"
set "PY_ARGS="
if "%PYTHONHOME%"=="%BUNDLED_PY_HOME%" set "PYTHONHOME="
set "CPU_ENV_FOUND=1"
exit /b 0

:start_browser_monitor
:: Wait for the local UI API before opening it; works for frozen and Python starts.
:: Set AI_BRAIN_DISABLE_AUTO_BROWSER=1 to suppress automatic browser launch.
if /I "%AI_BRAIN_DISABLE_AUTO_BROWSER%"=="1" exit /b 0
start "" /b powershell.exe -NoLogo -NoProfile -NonInteractive -Command "$health = 'http://127.0.0.1:8765/api/evo/heartbeat'; $url = 'http://127.0.0.1:8765/'; $deadline = [DateTime]::UtcNow.AddMinutes(5); while ([DateTime]::UtcNow -lt $deadline) { try { $ready = Invoke-RestMethod -Uri $health -TimeoutSec 2; if ($null -ne $ready -and $null -ne $ready.pool_size -and $null -ne $ready.stop_requested) { Start-Process $url; exit 0 } } catch { }; Start-Sleep -Milliseconds 500 }; exit 1" >nul 2>&1
exit /b 0

@echo off
chcp 65001 >nul
setlocal

set "PREPARE_CPU=0"
set "ALLOW_NETWORK=0"
:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--prepare-cpu" set "PREPARE_CPU=1"
if /I "%~1"=="--allow-network" set "ALLOW_NETWORK=1"
if /I "%~1"=="--help" goto help
if /I not "%~1"=="--prepare-cpu" if /I not "%~1"=="--allow-network" (
    echo [Error] Unknown option: %~1
    exit /b 2
)
shift
goto parse_args

:help
echo Usage: setup_portable.bat [--prepare-cpu] [--allow-network]
echo   --prepare-cpu   create an isolated optional NumPy/PyTorch CPU environment
echo   --allow-network permit package-index access; otherwise use local wheelhouse
exit /b 0

:args_done
if "%ALLOW_NETWORK%"=="1" if not "%PREPARE_CPU%"=="1" (
    echo [Error] --allow-network requires --prepare-cpu.
    exit /b 2
)

cd /d "%~dp0"

:: Create only expected working directories; do not overwrite existing state.
for %%D in (state models runtime vault skills specimens brain_knowledge brain_snapshots) do (
    if not exist "%~dp0%%D" mkdir "%~dp0%%D"
)

echo ================================================================
echo   AI Brain Portable Setup (Windows)
echo ================================================================
echo.
echo [1/2] Checking for Python 3.10 or newer...
set "PY_EXE="
set "PY_ARGS="
set "BUNDLED_PY=%~dp0runtime\python\python.exe"
if exist "%BUNDLED_PY%" (
    "%BUNDLED_PY%" -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>&1
    if not errorlevel 1 set "PY_EXE=%BUNDLED_PY%"
)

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

if not defined PY_EXE (
    echo [Error] Python 3.10 or newer was not found.
    echo         Stage runtime\python or provide Python on PATH before going offline.
    exit /b 2
)

if "%PREPARE_CPU%"=="1" (
    echo [CPU] Preparing isolated dependencies. This optional stack requires Python 3.11-3.15.
    if "%ALLOW_NETWORK%"=="1" (
        if defined PY_ARGS (
            "%PY_EXE%" %PY_ARGS% "%~dp0brain_engine\cpu_dependencies.py" --root "%~dp0" --install --allow-network
        ) else (
            "%PY_EXE%" "%~dp0brain_engine\cpu_dependencies.py" --root "%~dp0" --install --allow-network
        )
    ) else (
        if defined PY_ARGS (
            "%PY_EXE%" %PY_ARGS% "%~dp0brain_engine\cpu_dependencies.py" --root "%~dp0" --install
        ) else (
            "%PY_EXE%" "%~dp0brain_engine\cpu_dependencies.py" --root "%~dp0" --install
        )
    )
    if errorlevel 1 exit /b 2
)

echo.
echo [2/2] Setup checks complete.
echo      The memory UI uses Python's standard library.
echo      Optional CPU Python dependencies can be prepared with:
echo        setup_portable.bat --prepare-cpu
echo      For explicit package-index access add --allow-network.
echo      Offline wheels belong in runtime\wheelhouse\cpu.
echo      Local GGUF inference also needs runtime\llama-server.exe and models\*.gguf.
echo      Setup never downloads a native runtime or model.
echo.
echo Run start_brain.bat to start the loopback UI.
echo ================================================================

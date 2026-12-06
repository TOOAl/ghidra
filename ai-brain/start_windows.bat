@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

:: Storage preference only; this does not isolate an external Ollama service.
set "OLLAMA_MODELS=%~dp0models"
:: Native engines require explicit startup; never select the first GGUF.
:: Requests require state/runtime_profile.json. Forward options to the shared entry.
python "%~dp0run_brain.py" %*
exit /b %errorlevel%

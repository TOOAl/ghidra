@echo off
setlocal
call "%~dp0start_windows.bat" %*
exit /b %errorlevel%

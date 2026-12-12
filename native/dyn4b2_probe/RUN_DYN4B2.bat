@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" %*
echo.
echo Reports are saved under %LOCALAPPDATA%\AI-Girlfriend-DYN4B2\reports.
pause
endlocal

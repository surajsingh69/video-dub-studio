@echo off
cd /d "%~dp0"
title Video Language Dubbing Studio (Port 8001 - D: Drive)

set "TEMP=%~dp0temp"
set "TMP=%~dp0temp"
set "TMPDIR=%~dp0temp"
set "HF_HOME=%~dp0cache\huggingface"
set "TORCH_HOME=%~dp0cache\torch"

if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if not exist "%TORCH_HOME%" mkdir "%TORCH_HOME%"

set "PY=python"
if exist "C:\Users\ACER\AppData\Local\Programs\Python\Python314\python.exe" (
    set "PY=C:\Users\ACER\AppData\Local\Programs\Python\Python314\python.exe"
)

echo ============================================================
echo   Starting Video Dubbing Studio (D: Drive)
echo   URL: http://127.0.0.1:8001
echo ============================================================
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8001"
"%PY%" "%~dp0app.py"
if errorlevel 1 (
    echo.
    echo [ERROR] Server exited with an error. Check the message above.
)
pause

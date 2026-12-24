@echo off
cd /d "%~dp0"
title Video Dubbing Studio - 1-Click Kaggle Deploy

set "TEMP=%~dp0temp"
set "TMP=%~dp0temp"
set "TMPDIR=%~dp0temp"
if not exist "%TEMP%" mkdir "%TEMP%"

set "PY=python"
if exist "C:\Users\ACER\AppData\Local\Programs\Python\Python314\python.exe" (
    set "PY=C:\Users\ACER\AppData\Local\Programs\Python\Python314\python.exe"
)

echo ============================================================
echo   1-Click Deploy & Launch on Kaggle (Private, 30GB RAM)
echo ============================================================
"%PY%" "%~dp0deploy_kaggle.py" %*
echo.
pause

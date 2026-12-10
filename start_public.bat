@echo off
cd /d "%~dp0"
title Video Dubbing Studio + Public Tunnel (D: Drive)

set "TEMP=%~dp0temp"
set "TMP=%~dp0temp"
set "TMPDIR=%~dp0temp"
if not exist "%TEMP%" mkdir "%TEMP%"

echo 1. Starting Video Dubbing Studio on http://127.0.0.1:8001 ...
start "Dubbing Studio Server" /D "%~dp0" cmd /k start.bat

echo 2. Waiting 3 seconds for server...
timeout /t 3 /nobreak >nul

echo 3. Opening Public Cloudflare Quick Tunnel...
start "Dubbing Studio Public URL" /D "%~dp0" cmd /k "d:\faceless\movies\clipper\bin\cloudflared.exe" tunnel --url http://127.0.0.1:8001 --protocol http2

echo.
echo Look in the 'Dubbing Studio Public URL' window for your https://*.trycloudflare.com link!
pause

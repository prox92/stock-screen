@echo off
chcp 65001 > nul
title Stock-Screen 텔레그램 봇 재시작

echo [1/2] 기존 stock-screen 텔레그램 봇 종료 중...
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='pythonw.exe' AND CommandLine LIKE '%stock-screen%telegram_bot.py%'\" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"

timeout /t 2 /nobreak > nul

echo [2/2] 새 코드로 텔레그램 봇 백그라운드 실행 중...
wscript.exe "c:\Users\prox9\OneDrive\문서\stock-screen\run_bot_hidden.vbs"

echo.
echo 재시작 완료! (잠시 후 텔레그램에서 테스트해 보세요.)
timeout /t 2 /nobreak > nul
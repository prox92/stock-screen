@echo off
chcp 65001 > nul
title Stock-Screen AI 대시보드

REM 1. 프로젝트 폴더로 이동
cd /d "c:\Users\prox9\OneDrive\문서\stock-screen"

REM 2. 가상환경(streamlit.exe) 존재 여부 확인
if not exist ".\.venv\Scripts\streamlit.exe" (
    echo [오류] .venv 가상환경 또는 streamlit.exe를 찾을 수 없습니다.
    echo 경로를 확인해 주세요: %cd%\.venv\Scripts\streamlit.exe
    pause
    exit /b 1
)

REM 3. PowerShell 보안 정책 우회: Activate.ps1 없이 .venv 내부의 streamlit.exe 직접 실행
echo Stock-Screen 대시보드를 시작합니다...
echo (종료하려면 이 창을 닫거나 Ctrl + C를 누르세요.)
echo.
".\.venv\Scripts\streamlit.exe" run app.py

REM 4. 종료 또는 오류 발생 시 창이 바로 닫히지 않도록 대기
pause

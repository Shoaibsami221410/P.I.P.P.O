@echo off
title Pippo Web UI
cd /d "%~dp0"
echo ========================================================
echo               STARTING PIPPO WEB INTERFACE
echo ========================================================
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" main.py --web
) else (
    python main.py --web
)
pause

@echo off
title VIGIL Backend Server
echo ==============================================
echo       STARTING VIGIL BACKEND SERVER
echo ==============================================
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" (
    echo Using virtual environment Python...
    venv\Scripts\python.exe backend\app.py
) else (
    echo Using system Python...
    python backend\app.py
)
pause


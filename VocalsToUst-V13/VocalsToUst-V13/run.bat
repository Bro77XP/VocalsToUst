@echo off
REM Runs the generator with the Python environment set up for this PC.
REM Usage:  run.bat --audio vocals.mp3 --language en
REM Falls back to .\venv (created by setup.bat) if the shared one is missing.
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\vocalstoust\Scripts\python.exe"
if not exist "%PY%" set "PY=venv\Scripts\python.exe"
if not exist "%PY%" (
    echo No Python environment found. Run setup.bat first.
    exit /b 1
)
set PYTHONIOENCODING=utf-8
"%PY%" diffsingerGenbasedoffvocals.py %*

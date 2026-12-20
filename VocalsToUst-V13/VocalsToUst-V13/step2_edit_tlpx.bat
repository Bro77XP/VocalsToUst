@echo off
REM ============================================================================
REM  Step 2 (TuneLab Q): open a cover's .tlpx in TuneLab Q to change it by hand.
REM
REM  Double-click it and pick the cover by number, or drop the cover's folder
REM  (or any file in it) on it. Change notes, lyrics or pitch in TuneLab Q and
REM  save with Ctrl+S. Then export there and run step5_mix.bat - or run
REM  step4_render.bat, which opens it, waits for the export and mixes.
REM  TuneLab Q holds one project at a time: save the open one first if you
REM  changed it.
REM
REM  Want the .ust / .ustx to match as well? Run step3_apply_edits.bat after saving.
REM ============================================================================
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\vocalstoust\Scripts\python.exe"
if not exist "%PY%" set "PY=venv\Scripts\python.exe"
if not exist "%PY%" (
    echo No Python environment found. Run setup.bat first.
    pause
    exit /b 1
)
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
"%PY%" "%~dp0cover_steps.py" edit tlpx %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

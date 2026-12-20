@echo off
REM ============================================================================
REM  Step 2 (OpenUTAU): open a cover's .ustx in OpenUTAU to change it by hand.
REM
REM  Double-click it and pick the cover (and the voice, if it has second voices),
REM  or drop the cover's folder / the .ustx on it. Change notes, lyrics or pitch
REM  and save with Ctrl+S. Then:
REM    - render in TuneLab Q:  step3_apply_edits.bat, then step4_render.bat
REM    - render in OpenUTAU:   File > Export Audio > Export Wav Files, then step5_mix.bat
REM
REM      step2_edit_ustx.bat "covers\Artist - Song" --vocal backing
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
"%PY%" "%~dp0cover_steps.py" edit ustx %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

@echo off
REM ============================================================================
REM  Step 4: render the cover and mix it.
REM
REM  Copies any changes made in the .ust / .ustx into the project first (step 3),
REM  opens the project in its editor (TuneLab Q or OpenUTAU, as chosen in step 1),
REM  and waits. Wait until the whole song is rendered, press Export there, and
REM  the export is checked for unrendered parts and mixed into
REM  covers\<Artist - Song>\<name> (cover).mp3.
REM
REM      step4_render.bat "covers\Artist - Song"
REM      step4_render.bat "covers\Artist - Song" --app openutau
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
"%PY%" "%~dp0cover_steps.py" render %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

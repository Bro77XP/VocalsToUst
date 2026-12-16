@echo off
REM ============================================================================
REM  Turn second voices (vocal layers) OFF - one vocal track only.
REM
REM  Double-click it: new covers are made with the main vocal only from now on
REM  (saved in layers.txt), and you can pick a cover made earlier to turn its
REM  second voices off too: their tracks are muted and left out of the export
REM  and the mix, but kept in the project - layers_on.bat brings them back.
REM  Or drop a cover's folder on it to switch just that cover.
REM
REM      layers_off.bat                         (new covers, and pick one to switch)
REM      layers_off.bat "covers\Artist - Song"  (just this cover)
REM  The opposite: layers_on.bat. Once only: make_cover.bat --layers off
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
"%PY%" "%~dp0cover_steps.py" layers off %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

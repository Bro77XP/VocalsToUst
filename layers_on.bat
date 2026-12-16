@echo off
REM ============================================================================
REM  Turn second voices (vocal layers) ON.
REM
REM  Second voices: harmonies, humming, ad-libs or talking under the singing get
REM  vocal tracks of their own (Backing vocal, Extra lead) in the TuneLab Q project.
REM
REM  Double-click it: new covers get second voices from now on (saved in
REM  layers.txt), and you can pick a cover made earlier to turn them on there
REM  too - a cover made without them gets them made (a few minutes).
REM  Or drop a cover's folder on it to switch just that cover.
REM
REM      layers_on.bat                         (new covers, and pick one to switch)
REM      layers_on.bat "covers\Artist - Song"  (just this cover)
REM  The opposite: layers_off.bat. Once only: make_cover.bat --layers on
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
"%PY%" "%~dp0cover_steps.py" layers on %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

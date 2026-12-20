@echo off
REM ============================================================================
REM  Render, export and mix the covers that are not mixed yet, one after another.
REM
REM  Each project opens in its editor (TuneLab Q or OpenUTAU). Wait until the whole
REM  song is rendered, press Export, and the export is mixed into
REM  covers\<Artist - Song>\<name> (cover).mp3 - then the next one opens.
REM  Ctrl+C skips a cover. TuneLab Q holds one project at a time: save anything
REM  you changed there before the next one opens.
REM
REM      render_covers.bat                          (all covers not mixed yet)
REM      render_covers.bat "covers\Artist - Song"   (just this one, even if mixed)
REM      render_covers.bat --list                   (which covers are mixed)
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
"%PY%" "%~dp0render_covers.py" %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

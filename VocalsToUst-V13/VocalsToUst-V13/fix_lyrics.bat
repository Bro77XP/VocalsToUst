@echo off
REM ============================================================================
REM  Give a cover you already made the right lyrics.
REM
REM  Double-click it and pick the cover by number, or drop its folder on it /
REM  run  fix_lyrics.bat "covers\Artist - Song". lyrics.txt opens in Notepad:
REM  paste the song's lyrics (one sung line per line), save and close Notepad.
REM  The notes are made again from the downloaded audio (no download), the
REM  project opens in the editor, and after you press Export it is mixed again.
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
set "COVER=%~1"
if "%COVER%"=="" set "COVER=ask"
"%PY%" "%~dp0make_cover.py" --redo "%COVER%" --paste-lyrics --yes
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

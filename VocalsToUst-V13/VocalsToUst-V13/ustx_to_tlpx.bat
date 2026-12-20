@echo off
REM ============================================================================
REM  Convert an OpenUTAU project (.ustx) into a TuneLab Q project (.tlpx).
REM
REM  Drop one or more .ustx files on this, or double-click it and drag the file
REM  into the window. The .tlpx is written next to it with the same name (one
REM  that is there already is copied to backup\ first). Every track comes along:
REM  notes, lyrics, drawn pitch, volume, pan, mute, the instrumental and the
REM  reference vocal.
REM
REM      ustx_to_tlpx.bat "covers\Artist - Song\Artist - Song.ustx"
REM      ustx_to_tlpx.bat SONG.ustx --out OTHER.tlpx
REM      tlpx_to_ustx.bat SONG.tlpx --singer NAME      (one OpenUTAU singer for all)
REM      ustx_to_tlpx.bat SONG.ustx --voice NAME       (one TuneLab Q voice for all)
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
"%PY%" "%~dp0project_convert.py" --to tlpx %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

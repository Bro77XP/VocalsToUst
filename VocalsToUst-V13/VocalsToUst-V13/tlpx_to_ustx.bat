@echo off
REM ============================================================================
REM  Convert a TuneLab Q project (.tlpx) into an OpenUTAU project (.ustx).
REM
REM  Drop one or more .tlpx files on this, or double-click it and drag the file
REM  into the window. The .ustx is written next to it with the same name (one
REM  that is there already is copied to backup\ first). Every track comes along:
REM  notes, lyrics, drawn pitch, volume, pan, mute, the instrumental and the
REM  reference vocal.
REM
REM      tlpx_to_ustx.bat "covers\Artist - Song\Artist - Song.tlpx"
REM      tlpx_to_ustx.bat SONG.tlpx --out OTHER.ustx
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
"%PY%" "%~dp0project_convert.py" --to ustx %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

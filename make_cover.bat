@echo off
REM ============================================================================
REM  Make a DiffSinger cover of a song.
REM
REM  Double-click it and answer the questions:
REM      Song name / Artist            (it searches YouTube for the song, the
REM                                     vocals-only version and the instrumental)
REM  or leave the song name empty and paste links (or file paths) for
REM      the full song, the vocals only, the instrumental.
REM
REM  Or give everything on the command line:
REM      make_cover.bat --title "Song" --artist "Artist"
REM      make_cover.bat --song LINK --vocals LINK --instrumental LINK
REM      make_cover.bat --title "Song" --artist "Artist" --app tunelab
REM      make_cover.bat --finish "covers\Artist - Song"      (mix after exporting)
REM
REM  The project opens in OpenUTAU or TuneLab Q; press Export there and the
REM  script mixes the result with the instrumental.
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
"%PY%" "%~dp0make_cover.py" %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

@echo off
REM ============================================================================
REM  Step 1 of 5: make a song's project files - and stop there.
REM
REM  Same questions as make_cover.bat (song name + artist, or links/files). It
REM  downloads, separates the vocals, finds the lyrics and makes the notes into
REM  covers\<Artist - Song>\:
REM      <name>.ust     the notes as plain text (UTAU format)
REM      <name>.ustx    the OpenUTAU project
REM      <name>.tlpx    the TuneLab Q project (with the second voices, if any)
REM  Nothing is opened or mixed. Next:
REM      step2_edit_tlpx.bat / step2_edit_ustx.bat / step2_edit_ust.bat  (change notes)
REM      step4_render.bat                                     (render and mix)
REM
REM      step1_make_project.bat --title "Song" --artist "Artist"
REM      step1_make_project.bat --song LINK --app tunelab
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
"%PY%" "%~dp0make_cover.py" --no-wait %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

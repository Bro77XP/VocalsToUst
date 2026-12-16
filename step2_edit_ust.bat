@echo off
REM ============================================================================
REM  Step 2 (text): open a cover's .ust in Notepad to change the notes by hand.
REM
REM  Double-click it and pick the cover (and the voice, if it has second voices),
REM  or drop the cover's folder / the .ust on it. Each note is a block such as
REM      [#0012]
REM      Length=480        (480 = one beat)
REM      Lyric=hello       (R = a rest)
REM      NoteNum=60        (60 = middle C, 61 = a semitone higher)
REM  Save and close Notepad: the changes are copied into the .ustx and the
REM  TuneLab Q project right away (step 3 done for you). Then step4_render.bat.
REM
REM      step2_edit_ust.bat "covers\Artist - Song" --vocal main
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
"%PY%" "%~dp0cover_steps.py" edit ust %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

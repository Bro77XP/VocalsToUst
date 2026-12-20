@echo off
REM ============================================================================
REM  Step 3: copy the changes you made into the other project files.
REM
REM  For each voice of a cover (main vocal, backing vocal, extra lead) the file
REM  saved last - the .ust, the .ustx or the .tlpx - is compared with the other
REM  two, and what you changed (notes, lengths, lyrics, drawn pitch) is copied
REM  over. Unchanged notes keep everything they had; a moved note's pitch curve
REM  moves with it. The old files go to the cover's backup\ folder first.
REM
REM  Double-click it and pick the cover, or drop the cover's folder - or the one
REM  file to copy from - on it.
REM
REM      step3_apply_edits.bat "covers\Artist - Song"
REM      step3_apply_edits.bat "covers\Artist - Song\Artist - Song.ustx"
REM      step3_apply_edits.bat "covers\Artist - Song" --from ust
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
"%PY%" "%~dp0cover_steps.py" apply %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

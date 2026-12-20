@echo off
REM ============================================================================
REM  Step 5: mix the exported vocals with the instrumental - right away.
REM
REM  Takes the newest export in the cover's Export\ folder (every vocal track of
REM  it), checks it for parts the editor had not rendered, and mixes it into
REM  covers\<Artist - Song>\<name> (cover).wav and .mp3. Double-click it and pick
REM  the cover, or drop the cover's folder on it. Next to the mix come its two
REM  halves on their own: <name> (cover vocals) and <name> (cover instrumental).
REM
REM      step5_mix.bat "covers\Artist - Song"
REM      step5_mix.bat "covers\Artist - Song" "D:\renders\my vocal.wav"   (mix this file)
REM      step5_mix.bat "covers\Artist - Song" --vocal-gain 2 --reverb -12  (louder, wetter)
REM      step5_mix.bat "covers\Artist - Song" --no-ride --no-timing        (as exported)
REM
REM  Any two files, no cover folder needed (all mix_cover.py options work):
REM      step5_mix.bat --vocal vocal.wav --backing instrumental.wav --out mix.wav --mp3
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
"%PY%" "%~dp0cover_steps.py" mix %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

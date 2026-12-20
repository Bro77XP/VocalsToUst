@echo off
REM ============================================================================
REM  Make a copy of a TuneLab Q project (.tlpx) that is safe to give away.
REM
REM  A project holds the folder it exports to with its full path, and that names
REM  folders of this PC - your user name among them ("C:\Users\<name>\..."). A
REM  project TuneLab Q saved itself always has it. Drop one or more .tlpx files on
REM  this, or double-click it and drag the file into the window:
REM  "<name> (to share).tlpx" is written next to each, without the export folder
REM  and without the folders of its audio files. Your own project is not changed.
REM
REM      share_tlpx.bat "covers\Artist - Song\Artist - Song.tlpx"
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
if "%~1"=="" (
    set /p "FILE=Drag the .tlpx into this window and press Enter: "
) else (
    set "FILE="
)
if defined FILE (
    "%PY%" "%~dp0tunelab_project.py" --share %FILE%
) else (
    "%PY%" "%~dp0tunelab_project.py" --share %*
)
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

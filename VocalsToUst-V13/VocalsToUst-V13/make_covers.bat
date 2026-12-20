@echo off
REM ============================================================================
REM  Make covers of several songs in one go.
REM
REM  Double-click it: songs.txt opens in Notepad. Paste one YouTube link per line
REM  (optionally  LINK ^| Title ^| Artist  when the video's own name is not right),
REM  save and close Notepad. Every project is made first (a few minutes per song),
REM  then they open one by one in TuneLab Q: press Export for each and it is mixed
REM  into covers\<Artist - Song>\<name> (cover).mp3.
REM
REM  Or on the command line:
REM      make_covers.bat songs.txt
REM      make_covers.bat LINK LINK LINK
REM      make_covers.bat songs.txt --app openutau --voice-range male
REM  (without --render it stops when the projects are made; render_covers.bat goes on)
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
if not "%~1"=="" goto given
if not exist songs.txt (
    > songs.txt echo # One song per line: a YouTube link, optionally followed by  ^| Title ^| Artist
    >> songs.txt echo # Lines starting with # are skipped. Save and close Notepad to start.
)
echo Paste the links into songs.txt (one per line), save it and close Notepad ...
notepad.exe songs.txt
"%PY%" "%~dp0make_covers.py" songs.txt --render
goto done
:given
"%PY%" "%~dp0make_covers.py" %*
:done
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%

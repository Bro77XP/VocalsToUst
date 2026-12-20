@echo off
setlocal
REM ============================================================================
REM  Vocal2UST - one-click dependency installer (Windows)
REM
REM  What this script does:
REM    1. Finds a suitable Python 3 (3.9 or newer; prefers 3.12, the version
REM       setup.bat needs, so both make the same venv). If none exists, it
REM       downloads and quietly installs Python 3.12 from python.org for the
REM       current user.
REM       NOTE: Python 3.7 itself is end-of-life (2023) and today's
REM       Whisper / PyTorch / librosa / pandas no longer install on it,
REM       so the real minimum for this project is Python 3.9+.
REM    2. Creates a virtual environment in .\venv  (reused if it exists).
REM    3. Installs all required packages into that venv.
REM    4. Warns if ffmpeg is missing (needed for MP3 input and Whisper).
REM
REM  After it finishes, run the generator with:
REM      venv\Scripts\python.exe diffsingerGenbasedoffvocals.py --audio vocals.mp3
REM ============================================================================

cd /d "%~dp0"

echo.
echo ============================================
echo   Vocal2UST setup
echo ============================================
echo.

REM --- Step 1: locate a usable Python ---------------------------------------
echo [1/4] Looking for Python 3.9 or newer...

set "PYCMD="
for %%V in (3.12 3.11 3.13 3.10 3.14 3.9) do (
    if not defined PYCMD (
        py -%%V -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
        if not errorlevel 1 set "PYCMD=py -%%V"
    )
)

if not defined PYCMD (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
    if not errorlevel 1 set "PYCMD=python"
)

if not defined PYCMD goto install_python

goto have_python

:install_python
echo.
echo No Python 3.9+ was found on this PC.
echo Downloading Python 3.12 from python.org, please wait...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::TLS12; Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile \"$env:TEMP\python-3.12.10-amd64.exe\""
if not exist "%TEMP%\python-3.12.10-amd64.exe" goto download_failed
echo Installing Python 3.12 for the current user, this takes a minute...
"%TEMP%\python-3.12.10-amd64.exe" /quiet InstallAllUsers=0 Include_pip=1 Include_test=0 AssociateFiles=0 Shortcuts=0 CompileAll=0
if errorlevel 1 goto download_failed
set "PYCMD=py -3.12"
py -3.12 -c "import sys" >nul 2>nul
if errorlevel 1 goto download_failed

:have_python
echo Found:
%PYCMD% --version
echo.

REM --- Step 2: create the virtual environment --------------------------------
echo [2/4] Preparing virtual environment folder "venv"...
if exist "venv\Scripts\python.exe" (
    echo Existing venv found - reusing it.
) else (
    %PYCMD% -m venv venv
    if errorlevel 1 goto fail
)

REM --- Step 3: install the packages ------------------------------------------
echo.
echo [3/4] Installing packages into the venv...
echo       First run downloads PyTorch, which is big, so this can take a while.
"venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto fail
"venv\Scripts\python.exe" -m pip install openai-whisper librosa numpy scipy soundfile requests beautifulsoup4 transformers cmudict yt-dlp pyyaml
if errorlevel 1 goto fail
REM Demucs splits a full song into vocals + instrumental (used by make_cover.bat). Optional.
"venv\Scripts\python.exe" -m pip install demucs
if errorlevel 1 echo    NOTE: Demucs did not install - make_cover.bat then needs separate vocals and instrumental.
REM onnxruntime runs the vocal-layer model (second voices on tracks of their own). Optional.
"venv\Scripts\python.exe" -m pip install onnxruntime
if errorlevel 1 echo    NOTE: onnxruntime did not install - covers then get one vocal track.
if exist "models\uvr\UVR_MDXNET_KARA_2.onnx" goto have_layer_model
echo.
echo    Vocal layers (harmonies, humming, talking on tracks of their own) need the
echo    UVR-MDX-NET Karaoke 2 model, about 50 MB, from the UVR model repository on GitHub.
set "GETMODEL="
set /p GETMODEL="    Download it now? [y/N]: "
if /i not "%GETMODEL%"=="y" goto have_layer_model
if not exist "models\uvr" mkdir "models\uvr"
REM Under another name until it is complete: a download that was cut off must not pass for the model.
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::TLS12; $part = 'models\uvr\UVR_MDXNET_KARA_2.onnx.part'; try { Invoke-WebRequest -Uri 'https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR_MDXNET_KARA_2.onnx' -OutFile $part -ErrorAction Stop; Move-Item -Force $part 'models\uvr\UVR_MDXNET_KARA_2.onnx' } catch { Remove-Item $part -ErrorAction SilentlyContinue }"
if not exist "models\uvr\UVR_MDXNET_KARA_2.onnx" echo    NOTE: the download failed - covers get one vocal track until the model is in models\uvr\.
:have_layer_model

REM --- Step 4: check ffmpeg ---------------------------------------------------
echo.
echo [4/4] Checking ffmpeg, needed for MP3 input and for Whisper...
where ffmpeg >nul 2>nul
if errorlevel 1 goto no_ffmpeg
echo        ffmpeg found.
goto summary

:no_ffmpeg
echo.
echo    WARNING: ffmpeg was not found on PATH.
echo    MP3/M4A input will not work without it and Whisper needs it too.
echo    Install it from https://ffmpeg.org/download.html
echo    and add the folder that contains ffmpeg.exe to your system PATH.
goto summary

:summary
echo.
echo ============================================
echo   Setup complete!
echo.
echo   Make a cover:  double-click make_cover.bat
echo   Many covers:   double-click make_covers.bat  (paste links into songs.txt)
echo.
echo   Or run only the generator with:
echo       run.bat --audio vocals.mp3
echo.
echo   Optional: give it your own lyrics file or a Genius URL:
echo       --lyrics lyrics.txt
echo.
echo   If no --audio is given it looks for vocals.wav or vocals.mp3
echo   next to the script.
echo ============================================
echo.
pause
exit /b 0

:download_failed
echo.
echo ERROR: Could not download or install Python automatically.
echo Please install Python 3.9 or newer manually from
echo https://www.python.org/downloads/
echo then run this install.bat again.
echo.
pause
exit /b 1

:fail
echo.
echo ERROR: Setup failed. Please read the messages above.
echo.
pause
exit /b 1

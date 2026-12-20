@echo off
REM ============================================================================
REM  Set up everything this project needs - for this PC's graphics card.
REM
REM    1. Finds Python 3.12; if it is not installed, downloads it from python.org
REM       and installs it for your user (no admin rights needed).
REM    2. Creates the environment (the venv folder next to the scripts).
REM    3. Detects the graphics card and asks which PyTorch to install:
REM         NVIDIA (CUDA)  /  AMD Radeon (ROCm)  /  Intel Arc (XPU)  /  CPU only
REM       then Whisper, Demucs and the rest, and onnxruntime for the vocal layers.
REM    4. Asks whether this PC may use the graphics card (saved in device.txt).
REM
REM      setup.bat              detect the card and ask
REM      setup.bat --check      only show what it finds and what it would install
REM      setup_nvidia.bat  setup_amd.bat  setup_intel.bat  setup_cpu.bat   (no question)
REM ============================================================================
setlocal
cd /d "%~dp0"
set "CHECK="
echo %* | find /i "--check" >nul && set "CHECK=1"

echo.
echo ============================================
echo   Vocal2UST setup
echo ============================================
echo.
echo Looking for Python 3.12 ...
set "PYEXE="
for /f "usebackq delims=" %%P in (`py -3.12 -c "import sys; print(sys.executable)" 2^>nul`) do set "PYEXE=%%P"
if defined PYEXE goto have_python
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if defined PYEXE goto have_python
if exist "%ProgramFiles%\Python312\python.exe" set "PYEXE=%ProgramFiles%\Python312\python.exe"
if defined PYEXE goto have_python
for /f "usebackq delims=" %%P in (`python -c "import sys; sys.version_info[:2] == (3, 12) and print(sys.executable)" 2^>nul`) do set "PYEXE=%%P"
if defined PYEXE goto have_python

if defined CHECK (
    echo Python 3.12 is not installed - setup would download and install it from python.org.
    goto done
)
echo Python 3.12 was not found. Downloading it from python.org, please wait ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile (Join-Path $env:TEMP 'python-3.12.10-amd64.exe')"
if not exist "%TEMP%\python-3.12.10-amd64.exe" goto download_failed
echo Installing Python 3.12 for your user, this takes a minute ...
"%TEMP%\python-3.12.10-amd64.exe" /quiet InstallAllUsers=0 Include_pip=1 Include_test=0 Include_launcher=1 InstallLauncherAllUsers=0 AssociateFiles=0 Shortcuts=0 CompileAll=0
if errorlevel 1 goto download_failed
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PYEXE for /f "usebackq delims=" %%P in (`py -3.12 -c "import sys; print(sys.executable)" 2^>nul`) do set "PYEXE=%%P"
if not defined PYEXE goto download_failed

:have_python
echo Found: %PYEXE%
echo.
"%PYEXE%" "%~dp0setup_env.py" %*
set "RESULT=%ERRORLEVEL%"
goto finish

:download_failed
echo.
echo ERROR: Python 3.12 could not be downloaded or installed automatically.
echo Install it from https://www.python.org/downloads/release/python-31210/
echo (Windows installer, 64-bit), then run setup.bat again.
set "RESULT=1"
goto finish

:done
set "RESULT=0"

:finish
echo.
pause
exit /b %RESULT%

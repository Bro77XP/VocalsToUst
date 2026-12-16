@echo off
REM ============================================================================
REM  Set up without a graphics card: PyTorch for the CPU only (slower, works on
REM  every PC). Installs Python 3.12 first if it is missing. See setup.bat.
REM ============================================================================
call "%~dp0setup.bat" cpu %*

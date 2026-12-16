@echo off
REM ============================================================================
REM  Set up for an NVIDIA graphics card: PyTorch with CUDA (the build is picked
REM  from the driver's CUDA version - update the driver if it is very old).
REM  Installs Python 3.12 first if it is missing. Same as setup.bat, without the
REM  question which graphics card. See setup.bat.
REM ============================================================================
call "%~dp0setup.bat" nvidia %*

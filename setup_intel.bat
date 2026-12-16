@echo off
REM ============================================================================
REM  Set up for an Intel graphics card: PyTorch for Intel GPUs (XPU).
REM  Works with Intel Arc A / B series and Core Ultra processors with Arc
REM  graphics, with a current Intel graphics driver. Older Iris Xe / UHD graphics
REM  are not supported by it: use setup_cpu.bat. Installs Python 3.12 first if
REM  it is missing. See setup.bat.
REM ============================================================================
call "%~dp0setup.bat" intel %*

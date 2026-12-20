@echo off
REM ============================================================================
REM  Set up for an AMD Radeon graphics card: AMD's PyTorch with ROCm for Windows.
REM  Works with Radeon RX 7000 / RX 9000, Radeon AI PRO and Ryzen AI 300 / Max
REM  graphics, with AMD's graphics driver 26.2.2 or newer. Other Radeon cards:
REM  use setup_cpu.bat. Installs Python 3.12 first if it is missing (AMD's
REM  PyTorch needs exactly 3.12). See setup.bat.
REM ============================================================================
call "%~dp0setup.bat" amd %*

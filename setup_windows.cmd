@echo off
setlocal EnableExtensions DisableDelayedExpansion
title LASer - Windows 11 setup
set "WORKER=%LOCALAPPDATA%\LASer\worker"
set "PY=%WORKER%\Scripts\python.exe"
echo Installing the native Windows 11 CPU worker in "%WORKER%"
if not defined LOCALAPPDATA goto failed
set "BASE=py -3.11"
py -3.11 -I -V >nul 2>&1
if errorlevel 1 set "BASE=python"
%BASE% -I -c "import sys, platform; sys.exit(0 if sys.version_info[:2] == (3, 11) and platform.machine() == 'AMD64' and sys.maxsize > 2**32 else 1)"
if errorlevel 1 (
    echo Install Python 3.11 x64 with the Python launcher from python.org, then retry.
    goto failed
)
if exist "%WORKER%\" if not exist "%WORKER%\pyvenv.cfg" (
    echo The destination already exists and is not a virtual environment.
    goto failed
)
%BASE% -I -m venv "%WORKER%"
if errorlevel 1 goto failed
"%PY%" -I -m pip install --upgrade pip
if errorlevel 1 goto failed
"%PY%" -I -m pip install --only-binary=:all: -r "%~dp0requirements-worker.txt"
if errorlevel 1 goto failed
"%PY%" -I -m pip check
if errorlevel 1 goto failed
"%PY%" -I -X utf8 "%~dp0probe.py"
if errorlevel 1 goto failed
echo.
echo Ready. Restart ComfyUI or drag a LAS or LAZ file onto run_windows.cmd.
echo Worker Python: "%PY%"
if not defined LASER_NO_PAUSE pause
exit /b 0

:failed
echo LASer setup failed. Check the message above.
if not defined LASER_NO_PAUSE pause
exit /b 1

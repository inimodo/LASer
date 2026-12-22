@echo off
setlocal EnableExtensions DisableDelayedExpansion
title LASer - Windows 11 setup
if not defined LOCALAPPDATA goto failed
set "WORKER=%LOCALAPPDATA%\LASer\worker-3.15.3"
set "PY=%WORKER%\Scripts\python.exe"
set "UV=%WORKER%\Scripts\uv.exe"
set "UV_PYTHON_INSTALL_DIR=%LOCALAPPDATA%\LASer\runtimes"
echo Installing LASer for Python 3.15.3 in "%WORKER%"
set "CHECK=import sys, platform, sysconfig; sys.exit(0 if sys.version_info[:3] == (3, 15, 3) and platform.machine() == 'AMD64' and sys.maxsize > 2**32 and not sysconfig.get_config_var('Py_GIL_DISABLED') else 1)"
set "BASE=py -3.15"
%BASE% -I -c "%CHECK%" >nul 2>&1
if errorlevel 1 set "BASE=python"
%BASE% -I -c "%CHECK%"
if errorlevel 1 (
    echo Install standard Python 3.15.3 x64 for Windows, then retry.
    goto failed
)
if exist "%WORKER%\" if not exist "%WORKER%\pyvenv.cfg" (
    echo The destination already exists and is not a virtual environment.
    goto failed
)
%BASE% -I -m venv "%WORKER%"
if errorlevel 1 goto failed
"%PY%" -I -c "%CHECK%"
if errorlevel 1 goto failed
"%PY%" -I -m pip install --only-binary=:all: uv==0.14.0
if errorlevel 1 goto failed
"%PY%" -I -m pip install --only-binary=:all: -r "%~dp0requirements-worker.txt"
if errorlevel 1 goto failed
"%PY%" -I -m pip check
if errorlevel 1 goto failed
echo Installing the private Python 3.13 geometry helper for Open3D and xatlas.
"%UV%" venv --no-project --managed-python --python 3.13.18 --allow-existing "%WORKER%\geometry"
if errorlevel 1 goto failed
"%UV%" pip install --only-binary=:all: --python "%WORKER%\geometry\Scripts\python.exe" -r "%~dp0requirements-geometry.txt"
if errorlevel 1 goto failed
"%UV%" pip check --python "%WORKER%\geometry\Scripts\python.exe"
if errorlevel 1 goto failed
echo Installing the isolated Ouster LiDAR decoder and motion estimator.
"%UV%" venv --no-project --managed-python --python 3.13.18 --allow-existing "%WORKER%\ouster"
if errorlevel 1 goto failed
set "OUSTER=%WORKER%\ouster\Scripts\python.exe"
"%UV%" pip install --only-binary=:all: --python "%OUSTER%" -r "%~dp0requirements-ouster.txt"
if errorlevel 1 goto failed
"%UV%" pip check --python "%OUSTER%"
if errorlevel 1 goto failed
"%OUSTER%" -I -c "from ouster.sdk import core, mapping"
if errorlevel 1 goto failed
echo Installing the pretrained aerial LiDAR model from IGN, 13 MB, Etalab 2.0 license.
"%PY%" -E -s -X utf8 "%~dp0aerial_weights.py" --install
if errorlevel 1 echo The model could not be installed. LASer still runs with its simpler classifier. Rerun setup later.
"%PY%" -E -s -X utf8 "%~dp0probe.py"
if errorlevel 1 goto failed
echo.
echo Ready. Restart ComfyUI or drag a LAS, LAZ or ROS1 .bag file onto run_windows.cmd.
echo Worker Python: "%PY%"
if not defined LASER_NO_PAUSE pause
exit /b 0

:failed
echo LASer setup failed. Check the message above.
if not defined LASER_NO_PAUSE pause
exit /b 1

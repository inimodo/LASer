@echo off
setlocal EnableExtensions DisableDelayedExpansion
title LASer - Blender for Windows 11
set "PY=%LOCALAPPDATA%\LASer\worker-3.15.3\Scripts\python.exe"
if not exist "%PY%" (
    echo Run setup_windows.cmd first.
    goto failed
)
if "%~1"=="" (
    echo Drag a LAS, LAZ or ROS1 .bag file here or run:
    echo run_windows.cmd "C:\Scans\site.las" "C:\Scans\Ortho"
    goto failed
)
set "SCAN=%~f1"
set "ORTHO="
if not "%~2"=="" set "ORTHO=%~f2"
pushd "%~dp0"
if errorlevel 1 goto failed
"%PY%" -E -s -X utf8 project_cli.py "%SCAN%" "%ORTHO%" "%~3"
set "RESULT=%ERRORLEVEL%"
popd
if not defined LASER_NO_PAUSE pause
exit /b %RESULT%

:failed
if not defined LASER_NO_PAUSE pause
exit /b 1

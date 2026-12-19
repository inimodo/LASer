@echo off
setlocal EnableExtensions DisableDelayedExpansion
title LASer - Windows 11
set "PY=%LOCALAPPDATA%\LASer\worker-3.15.3\Scripts\python.exe"
if not exist "%PY%" (
    echo Run setup_windows.cmd first.
    goto failed
)
set "CITY="
if /I "%~1"=="--city" (
    set "CITY=--city"
    shift /1
)
if "%~1"=="" (
    echo Drag a LAS, LAZ or ROS1 .bag file onto this launcher, or run:
    echo run_windows.cmd --city "C:\Scans\site.las" scene-blend
    echo run_windows.cmd "C:\Scans\site.las" scene-glb
    echo run_windows.cmd "C:\Scans\site.las" scene-blend "C:\Scans\orthophotos"
    echo Modes: scene-glb, scene-blend, scene-unity, scene-obj, tiles-glb, tiles-obj, tiles, all
    goto failed
)
set "SCAN=%~f1"
set "MODE=%~2"
set "ORTHO=%~3"
if defined ORTHO set "ORTHO=%~f3"
set "CRS=%~4"
if not defined MODE set "MODE=scene-glb"
pushd "%~dp0"
if errorlevel 1 goto failed
echo Running native scan reconstruction with automatic atlas acceleration.
"%PY%" -E -s -X utf8 project_cli.py %CITY% "%SCAN%" "%MODE%" "%ORTHO%" "%CRS%"
set "RESULT=%ERRORLEVEL%"
popd
if not defined LASER_NO_PAUSE pause
exit /b %RESULT%

:failed
if not defined LASER_NO_PAUSE pause
exit /b 1

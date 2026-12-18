@echo off
setlocal EnableExtensions DisableDelayedExpansion
title LASer - Windows 11
set "PY=%LOCALAPPDATA%\LASer\worker-3.15.3\Scripts\python.exe"
if not exist "%PY%" (
    echo Run setup_windows.cmd first.
    goto failed
)
if "%~1"=="" (
    echo Drag a LAS or LAZ file onto this launcher, or run:
    echo run_windows.cmd "C:\Scans\site.las" scene-glb
    echo Modes: scene-glb, scene-blend, scene-unity, scene-obj, tiles-glb, tiles-obj, tiles, all
    goto failed
)
set "SCAN=%~f1"
set "MODE=%~2"
if not defined MODE set "MODE=scene-glb"
pushd "%~dp0"
if errorlevel 1 goto failed
echo Running native CPU reconstruction with Poisson.
"%PY%" -E -s -X utf8 worker.py --method Poisson --device cpu --scan "%SCAN%" --output-mode "%MODE%"
set "RESULT=%ERRORLEVEL%"
popd
if not defined LASER_NO_PAUSE pause
exit /b %RESULT%

:failed
if not defined LASER_NO_PAUSE pause
exit /b 1

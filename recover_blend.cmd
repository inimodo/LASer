@echo off
setlocal EnableExtensions DisableDelayedExpansion
title LASer - Recover a Blender scene
set "PY=%LOCALAPPDATA%\LASer\worker-3.15.3\Scripts\python.exe"
if not exist "%PY%" (
    echo Run setup_windows.cmd before using this tool.
    goto failed
)
if "%~1"=="" (
    echo Drag your LASer .blend file onto recover_blend.cmd.
    echo A separate copy will open in Solid mode with a vertex color preview.
    goto failed
)
if "%~2"=="" (
    "%PY%" -E -s -X utf8 "%~dp0recover_blend.py" "%~f1"
) else (
    "%PY%" -E -s -X utf8 "%~dp0recover_blend.py" "%~f1" "%~2"
)
if errorlevel 1 goto failed
if not defined LASER_NO_PAUSE pause
exit /b 0

:failed
if not defined LASER_NO_PAUSE pause
exit /b 1

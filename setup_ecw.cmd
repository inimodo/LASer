@echo off
setlocal EnableExtensions DisableDelayedExpansion
title LASer - Optional ECW reader for Windows 11
set "WORKER=%LOCALAPPDATA%\LASer\worker-3.15.3"
set "UV=%WORKER%\Scripts\uv.exe"
set "DEST=%LOCALAPPDATA%\LASer\ecw-3.11.4"
if not exist "%UV%" (
    echo Run setup_windows.cmd before installing the optional ECW reader.
    goto failed
)
echo Install private GDAL 3.11.4 tools and the third-party gdal-ecw 3.11.3 plugin.
echo Review the ECW SDK terms before installing. Use only if your use is permitted.
echo https://github.com/talos-gis/gdal-ecw/blob/main/LICENSE.txt
echo https://github.com/talos-gis/gdal-ecw/blob/main/ECW5License.rtf
choice /C YN /M "Have you reviewed the applicable terms and want to install the ECW reader"
if not "%ERRORLEVEL%"=="1" exit /b 1
"%UV%" pip install --python "%WORKER%\geometry\Scripts\python.exe" --target "%DEST%" --only-binary=:all: --no-deps --require-hashes -r "%~dp0requirements-ecw.txt"
if errorlevel 1 goto failed
set "BIN=%DEST%\osgeo"
set "PATH=%BIN%;%PATH%"
set "GDAL_DRIVER_PATH=%BIN%\gdalplugins"
set "GDAL_DATA=%BIN%\data\gdal"
set "PROJ_DATA=%BIN%\data\proj"
set "PROJ_LIB=%PROJ_DATA%"
"%BIN%\gdalinfo.exe" --format ECW
if errorlevel 1 goto failed
echo Ready. Select your orthophoto folder in LASer and run the scan report.
pause
exit /b 0

:failed
echo ECW setup failed. See docs\guide.md for GDAL alternatives.
pause
exit /b 1

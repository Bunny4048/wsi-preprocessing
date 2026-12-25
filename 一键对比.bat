@echo off
setlocal
cd /d "%~dp0code"

set "PY=python"
if exist "C:\Anaconda\python.exe" set "PY=C:\Anaconda\python.exe"

dir /b "data\wsi\*.tif" "data\wsi\*.tiff" "data\wsi\*.svs" >nul 2>&1
if errorlevel 1 goto nodata

if not exist "..\results" mkdir "..\results"

echo.
echo Comparing the two output modes, please wait ...
echo Sampling 600 patches per slide. Remove "--limit 600" below for a full run.
echo Do NOT press any key now.
echo.
"%PY%" compare_modes.py --slides-dir .\data\wsi --limit 600 --report ..\results\mode_comparison.md
echo.
echo Finished. Opening the results folder ...
start "" explorer "%~dp0..\results"
echo.
echo Press any key to close this window.
pause
exit /b 0

:nodata
echo.
echo NO SLIDE FILE FOUND in code\data\wsi
echo Copy a .tif or .svs slide into that folder, then double-click this file again.
echo Opening that folder for you now ...
start "" explorer "%~dp0data\wsi"
echo.
echo Press any key to close this window.
pause
exit /b 1

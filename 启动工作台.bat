@echo off
setlocal
title CAD2BIM 3D Workbench
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_workbench.ps1" %*
if errorlevel 1 (
    echo.
    echo [ERROR] Workbench failed to start or exited abnormally. See messages above.
    pause
    exit /b 1
)

@echo off
REM AGENTS.md Rule 21: Standardized execution log
if not exist "%~dp0logs" mkdir "%~dp0logs" >nul 2>&1
set "LOG_FILE=%~dp0logs\Run_Export_ONNX_Local.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running Run_Export_ONNX_Local.bat
chcp 65001 >nul
setlocal enabledelayedexpansion

:: ==========================================================================
:: File Name   : export_ckpt_to_onnx.bat
:: Version     : 1.2.0
:: Location    : E:\Thai_RVC_WebUI_v.1.1\DiffSinger\export_ckpt_to_onnx.bat
:: Function    : Local CKPT to ONNX Exporter Launcher with Target File/Folder Support (Windows PC)
:: Credits     : Made And Checked By DELTA SYNTH & All Agentic AI
::               Original by DELTA SYNTH
:: ==========================================================================

title DELTA SYNTH - Local CKPT to ONNX Exporter (Windows PC)
cd /d "%~dp0"
set "PYTHONPATH=%~dp0"
set "PYTHONUTF8=1"

:: Locate Python Runtime inside Thai_RVC_WebUI_v.1.1 or system PATH
set "PY_EXE=E:\Thai_RVC_WebUI_v.1.1\runtime\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=%~dp0..\runtime\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

:: Capture target file or folder path from drag-and-drop, CLI argument, or interactive input
set "TARGET_FILE=%~1"
if "%TARGET_FILE%"=="" (
    echo ==========================================================================
    echo   DELTA SYNTH - Local CKPT to ONNX Exporter (Windows PC^)
    echo ==========================================================================
    echo   [TIP] You can drag and drop a .ckpt file or folder onto this .bat file,
    echo         or paste the path below [Press Enter to open menu]:
    set /p "TARGET_FILE=  Target .ckpt file or folder path : "
    if defined TARGET_FILE set "TARGET_FILE=!TARGET_FILE:"=!"
)

:: Remove trailing backslash from folder path to prevent CLI quote escaping issues
if defined TARGET_FILE (
    if "!TARGET_FILE:~-1!"=="\" if not "!TARGET_FILE:~-2!"==":\" set "TARGET_FILE=!TARGET_FILE:~0,-1!"
)

:: Validate target existence if a path was provided
if not "%TARGET_FILE%"=="" (
    if not exist "%TARGET_FILE%" (
        echo.
        echo [ERROR] Target path not found: "%TARGET_FILE%"
        pause
        exit /b 1
    )
)

echo ==========================================================================
echo   DELTA SYNTH - Local CKPT to ONNX Exporter (Windows PC)
echo   Python Runtime : %PY_EXE%
echo   Work Directory : %CD%
if not "%TARGET_FILE%"=="" echo   Target Path    : %TARGET_FILE%
echo ==========================================================================

:: Check and auto-install required ONNX libraries in local Python runtime
"%PY_EXE%" -c "import onnx, onnxruntime" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing onnx and onnxruntime libraries into local runtime...
    "%PY_EXE%" -m pip install --disable-pip-version-check onnx onnxruntime
    if errorlevel 1 (
        echo [ERROR] Failed to install onnx / onnxruntime. Check internet connection.
        pause
        exit /b 1
    )
)

:: Verify Python exporter script exists in the same directory
if not exist "%~dp0export_ckpt_to_onnx_menu.py" (
    echo [ERROR] export_ckpt_to_onnx_menu.py not found in this folder!
    echo Please place export_ckpt_to_onnx_menu.py alongside this .bat file in:
    echo %~dp0
    pause
    exit /b 1
)

:: Execute Python exporter script (with target path argument if provided)
if "%TARGET_FILE%"=="" (
    "%PY_EXE%" -u "%~dp0export_ckpt_to_onnx_menu.py"
) else (
    "%PY_EXE%" -u "%~dp0export_ckpt_to_onnx_menu.py" "%TARGET_FILE%"
)
set "EXIT_CODE=%errorlevel%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Program exited with error code (!EXIT_CODE!^)
    pause
    exit /b !EXIT_CODE!
)

echo.
echo [SUCCESS] Export process completed cleanly.
pause
endlocal

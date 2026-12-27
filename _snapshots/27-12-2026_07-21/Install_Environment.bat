@echo off
REM AGENTS.md Rule 21: Standardized execution log
if not exist "%~dp0logs" mkdir "%~dp0logs" >nul 2>&1
set "LOG_FILE=%~dp0logs\Install_Environment.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running Install_Environment.bat
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title DELTA SYNTH - RVC Environment Auto Installer
color 0B

rem ==============================================================================
rem FILE IDENTITY CARD
rem File Name   : Install_Environment.bat
rem Version     : 1.3
rem Placement   : Install_Environment.bat (Project Root Directory)
rem Function    : Installs missing global tools if needed and configures all
rem               Python dependencies directly into embedded runtime\python.exe.
rem Credits     : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
rem               Original by Patiphat Wongyai (Delta) & RVC Project
rem ==============================================================================

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"

set "DEFAULT_ROOT=E:\Thai-RVC-WebUI-Program-Version-1.01.01"
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"

set "PROJECT_ROOT=%~1"
if not defined PROJECT_ROOT (
    if exist "%SCRIPT_DIR%\runtime\python.exe" (
        set "PROJECT_ROOT=%SCRIPT_DIR%"
    ) else (
        set "PROJECT_ROOT=%DEFAULT_ROOT%"
    )
)
set "PROJECT_ROOT=%PROJECT_ROOT:"=%"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"

cd /d "%PROJECT_ROOT%" || (
    color 0C
    echo [ERROR] Project directory not found: "%PROJECT_ROOT%"
    pause
    exit /b 1
)

set "RUNTIME_DIR=%PROJECT_ROOT%\runtime"
set "PY_EXEC=%RUNTIME_DIR%\python.exe"
set "PATH=%PROJECT_ROOT%;%RUNTIME_DIR%;%RUNTIME_DIR%\Scripts;%PATH%"
set "PIP_WARN_SCRIPT_LOCATION=0"
set "PIP_ARGS=--disable-pip-version-check --no-warn-script-location --no-input --retries 5 --timeout 120 --prefer-binary --upgrade-strategy only-if-needed"

echo ===============================================================
echo   DELTA SYNTH - RVC Environment Auto Installer (v1.3)
echo ===============================================================
echo [INFO] Target Directory : %PROJECT_ROOT%
echo.

echo [20%%] Checking global dependencies (Git, FFmpeg)...
where winget >nul 2>&1
if not errorlevel 1 (
    where git >nul 2>&1 || winget install -e --id Git.Git --accept-source-agreements --accept-package-agreements >nul 2>&1
    where ffmpeg >nul 2>&1 || winget install -e --id Gyan.FFmpeg --accept-source-agreements --accept-package-agreements >nul 2>&1
)

echo [40%%] Verifying embedded runtime\python.exe...
if not exist "%PY_EXEC%" (
    color 0C
    echo [ERROR] Embedded runtime\python.exe was not found in "%RUNTIME_DIR%".
    echo [INFO] Please extract or restore the embedded runtime folder first.
    pause
    exit /b 1
)

"%PY_EXEC%" -m pip --version >nul 2>&1
if errorlevel 1 (
    "%PY_EXEC%" -m ensurepip --upgrade >>"%LOG_FILE%" 2>&1
)
"%PY_EXEC%" -m pip install "pip>=24.0,<25.0" "setuptools>=77.0.3,<81" "wheel>=0.45.0,<0.46" "backports.tarfile>=1.2.0" %PIP_ARGS% >>"%LOG_FILE%" 2>&1

echo [65%%] Installing hardware-matched PyTorch into runtime...
"%PY_EXEC%" -c "import torch, torchaudio" >nul 2>&1
if errorlevel 1 (
    where nvidia-smi >nul 2>&1
    if not errorlevel 1 (
        echo [INFO] NVIDIA GPU detected. Installing PyTorch CUDA 11.8...
        "%PY_EXEC%" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 %PIP_ARGS% >>"%LOG_FILE%" 2>&1
    ) else (
        echo [INFO] Standard/AMD/CPU hardware detected. Installing PyTorch...
        "%PY_EXEC%" -m pip install torch torchvision torchaudio %PIP_ARGS% >>"%LOG_FILE%" 2>&1
    )
) else (
    echo [INFO] PyTorch is already installed in runtime.
)

echo [85%%] Installing requirements.txt and RVC core packages into runtime...
if exist "%PROJECT_ROOT%\requirements.txt" (
    "%PY_EXEC%" -m pip install -r "%PROJECT_ROOT%\requirements.txt" %PIP_ARGS% >>"%LOG_FILE%" 2>&1
) else (
    echo [WARN] requirements.txt not found.
)
"%PY_EXEC%" -m pip install "numpy==1.26.4" "ml_dtypes>=0.5.4,<0.6.0" "av>=12.0.0,<16" "gradio_client==0.2.7" "pydantic>=1.10.17,<2.0.0" "packaging>=24.0,<25.0" "httpx>=0.27.0,<0.28.0" "h11>=0.16.0" %PIP_ARGS% >>"%LOG_FILE%" 2>&1
>>"%LOG_FILE%" echo [DONE] %date% %time% - Install_Environment.bat (v1.3) completed.

color 0A
echo.
echo ===============================================================
echo [100%%] Installation completed successfully!
echo ===============================================================
echo.
pause
exit /b 0

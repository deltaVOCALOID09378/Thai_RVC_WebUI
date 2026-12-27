@echo off
:: ============================================================================
:: Date         : 23/12/2569 B.E. / 23 December 2026 A.D.
:: File Name    : Install-File.bat
:: Version      : 1.1
:: Credit       : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
::                [ Original by DELTA SYNTH ]
:: Location     : DiffSinger\Install-File.bat
:: Description  : Master Environment Setup and Dependency Installer for DiffSinger.
::                Installs PyTorch and required packages from requirements.txt.
:: ============================================================================

setlocal EnableDelayedExpansion
chcp 65001 >nul

:: Initialize Directory Paths
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_WARN_SCRIPT_LOCATION=0"
set "LOG_DIR=%SCRIPT_DIR%Logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "LOG_FILE=%LOG_DIR%\Install-File.log"

echo ============================================================================ >> "%LOG_FILE%"
echo [LOG START] DELTA SYNTH Installer - %date% %time% >> "%LOG_FILE%"
echo ============================================================================ >> "%LOG_FILE%"

title DELTA SYNTH - DiffSinger Environment Setup v1.0
color 0B

echo ============================================================================
echo   DELTA SYNTH -- DiffSinger Environment Setup and Dependency Installer
echo   Made And Checked By DELTA SYNTH and All Code Agentic AI Engine
echo ============================================================================
echo.

:: 1. Detect Python Runtime
set "PYTHON_EXE=%SCRIPT_DIR%runtime\python.exe"
if not exist "%PYTHON_EXE%" (
    if exist "%SCRIPT_DIR%..\runtime\python.exe" (
        set "PYTHON_EXE=%SCRIPT_DIR%..\runtime\python.exe"
    ) else if exist "%SCRIPT_DIR%.venv\Scripts\python.exe" (
        set "PYTHON_EXE=%SCRIPT_DIR%.venv\Scripts\python.exe"
    ) else if exist "%SCRIPT_DIR%miniconda\python.exe" (
        set "PYTHON_EXE=%SCRIPT_DIR%miniconda\python.exe"
    ) else (
        where python >nul 2>nul
        if %ERRORLEVEL% equ 0 (
            set "PYTHON_EXE=python"
        ) else (
            echo [ERROR] No Python runtime found on system.
            echo [ERROR] Python not found >> "%LOG_FILE%"
            pause
            exit /b 1
        )
    )
)

echo [OK] Selected Python runtime: "%PYTHON_EXE%"
echo [INFO] Python: "%PYTHON_EXE%" >> "%LOG_FILE%"

:: 2. Verify Python Version
"%PYTHON_EXE%" -c "import sys; print(f'[INFO] Python Version: {sys.version}')"
"%PYTHON_EXE%" -c "import sys; print(f'Python Version: {sys.version}')" >> "%LOG_FILE%" 2>&1

:: 3. Check for requirements.txt
set "REQ_FILE=%SCRIPT_DIR%requirements.txt"
if not "%~1"=="" (
    if exist "%~1" set "REQ_FILE=%~1"
)

if not exist "%REQ_FILE%" (
    echo [ERROR] requirements.txt not found at: "%REQ_FILE%"
    echo [ERROR] requirements.txt missing >> "%LOG_FILE%"
    pause
    exit /b 1
)

echo [INFO] Target Requirements: "%REQ_FILE%"

:: 4. Upgrade pip and wheel
echo.
echo [1/3] Updating pip and essential build tools...
"%PYTHON_EXE%" -m pip install --no-warn-script-location --prefer-binary --upgrade-strategy only-if-needed "pip>=24.0,<25.0" "setuptools>=77.0.3,<81" "wheel>=0.45.0,<0.46" "backports.tarfile>=1.2.0" >> "%LOG_FILE%" 2>&1
if %ERRORLEVEL% equ 0 (
    echo [OK] Base build tools are up to date.
) else (
    echo [WARNING] Build tools upgrade failed or skipped. Continuing...
)

:: 5. Install Dependencies
echo.
echo [2/3] Installing project dependencies from requirements.txt...
"%PYTHON_EXE%" -m pip install --no-warn-script-location --prefer-binary --upgrade-strategy only-if-needed -r "%REQ_FILE%" >> "%LOG_FILE%" 2>&1
if %ERRORLEVEL% equ 0 (
    echo [SUCCESS] Dependencies installed successfully.
    echo [SUCCESS] pip install finished >> "%LOG_FILE%"
) else (
    echo [WARNING] pip reported errors during dependency installation. Check Logs\Install-File.log.
    echo [WARNING] pip install completed with warnings/errors >> "%LOG_FILE%"
)

:: 6. Verification and Diagnostics
echo.
echo [3/3] Running environment diagnostic check...

"%PYTHON_EXE%" -c "
import sys
for pkg in ['torch', 'torchaudio', 'pytorch_lightning', 'gradio', 'customtkinter', 'yaml']:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, '__version__', 'detected')
        print(f'  - {pkg}: {ver}')
    except ImportError:
        print(f'  - {pkg}: [NOT INSTALLED]')
try:
    import torch
    print(f'  - CUDA Available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'  - Device: {torch.cuda.get_device_name(0)}')
except Exception as e:
    pass
"

"%PYTHON_EXE%" -c "
import sys
for pkg in ['torch', 'torchaudio', 'pytorch_lightning', 'gradio', 'customtkinter', 'yaml']:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, '__version__', 'detected')
        print(f'{pkg}: {ver}')
    except ImportError:
        print(f'{pkg}: NOT INSTALLED')
" >> "%LOG_FILE%" 2>&1

echo.
echo ============================================================================
echo   [COMPLETE] Environment setup finished. See Logs\Install-File.log for details.
echo ============================================================================
echo.
pause
exit /b 0

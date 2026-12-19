@echo off
REM ==============================================================================
REM 1. Date     : 19/12/2569 BE (19 December 2026 CE)
REM 2. File     : run_thai_finetune.bat
REM 3. Version  : 1.1
REM 4. Credits  : Made And Checked By DELTA SYNTH [Patiphat Wongyai] & All Code Agentic AI Engine
REM               Original by "DELTA SYNTH" & "OpenVPI DiffSinger"
REM 5. Location : run_thai_finetune.bat (Project Root Directory)
REM 6. Changes  :
REM    - v1.0: Initial 1-Click Thai DiffSinger fine-tuning launcher.
REM    - v1.1: Enforce 6-field header, run chcp 65001 before logging, enable
REM            DisableDelayedExpansion, add UTF-8 Python env flags, verify
REM            Python executable availability, log exit status, and propagate
REM            exit code cleanly.
REM ==============================================================================

setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

title DELTA SYNTH - Thai DiffSinger Fine-Tuning Pipeline (v1.1)

if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs" >nul 2>&1
set "LOG_FILE=%ROOT_DIR%\logs\run_thai_finetune.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running run_thai_finetune.bat

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PY_EXE="
if exist "%ROOT_DIR%\runtime\python.exe" set "PY_EXE=%ROOT_DIR%\runtime\python.exe"
if not defined PY_EXE if exist "%ROOT_DIR%\miniconda\python.exe" set "PY_EXE=%ROOT_DIR%\miniconda\python.exe"
if not defined PY_EXE (
    where python >nul 2>&1
    if not errorlevel 1 set "PY_EXE=python"
)

if not defined PY_EXE (
    color 0C
    echo [FATAL] Python runtime not found in "%ROOT_DIR%\runtime\python.exe" or PATH.
    >>"%LOG_FILE%" echo [FATAL] %date% %time% - Python runtime not found.
    echo.
    pause
    endlocal
    exit /b 1
)

if not exist "%ROOT_DIR%\run_thai_finetune.py" (
    color 0C
    echo [FATAL] Missing script: "%ROOT_DIR%\run_thai_finetune.py"
    >>"%LOG_FILE%" echo [FATAL] %date% %time% - Missing run_thai_finetune.py.
    echo.
    pause
    endlocal
    exit /b 1
)

echo ============================================================
echo   DELTA SYNTH - Thai DiffSinger Fine-Tuning Pipeline (v1.1)
echo   Runtime: %PY_EXE%
echo   Using:   configs\acoustic_thai_finetune.yaml
echo            configs\variance_thai_finetune.yaml
echo ============================================================

"%PY_EXE%" -u "%ROOT_DIR%\run_thai_finetune.py" %*
set "EXIT_CODE=%errorlevel%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Fine-tuning stopped with exit code %EXIT_CODE%. Check messages above.
    >>"%LOG_FILE%" echo [ERROR] %date% %time% - Exited with code %EXIT_CODE%
) else (
    echo.
    echo [OK] Fine-tuning pipeline finished successfully!
    >>"%LOG_FILE%" echo [OK] %date% %time% - Completed successfully (code 0)
)
pause
endlocal & exit /b %EXIT_CODE%

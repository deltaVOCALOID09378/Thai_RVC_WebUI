@echo off
REM ==============================================================================
REM 1. Date     : 15/12/2569 BE (15 December 2026 CE)
REM 2. File     : Start-The-Program.bat
REM 3. Version  : 2.12
REM 4. Credits  : Made And Checked By DELTA SYNTH [Patiphat Wongyai] & All Code Agentic AI Engine
REM               Original by "RVC-Project"
REM 5. Location : Start-The-Program.bat (Project Root Directory)
REM 6. Changes  :
REM    - v2.10: Fix %errorlevel% expansion inside parenthesized block.
REM    - v2.11: Guarded pre-flight and dependency repair experiment.
REM    - v2.12: Strict Role Separation (WebUI Launcher ONLY). Removed all pip/repair
REM             logic and runtime/.pth mutations; dependency install/check/recovery
REM             belongs exclusively to Install-File.bat and Install_Missing_Tools.bat.
REM ==============================================================================

setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

title DELTA SYNTH - RVC WebUI Server (Port 9378)

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "GRADIO_ANALYTICS_ENABLED=False"
set "GRADIO_WATCH_DIRS="
set "NO_PROXY=localhost,127.0.0.1,0.0.0.0,::1"
set "no_proxy=localhost,127.0.0.1,0.0.0.0,::1"
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
set "PATH=%ROOT_DIR%;%ROOT_DIR%\runtime;%ROOT_DIR%\runtime\Scripts;%PATH%"

set "PYTHON_EXE=%ROOT_DIR%\runtime\python.exe"
set "PROGRAM_PY=%ROOT_DIR%\Program.py"
set "RVC_PORT=9378"

if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs" >nul 2>&1
if not exist "%ROOT_DIR%\logs\session_backups" mkdir "%ROOT_DIR%\logs\session_backups" >nul 2>&1
set "LOG_FILE=%ROOT_DIR%\logs\start_the_program.log"

echo =====================================================================
echo   Starting DELTA SYNTH RVC WebUI Server (v2.12)...
echo   WebUI Launcher Only ^| High-Performance Persistent Session
echo =====================================================================
echo [INFO] Project Directory: "%ROOT_DIR%"

if not exist "%PYTHON_EXE%" (
    color 0C
    echo [FATAL] Embedded Python runtime not found: "%PYTHON_EXE%"
    echo [HINT] Run Install-File.bat or Install_Missing_Tools.bat to restore tools.
    >>"%LOG_FILE%" echo [FATAL] %date% %time% - Missing runtime\python.exe
    echo.
    pause
    exit /b 1
)

if not exist "%PROGRAM_PY%" (
    color 0C
    echo [FATAL] Core controller file not found: "%PROGRAM_PY%"
    >>"%LOG_FILE%" echo [FATAL] %date% %time% - Missing Program.py
    echo.
    pause
    exit /b 1
)

echo [INFO] Booting RVC WebUI on Port: %RVC_PORT%...
echo [INFO] The WebUI will be available at: http://localhost:%RVC_PORT%
echo =====================================================================
echo.
>>"%LOG_FILE%" echo [LAUNCH] %date% %time% - Starting RVC Server on port %RVC_PORT%...

"%PYTHON_EXE%" -u "%PROGRAM_PY%" --port %RVC_PORT% %*
set "EXIT_CODE=%errorlevel%"
>>"%LOG_FILE%" echo [EXIT] %date% %time% - Exited with code %EXIT_CODE%

echo.
echo [INFO] Server Process Terminated with code %EXIT_CODE%.
if not "%EXIT_CODE%"=="0" (
    echo [HINT] If any library or tool is missing, run Install-File.bat or Install_Missing_Tools.bat first.
)
pause
exit /b %EXIT_CODE%

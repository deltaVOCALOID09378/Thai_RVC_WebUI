@echo off
REM ==============================================================================
REM 1. Date     : 27/12/2569 BE (27 December 2026 CE)
REM 2. File     : Start-The-Program.bat
REM 3. Version  : 3.4
REM 4. Credits  : Made And Checked By DELTA SYNTH [Patiphat Wongyai] & All Code Agentic AI Engine
REM               Original by "RVC-Project"
REM 5. Location : Start-The-Program.bat (Project Root Directory)
REM 6. Changes  :
REM    - v3.0: Fix stale %errorlevel% inside parenthesized if-block after calling
REM            Install-File.bat, pass ROOT_DIR via env to Python repair snippet,
REM            guard empty PTH_FILE, and log startup/fatal events.
REM    - v3.1: Align quick-repair with Install-File.bat v2.5.
REM    - v3.2: Align quick-repair with Install-File.bat v2.6: remove --ignore-installed
REM            from binary C-extension packages (numpy, ml_dtypes) to prevent
REM            [WinError 5] Access is denied on .pyd files, add --no-warn-script-location
REM            + PIP_WARN_SCRIPT_LOCATION=0, and tighten httpx>=0.27.0,<0.28.0 + h11>=0.16.0.
REM ==============================================================================

setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

title DELTA SYNTH - RVC WebUI Server (Port 9378)

if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs" >nul 2>&1
if not exist "%ROOT_DIR%\logs\session_backups" mkdir "%ROOT_DIR%\logs\session_backups" >nul 2>&1
set "LOG_FILE=%ROOT_DIR%\logs\start_the_program.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Launching Start-The-Program.bat (v3.4)

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_WARN_SCRIPT_LOCATION=0"
set "GRADIO_ANALYTICS_ENABLED=False"
set "GRADIO_WATCH_DIRS="
set "NO_PROXY=localhost,127.0.0.1,0.0.0.0,::1"
set "no_proxy=localhost,127.0.0.1,0.0.0.0,::1"
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
set "PATH=%ROOT_DIR%\runtime\bin;%ROOT_DIR%;%ROOT_DIR%\runtime;%ROOT_DIR%\runtime\Scripts;%PATH%"

set "PYTHON_EXE=%ROOT_DIR%\runtime\python.exe"
set "PTH_FILE="
set "PTH_ZIP="
if exist "%ROOT_DIR%\runtime\python310._pth" (
    set "PTH_FILE=%ROOT_DIR%\runtime\python310._pth"
    set "PTH_ZIP=python310.zip"
)
if not defined PTH_FILE if exist "%ROOT_DIR%\runtime\python312._pth" (
    set "PTH_FILE=%ROOT_DIR%\runtime\python312._pth"
    set "PTH_ZIP=python312.zip"
)
set "PROGRAM_PY=%ROOT_DIR%\Program.py"
set "INSTALLER_BAT=%ROOT_DIR%\Install-File.bat"
set "RVC_PORT=9378"

echo =====================================================================
echo   Starting DELTA SYNTH RVC WebUI Server (v3.4)...
echo   High-Performance Mode ^| All-Day Persistent Session
echo =====================================================================
echo [INFO] Project Directory: "%ROOT_DIR%"

if not exist "%PYTHON_EXE%" (
    color 0C
    echo [FATAL] Embedded Python runtime not found: "%PYTHON_EXE%"
    echo Please ensure this file is in the Thai_RVC_WebUI root directory.
    >>"%LOG_FILE%" echo [FATAL] %date% %time% - Missing "%PYTHON_EXE%"
    echo.
    pause
    endlocal
    exit /b 1
)

if not exist "%PROGRAM_PY%" (
    color 0C
    echo [FATAL] Core server file not found: "%PROGRAM_PY%"
    >>"%LOG_FILE%" echo [FATAL] %date% %time% - Missing "%PROGRAM_PY%"
    echo.
    pause
    endlocal
    exit /b 1
)

REM ------------------------------------------------------------------------------
REM Guard Embedded Python .pth (ensures site-packages and project root stay active)
REM ------------------------------------------------------------------------------
if defined PTH_FILE if exist "%PTH_FILE%" (
    findstr /B /C:"import site" "%PTH_FILE%" >nul 2>&1
    if errorlevel 1 (
        echo [INFO] Repairing embedded runtime ._pth configuration ^(%PTH_ZIP%^)...
        > "%PTH_FILE%" echo %PTH_ZIP%
        >> "%PTH_FILE%" echo .
        >> "%PTH_FILE%" echo ..
        >> "%PTH_FILE%" echo Lib\site-packages
        >> "%PTH_FILE%" echo import site
    )
)

REM ------------------------------------------------------------------------------
REM Pre-flight Health Check (prevents pkg_resources / NumPy 2 / PyAV startup crashes)
REM ------------------------------------------------------------------------------
echo [INFO] Running pre-flight library check (per AGENTS.md R-AGT-02 compliance).
"%PYTHON_EXE%" -c "import pkg_resources, numpy, numba, librosa, gradio, av, torch, faiss, fairseq; assert hasattr(pkg_resources, 'resource_filename'); assert int(numpy.__version__.split('.')[0]) < 2" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] Missing or incompatible core libraries detected.
    echo [INFO] Applying automatic quick repair ^(setuptools^<81, backports.tarfile, numpy==1.26.4, ml_dtypes, PyAV^)...
    >>"%LOG_FILE%" echo [REPAIR] %date% %time% - Running automatic quick repair...
    "%PYTHON_EXE%" -c "import os, pathlib, shutil; sp=pathlib.Path(os.environ['ROOT_DIR'])/'runtime'/'Lib'/'site-packages'; [shutil.rmtree(d,True) for d in sp.glob('~*')] if sp.is_dir() else None; [shutil.rmtree(d,True) for d in sp.glob('*.dist-info') if not (d/'METADATA').is_file() or not (d/'RECORD').is_file()] if sp.is_dir() else None" >>"%LOG_FILE%" 2>&1
    "%PYTHON_EXE%" -m pip --version >>"%LOG_FILE%" 2>&1
    if errorlevel 1 "%PYTHON_EXE%" -m ensurepip --upgrade >>"%LOG_FILE%" 2>&1
    "%PYTHON_EXE%" -m pip install --no-warn-script-location --no-cache-dir --prefer-binary --upgrade-strategy only-if-needed "setuptools>=77.0.3,<81" "backports.tarfile>=1.2.0" >>"%LOG_FILE%" 2>&1
    if errorlevel 1 "%PYTHON_EXE%" -m pip install --no-warn-script-location --no-cache-dir --ignore-installed --no-deps --prefer-binary "setuptools>=77.0.3,<81" "backports.tarfile>=1.2.0" >>"%LOG_FILE%" 2>&1
    "%PYTHON_EXE%" -m pip install --no-warn-script-location --prefer-binary --upgrade-strategy only-if-needed "numpy==1.26.4" "ml_dtypes>=0.5.4,<0.6.0" "httpx>=0.27.0,<0.28.0" "h11>=0.16.0" >>"%LOG_FILE%" 2>&1
    "%PYTHON_EXE%" -m pip install --no-warn-script-location --only-binary=:all: "av>=12.0.0,<16" >>"%LOG_FILE%" 2>&1

    "%PYTHON_EXE%" -c "import pkg_resources, numpy, numba, librosa, gradio, av, torch, faiss, fairseq; assert hasattr(pkg_resources, 'resource_filename'); assert int(numpy.__version__.split('.')[0]) < 2" >nul 2>&1
    if errorlevel 1 goto :run_installer
    echo [OK] Quick repair succeeded!
)

echo [INFO] Core Files Validated. Booting Server on Port: %RVC_PORT%...
echo [INFO] The WebUI will be available at: http://localhost:%RVC_PORT%
echo =====================================================================
echo.
>>"%LOG_FILE%" echo [LAUNCH] %date% %time% - Starting RVC Server on port %RVC_PORT%...

"%PYTHON_EXE%" -u "%PROGRAM_PY%" --port %RVC_PORT% %*
set "EXIT_CODE=%errorlevel%"
>>"%LOG_FILE%" echo [EXIT] %date% %time% - Exited with code %EXIT_CODE%

echo.
echo [INFO] Server Process Terminated with code %EXIT_CODE%.
pause
endlocal & exit /b %EXIT_CODE%

:run_installer
echo [WARNING] Quick repair was not enough. Checking for Install-File.bat...
if exist "%INSTALLER_BAT%" (
    echo [INFO] Running Install-File.bat automatically...
    >>"%LOG_FILE%" echo [INSTALL] %date% %time% - Running Install-File.bat...
    call "%INSTALLER_BAT%"
    set "INST_CODE=%errorlevel%"
    >>"%LOG_FILE%" echo [INSTALL-END] %date% %time% - Install-File.bat exited with code %INST_CODE%
    endlocal & exit /b %INST_CODE%
)
color 0C
echo [FATAL] Core libraries are still missing and Install-File.bat was not found.
echo Please place Install-File.bat in "%ROOT_DIR%" and run it first.
>>"%LOG_FILE%" echo [FATAL] %date% %time% - Core libraries missing and Install-File.bat not found.
echo.
pause
endlocal & exit /b 1

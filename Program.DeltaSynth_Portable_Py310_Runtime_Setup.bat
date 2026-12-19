@echo off
chcp 65001 >nul
REM AGENTS.md Rule 21: Standardized execution log
if not exist "%~dp0logs" mkdir "%~dp0logs" >nul 2>&1
set "LOG_FILE=%~dp0logs\Program.DeltaSynth_Portable_Py310_Runtime_Setup.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running Program.DeltaSynth_Portable_Py310_Runtime_Setup.bat
REM ============================================================================
REM  FILE IDENTIFICATION CARD
REM  1. Date (BE / CE) : 10/12/2569 (10/12/2026)
REM  2. File Name      : Program.DeltaSynth_Portable_Py310_Runtime_Setup.bat
REM  3. Version        : 1.0
REM  4. Credits        : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
REM                      [ Original by DELTA SYNTH ]
REM  5. Target Path    : <ProjectRoot>\Program.DeltaSynth_Portable_Py310_Runtime_Setup.bat
REM  6. Description    : Portable Python 3.10.11 (64-bit Embeddable) downloader,
REM                      pip bootstrapper, python310._pth patcher, and DirectML
REM                      readiness configurator targeting <ProjectRoot>\runtime.
REM ============================================================================

setlocal EnableExtensions EnableDelayedExpansion
title DELTA SYNTH - Portable Python 3.10.11 x64 Runtime Setup for DirectML (v1.0)

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"

set "WORK_DIR=%SCRIPT_DIR%"
if not "%~1"=="" (
    if exist "%~1\*" (
        set "WORK_DIR=%~f1"
    ) else (
        set "WORK_DIR=%~dp1"
        if "!WORK_DIR:~-1!"=="\" set "WORK_DIR=!WORK_DIR:~0,-1!"
    )
)

REM Core paths localized inside the target runtime Python directory
set "RUNTIME_DIR=%WORK_DIR%\runtime"
set "PYTHON_EXE=%RUNTIME_DIR%\python.exe"
set "PTH_FILE=%RUNTIME_DIR%\python310._pth"
set "SETUP_CACHE=%RUNTIME_DIR%\setup_cache"
set "PIP_CACHE_DIR=%SETUP_CACHE%\pip_cache"
set "PY_ZIP_FILE=%SETUP_CACHE%\python-3.10.11-embed-amd64.zip"
set "GET_PIP_FILE=%SETUP_CACHE%\get-pip.py"
set "CONSTRAINTS_FILE=%RUNTIME_DIR%\directml_constraints.txt"
set "ACTIVATE_BAT=%RUNTIME_DIR%\activate_runtime.bat"

REM Official upstream URLs
set "PY_EMBED_URL=https://www.python.org/ftp/python/3.10.11/python-3.10.11-embed-amd64.zip"
set "GET_PIP_PRIMARY_URL=https://bootstrap.pypa.io/get-pip.py"
set "GET_PIP_FALLBACK_URL=https://bootstrap.pypa.io/pip/3.10/get-pip.py"

REM Verified zero-conflict DirectML dependency versions for Python 3.10 x64
set "VER_TORCH=2.4.1"
set "VER_VISION=0.19.1"
set "VER_AUDIO=2.4.1"
set "VER_DML=0.2.5.dev240914"
set "VER_NUMPY=1.26.4"
set "TUNE_THREADS=2"

:MAIN_MENU
call :REFRESH_STATUS
cls
echo ============================================================================
echo   DELTA SYNTH - PORTABLE PYTHON 3.10.11 x64 RUNTIME SETUP (DIRECTML EDITION)
echo ============================================================================
echo   Target Project Dir : %WORK_DIR%
echo   Target Runtime Dir : %RUNTIME_DIR%
echo   Download Cache Dir : %SETUP_CACHE%
echo   Runtime Status     : %RUNTIME_STATUS%
echo   VC++ x64 Runtime   : %VCREDIST_STATUS%
echo ============================================================================
echo   [1] Setup Python 3.10.11 + pip (Core)   - Download, Extract, Patch, pip
echo   [2] Setup All-in-One (+ torch-directml) - Option [1] + DirectML Stack
echo   [3] Repair Existing runtime + pip       - Fix python310._pth and pip only
echo   [4] Verify runtime\python.exe Readiness - Audit 64-bit, pip, site, DirectML
echo   [5] Backup and Reset runtime Folder     - Move runtime to timestamped backup
echo ----------------------------------------------------------------------------
echo   [Q] Quit
echo ============================================================================
set "USER_CHOICE="
set /p "USER_CHOICE=Select an option [1-5, Q]: "

if /i "%USER_CHOICE%"=="1" (
    set "INSTALL_DIRECTML=0"
    goto :TASK_FULL_SETUP
)
if /i "%USER_CHOICE%"=="2" (
    set "INSTALL_DIRECTML=1"
    goto :TASK_FULL_SETUP
)
if /i "%USER_CHOICE%"=="3" goto :TASK_REPAIR_ONLY
if /i "%USER_CHOICE%"=="4" goto :TASK_VERIFY
if /i "%USER_CHOICE%"=="5" goto :TASK_BACKUP_RESET
if /i "%USER_CHOICE%"=="Q" goto :END_SCRIPT

echo [WARN] Invalid selection. Please enter a valid option.
pause
goto :MAIN_MENU

:REFRESH_STATUS
set "RUNTIME_STATUS=[NOT INSTALLED]"
if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" --version >"%TEMP%\ds_py310_stat.tmp" 2>&1
    if not errorlevel 1 (
        set /p "FOUND_VER="<"%TEMP%\ds_py310_stat.tmp"
        set "RUNTIME_STATUS=[INSTALLED] !FOUND_VER!"
    ) else (
        set "RUNTIME_STATUS=[BROKEN - Repair or Reset Required]"
    )
    if exist "%TEMP%\ds_py310_stat.tmp" del /q "%TEMP%\ds_py310_stat.tmp" >nul 2>&1
)

if exist "%SystemRoot%\System32\vcruntime140_1.dll" (
    set "VCREDIST_STATUS=[OK] vcruntime140_1.dll detected"
) else (
    set "VCREDIST_STATUS=[MISSING] Install Microsoft Visual C++ 2015-2022 x64"
)
exit /b 0

:ENSURE_DIRS
if not exist "%RUNTIME_DIR%" mkdir "%RUNTIME_DIR%" >nul 2>&1
if not exist "%RUNTIME_DIR%\Lib" mkdir "%RUNTIME_DIR%\Lib" >nul 2>&1
if not exist "%RUNTIME_DIR%\Lib\site-packages" mkdir "%RUNTIME_DIR%\Lib\site-packages" >nul 2>&1
if not exist "%RUNTIME_DIR%\Scripts" mkdir "%RUNTIME_DIR%\Scripts" >nul 2>&1
if not exist "%SETUP_CACHE%" mkdir "%SETUP_CACHE%" >nul 2>&1
if not exist "%PIP_CACHE_DIR%" mkdir "%PIP_CACHE_DIR%" >nul 2>&1
exit /b 0

:DOWNLOAD_FILE
set "DL_URL=%~1"
set "DL_DEST=%~2"
set "DL_MIN_BYTES=%~3"

if exist "%DL_DEST%" (
    for %%S in ("%DL_DEST%") do set "EXISTING_SIZE=%%~zS"
    if !EXISTING_SIZE! GEQ %DL_MIN_BYTES% (
        echo [OK] Using verified cached file: "%DL_DEST%"
        exit /b 0
    )
    echo [WARN] Removing incomplete cached file: "%DL_DEST%"
    del /q "%DL_DEST%" >nul 2>&1
)

echo [INFO] Downloading from: %DL_URL%
echo [INFO] Destination     : "%DL_DEST%"

where curl.exe >nul 2>&1
if not errorlevel 1 (
    curl.exe -fL --retry 3 --retry-delay 2 --connect-timeout 20 -o "%DL_DEST%" "%DL_URL%"
    if not errorlevel 1 (
        if exist "%DL_DEST%" (
            for %%S in ("%DL_DEST%") do set "DL_SIZE=%%~zS"
            if !DL_SIZE! GEQ %DL_MIN_BYTES% (
                echo [OK] Download succeeded via curl.exe ^(!DL_SIZE! bytes^).
                exit /b 0
            )
        )
    )
    echo [WARN] curl.exe transfer incomplete. Falling back to PowerShell...
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%DL_URL%' -OutFile '%DL_DEST%' -UseBasicParsing"
if errorlevel 1 (
    echo [ERROR] Download failed for: %DL_URL%
    if exist "%DL_DEST%" del /q "%DL_DEST%" >nul 2>&1
    exit /b 1
)

if exist "%DL_DEST%" (
    for %%S in ("%DL_DEST%") do set "DL_SIZE=%%~zS"
    if !DL_SIZE! GEQ %DL_MIN_BYTES% (
        echo [OK] Download succeeded via PowerShell ^(!DL_SIZE! bytes^).
        exit /b 0
    )
)

echo [ERROR] Downloaded file size validation failed: "%DL_DEST%"
if exist "%DL_DEST%" del /q "%DL_DEST%" >nul 2>&1
exit /b 1

:EXTRACT_PYTHON_ZIP
echo [INFO] Extracting Python 3.10.11 x64 embeddable archive into "%RUNTIME_DIR%" ...
where tar.exe >nul 2>&1
if not errorlevel 1 (
    tar.exe -xf "%PY_ZIP_FILE%" -C "%RUNTIME_DIR%"
    if not errorlevel 1 (
        if exist "%PYTHON_EXE%" (
            echo [OK] Extraction completed via tar.exe.
            exit /b 0
        )
    )
    echo [WARN] tar.exe extraction failed. Falling back to PowerShell Expand-Archive...
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -Path '%PY_ZIP_FILE%' -DestinationPath '%RUNTIME_DIR%' -Force"
if errorlevel 1 (
    echo [ERROR] Failed to extract "%PY_ZIP_FILE%".
    exit /b 1
)
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Extraction finished, but "%PYTHON_EXE%" is missing.
    exit /b 1
)
echo [OK] Extraction completed via PowerShell.
exit /b 0

:PATCH_PTH_FILE
echo [INFO] Configuring "%PTH_FILE%" for site-packages and project-root imports...
(
    echo python310.zip
    echo .
    echo ..
    echo Lib\site-packages
    echo import site
) > "%PTH_FILE%"
if errorlevel 1 (
    echo [ERROR] Unable to write "%PTH_FILE%".
    exit /b 1
)
echo [OK] Patched python310._pth successfully.
exit /b 0

:BOOTSTRAP_PIP
echo [INFO] Bootstrapping pip into "%RUNTIME_DIR%" ...
call :DOWNLOAD_FILE "%GET_PIP_PRIMARY_URL%" "%GET_PIP_FILE%" 1000000
if errorlevel 1 (
    echo [WARN] Primary get-pip.py download failed. Trying Python 3.10 archive URL...
    call :DOWNLOAD_FILE "%GET_PIP_FALLBACK_URL%" "%GET_PIP_FILE%" 1000000
    if errorlevel 1 exit /b 1
)

"%PYTHON_EXE%" "%GET_PIP_FILE%" --no-warn-script-location --cache-dir "%PIP_CACHE_DIR%"
if errorlevel 1 (
    echo [WARN] Primary get-pip.py execution failed. Retrying with Python 3.10 archive get-pip.py...
    if exist "%GET_PIP_FILE%" del /q "%GET_PIP_FILE%" >nul 2>&1
    call :DOWNLOAD_FILE "%GET_PIP_FALLBACK_URL%" "%GET_PIP_FILE%" 1000000
    if errorlevel 1 exit /b 1
    "%PYTHON_EXE%" "%GET_PIP_FILE%" --no-warn-script-location --cache-dir "%PIP_CACHE_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to install pip into "%RUNTIME_DIR%".
        exit /b 1
    )
)

echo [INFO] Installing wheel and setuptools for portable package builds...
"%PYTHON_EXE%" -m pip install --upgrade --no-warn-script-location --cache-dir "%PIP_CACHE_DIR%" setuptools wheel
if errorlevel 1 (
    echo [ERROR] Failed to install setuptools and wheel.
    exit /b 1
)
echo [OK] pip, setuptools, and wheel are ready.
exit /b 0

:WRITE_DIRECTML_HELPERS
echo [INFO] Generating DirectML constraint lock and portable activation helper...
(
    echo # DELTA SYNTH - Locked Versions for Python 3.10.11 x64 + torch-directml
    echo torch==%VER_TORCH%
    echo torchvision==%VER_VISION%
    echo torchaudio==%VER_AUDIO%
    echo torch-directml==%VER_DML%
    echo numpy==%VER_NUMPY%
) > "%CONSTRAINTS_FILE%"

(
    echo @echo off
    echo REM ============================================================================
    echo REM  DELTA SYNTH - Portable Python 3.10.11 DirectML Runtime Activator
    echo REM  Call this script before running Python or pip commands in this project.
    echo REM ============================================================================
    echo set "DS_RUNTIME=%%~dp0"
    echo if "%%DS_RUNTIME:~-1%%"=="\" set "DS_RUNTIME=%%DS_RUNTIME:~0,-1%%"
    echo set "PATH=%%DS_RUNTIME%%;%%DS_RUNTIME%%\Scripts;%%PATH%%"
    echo set "PYTHONUTF8=1"
    echo set "PYTHONNOUSERSITE=1"
    echo set "OMP_NUM_THREADS=%TUNE_THREADS%"
    echo set "MKL_NUM_THREADS=%TUNE_THREADS%"
    echo set "OPENBLAS_NUM_THREADS=%TUNE_THREADS%"
    echo set "NUMEXPR_NUM_THREADS=%TUNE_THREADS%"
    echo set "PIP_CONSTRAINT=%%DS_RUNTIME%%\directml_constraints.txt"
    echo echo [OK] Activated DELTA SYNTH Portable Python 3.10.11 DirectML Runtime.
) > "%ACTIVATE_BAT%"

echo [OK] Created "%CONSTRAINTS_FILE%"
echo [OK] Created "%ACTIVATE_BAT%"
exit /b 0

:INSTALL_DIRECTML_STACK
echo.
echo [STEP] Installing zero-conflict PyTorch + torch-directml stack into runtime...
"%PYTHON_EXE%" -m pip install --no-warn-script-location --cache-dir "%PIP_CACHE_DIR%" --constraint "%CONSTRAINTS_FILE%" numpy==%VER_NUMPY% torch==%VER_TORCH% torchvision==%VER_VISION% torchaudio==%VER_AUDIO% torch-directml==%VER_DML% onnxruntime-directml
if errorlevel 1 (
    echo [ERROR] DirectML stack installation failed.
    exit /b 1
)
echo [OK] PyTorch + torch-directml stack installed successfully.
exit /b 0

:TASK_FULL_SETUP
echo.
if exist "%PYTHON_EXE%" (
    echo [WARN] Existing portable Python detected at "%RUNTIME_DIR%".
    set "OVERWRITE_ANS="
    set /p "OVERWRITE_ANS=Backup existing runtime before fresh setup? [Y=Backup, N=In-Place Update, C=Cancel]: "
    if /i "!OVERWRITE_ANS!"=="C" goto :MAIN_MENU
    if /i "!OVERWRITE_ANS!"=="Y" (
        call :DO_BACKUP_RUNTIME
        if errorlevel 1 (
            pause
            goto :MAIN_MENU
        )
    )
)

call :ENSURE_DIRS

echo.
echo [STEP 1/5] Downloading Python 3.10.11 64-bit Embeddable Package...
call :DOWNLOAD_FILE "%PY_EMBED_URL%" "%PY_ZIP_FILE%" 5000000
if errorlevel 1 (
    pause
    goto :MAIN_MENU
)

echo.
echo [STEP 2/5] Extracting archive into "%RUNTIME_DIR%" ...
call :EXTRACT_PYTHON_ZIP
if errorlevel 1 (
    pause
    goto :MAIN_MENU
)

echo.
echo [STEP 3/5] Patching python310._pth for full site-packages support...
call :PATCH_PTH_FILE
if errorlevel 1 (
    pause
    goto :MAIN_MENU
)

echo.
echo [STEP 4/5] Installing pip, setuptools, and wheel...
call :BOOTSTRAP_PIP
if errorlevel 1 (
    pause
    goto :MAIN_MENU
)

echo.
echo [STEP 5/5] Writing DirectML constraints and activation helper...
call :WRITE_DIRECTML_HELPERS

if "%INSTALL_DIRECTML%"=="1" (
    call :INSTALL_DIRECTML_STACK
    if errorlevel 1 (
        pause
        goto :MAIN_MENU
    )
)

echo.
call :RUN_VERIFICATION
pause
goto :MAIN_MENU

:TASK_REPAIR_ONLY
echo.
if not exist "%PYTHON_EXE%" (
    echo [ERROR] "%PYTHON_EXE%" does not exist. Run Option [1] or [2] first.
    pause
    goto :MAIN_MENU
)
call :ENSURE_DIRS
call :PATCH_PTH_FILE
if errorlevel 1 (
    pause
    goto :MAIN_MENU
)
call :BOOTSTRAP_PIP
if errorlevel 1 (
    pause
    goto :MAIN_MENU
)
call :WRITE_DIRECTML_HELPERS
call :RUN_VERIFICATION
pause
goto :MAIN_MENU

:TASK_VERIFY
echo.
if not exist "%PYTHON_EXE%" (
    echo [ERROR] "%PYTHON_EXE%" not found. Run Option [1] first.
    pause
    goto :MAIN_MENU
)
call :RUN_VERIFICATION
pause
goto :MAIN_MENU

:RUN_VERIFICATION
echo ============================================================================
echo   VERIFICATION AUDIT FOR PORTABLE PYTHON 3.10.11 DIRECTML RUNTIME
echo ============================================================================
if not exist "%SystemRoot%\System32\vcruntime140_1.dll" (
    echo [WARN] vcruntime140_1.dll not found in System32.
    echo [WARN] PyTorch and torch-directml require Visual C++ 2015-2022 Redistributable x64.
) else (
    echo [OK] Visual C++ x64 Runtime detected.
)

set "PYTHONNOUSERSITE=1"
"%PYTHON_EXE%" -c "import sys, struct, site; v=sys.version_info; b=struct.calcsize('P')*8; print('[OK] Python     :', sys.executable); print('[OK] Version    :', str(v[0])+'.'+str(v[1])+'.'+str(v[2]), '('+str(b)+'-bit)'); print('[OK] Site-Pkgs  :', site.getsitepackages()); raise SystemExit(0 if (v[:2]==(3,10) and b==64) else 2)"
if errorlevel 1 (
    echo [ERROR] Python architecture or version check failed.
    exit /b 1
)

"%PYTHON_EXE%" -m pip --version
if errorlevel 1 (
    echo [ERROR] pip verification failed.
    exit /b 1
)

"%PYTHON_EXE%" -m pip check
if errorlevel 1 (
    echo [WARN] pip check found dependency warnings above.
) else (
    echo [OK] pip check passed with ZERO conflicts.
)

"%PYTHON_EXE%" -c "import importlib.util; has_dml=importlib.util.find_spec('torch_directml') is not None; print('[INFO] torch-directml installed:', has_dml); exec('import torch, torch_directml; avail=torch_directml.is_available(); print(\"[OK] DirectML available:\", avail); d=torch_directml.device(0) if avail else None; print(\"[OK] DirectML device   :\", torch_directml.device_name(0) if (avail and hasattr(torch_directml, \"device_name\")) else \"N/A\")') if has_dml else print('[INFO] Run Option [2] or Program.DeltaSynth_DirectML_RX550_Setup.bat to install torch-directml.')"
echo ============================================================================
exit /b 0

:TASK_BACKUP_RESET
echo.
if not exist "%RUNTIME_DIR%" (
    echo [INFO] No runtime folder exists at "%RUNTIME_DIR%". Nothing to backup.
    pause
    goto :MAIN_MENU
)
set "CONFIRM_BK="
set /p "CONFIRM_BK=Move existing runtime folder to a timestamped backup? [Y/N]: "
if /i not "%CONFIRM_BK%"=="Y" goto :MAIN_MENU
call :DO_BACKUP_RUNTIME
pause
goto :MAIN_MENU

:DO_BACKUP_RUNTIME
set "STAMP=old"
for /f "delims=" %%T in ('powershell -NoProfile -Command "Get-Date -Format 'yyyyMMdd_HHmmss'" 2^>nul') do set "STAMP=%%T"
set "BACKUP_DIR=%WORK_DIR%\runtime_backup_%STAMP%"
echo [INFO] Moving "%RUNTIME_DIR%" to "%BACKUP_DIR%" ...
move "%RUNTIME_DIR%" "%BACKUP_DIR%" >nul
if errorlevel 1 (
    echo [ERROR] Failed to move runtime folder. Close any running python.exe processes first.
    exit /b 1
)
echo [OK] Backup completed: "%BACKUP_DIR%"
exit /b 0

:END_SCRIPT
echo Exiting DELTA SYNTH Portable Python 3.10.11 Runtime Setup.
endlocal
exit /b 0

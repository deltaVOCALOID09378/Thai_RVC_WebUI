@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

:: ==============================================================================
:: 1. Date     : 27/12/2569 BE (27 December 2026 CE)
:: 2. File     : update_runtime.bat
:: 3. Version  : 1.3 (Portable Python, Pip, Runtime Bin & Multi-GPU Manager)
:: 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
::               Original by DELTA SYNTH
:: 5. Location : update_runtime.bat (Project Root Directory)
:: 6. Purpose  : Manage portable Python versions (3.10.11 / 3.12.8 / 3.12.10),
::               pip upgrades, unified requirements.txt sync, ONNX backend swap,
::               and runtime\bin tool verification with persistent logging.
:: ==============================================================================

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

set "RUNTIME_DIR=%ROOT_DIR%\runtime"
set "RUNTIME_BIN=%RUNTIME_DIR%\bin"
set "PYTHON_EXE=%RUNTIME_DIR%\python.exe"
set "REQ_FILE=%ROOT_DIR%\requirements.txt"
set "LOG_DIR=%ROOT_DIR%\logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%" >nul 2>&1
set "LOG_FILE=%LOG_DIR%\update_runtime.log"

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_WARN_SCRIPT_LOCATION=0"
set "PATH=%RUNTIME_BIN%;%ROOT_DIR%;%RUNTIME_DIR%;%RUNTIME_DIR%\Scripts;%PATH%"

>>"%LOG_FILE%" echo ==============================================================================
>>"%LOG_FILE%" echo [START] %date% %time% - Launching update_runtime.bat (v1.3)

:MENU
cls
title DELTA SYNTH - Portable Runtime Manager (v1.3)
echo ==============================================================================
echo   DELTA SYNTH - Portable Runtime ^& Multi-Hardware Backend Manager (v1.3)
echo ==============================================================================
echo   Target Runtime   : %RUNTIME_DIR%
echo   Consolidated Bin : %RUNTIME_BIN%
echo   Requirements     : %REQ_FILE%
echo   Log File         : %LOG_FILE%
echo ==============================================================================
echo.
echo   [1] Upgrade pip, setuptools (^<81), wheel in runtime\python.exe
echo   [2] Download ^& install Python 3.10.11 Embeddable (64-bit) into runtime\
echo   [3] Download ^& install Python 3.12.8 Embeddable (64-bit) into runtime\
echo   [4] Download ^& install Python 3.12.10 Embeddable (64-bit) into runtime\
echo   [5] Install / Sync unified packages from requirements.txt
echo   [6] Switch ONNX Backend (CPU / AMD DirectML / NVIDIA CUDA / Intel OpenVINO)
echo   [7] Full Hardware ^& Runtime Check (CPU, GPUs, runtime\bin, Providers)
echo   [0] Exit
echo.
set "CHOICE="
set /p "CHOICE=Select an option [0-7]: "

if "%CHOICE%"=="1" goto UPGRADE_PIP
if "%CHOICE%"=="2" set "PY_VER=3.10.11" & goto INSTALL_PYTHON
if "%CHOICE%"=="3" set "PY_VER=3.12.8" & goto INSTALL_PYTHON
if "%CHOICE%"=="4" set "PY_VER=3.12.10" & goto INSTALL_PYTHON
if "%CHOICE%"=="5" goto INSTALL_REQS
if "%CHOICE%"=="6" goto BACKEND_MENU
if "%CHOICE%"=="7" goto CHECK_RUNTIME
if "%CHOICE%"=="0" (
    >>"%LOG_FILE%" echo [EXIT] %date% %time% - Closed update_runtime.bat
    endlocal
    exit /b 0
)
goto MENU

:BACKEND_MENU
cls
echo ==============================================================================
echo   Select ONNX Execution Backend (Swaps cleanly to prevent conflicts)
echo ==============================================================================
echo   [1] CPU Only (Universal - any desktop, laptop, or fallback mode)
echo   [2] DirectML (Windows AMD Radeon RX / Intel / NVIDIA via DX12, PCIe/USB)
echo   [3] NVIDIA CUDA GPU (onnxruntime-gpu)
echo   [4] Intel OpenVINO (Intel Arc / Iris Xe / UHD)
echo   [0] Back to Main Menu
echo.
set "B_CHOICE="
set /p "B_CHOICE=Select backend [0-4]: "

if not exist "%PYTHON_EXE%" (
    echo [ERROR] %PYTHON_EXE% not found. Install Python first.
    >>"%LOG_FILE%" echo [ERROR] %date% %time% - Missing %PYTHON_EXE% during backend switch
    pause
    goto MENU
)
if "%B_CHOICE%"=="0" goto MENU
if "%B_CHOICE%"=="1" set "TARGET_ORT=onnxruntime>=1.18.0" & goto APPLY_BACKEND
if "%B_CHOICE%"=="2" set "TARGET_ORT=onnxruntime-directml" & goto APPLY_BACKEND
if "%B_CHOICE%"=="3" set "TARGET_ORT=onnxruntime-gpu" & goto APPLY_BACKEND
if "%B_CHOICE%"=="4" set "TARGET_ORT=onnxruntime-openvino" & goto APPLY_BACKEND
goto BACKEND_MENU

:APPLY_BACKEND
echo.
echo [INFO] Removing conflicting onnxruntime packages...
>>"%LOG_FILE%" echo [INFO] %date% %time% - Switching ONNX backend to %TARGET_ORT%
"%PYTHON_EXE%" -m pip uninstall -y onnxruntime onnxruntime-directml onnxruntime-gpu onnxruntime-openvino >>"%LOG_FILE%" 2>&1
echo [INFO] Installing %TARGET_ORT% ...
"%PYTHON_EXE%" -m pip install "%TARGET_ORT%" --prefer-binary --no-warn-script-location >>"%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [ERROR] Failed to install %TARGET_ORT%. Check logs\update_runtime.log.
    >>"%LOG_FILE%" echo [ERROR] %date% %time% - Backend install failed: %TARGET_ORT%
) else (
    echo [OK] Backend switched to %TARGET_ORT%.
    >>"%LOG_FILE%" echo [OK] %date% %time% - Backend switched to %TARGET_ORT%
)
pause
goto MENU

:INSTALL_PYTHON
echo.
echo [INFO] Preparing runtime directory for Python %PY_VER% (amd64)...
>>"%LOG_FILE%" echo [INFO] %date% %time% - Installing Python %PY_VER% into %RUNTIME_DIR%
if not exist "%RUNTIME_DIR%" mkdir "%RUNTIME_DIR%"
if not exist "%RUNTIME_BIN%" mkdir "%RUNTIME_BIN%"
set "PY_URL=https://www.python.org/ftp/python/%PY_VER%/python-%PY_VER%-embed-amd64.zip"
set "PY_ZIP=%TEMP%\python-%PY_VER%-embed-amd64.zip"

echo [INFO] Downloading %PY_URL% ...
powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "try { Invoke-WebRequest -Uri '%PY_URL%' -OutFile '%PY_ZIP%' -UseBasicParsing } catch { exit 1 }"
if errorlevel 1 (
    echo [ERROR] Download failed. Please check your internet connection.
    >>"%LOG_FILE%" echo [ERROR] %date% %time% - Failed downloading %PY_URL%
    pause
    goto MENU
)

echo [INFO] Extracting Python %PY_VER% into %RUNTIME_DIR% ...
powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "Expand-Archive -Path '%PY_ZIP%' -DestinationPath '%RUNTIME_DIR%' -Force"
if errorlevel 1 (
    echo [ERROR] Extraction failed.
    >>"%LOG_FILE%" echo [ERROR] %date% %time% - Failed extracting %PY_ZIP%
    del /q "%PY_ZIP%" 2>nul
    pause
    goto MENU
)
del /q "%PY_ZIP%" 2>nul

echo [INFO] Enabling site-packages and project root in ._pth file...
for %%F in ("%RUNTIME_DIR%\python*._pth") do (
    powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "$c = Get-Content '%%~fF'; $c = $c -replace '#import site', 'import site'; if ($c -notcontains '..') { $c = @($c[0], '.', '..', 'Lib\site-packages', 'import site') }; Set-Content -Path '%%~fF' -Value $c -Encoding ASCII"
)

echo [INFO] Installing pip via get-pip.py...
set "GET_PIP=%TEMP%\get-pip.py"
powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "try { Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile '%GET_PIP%' -UseBasicParsing } catch { exit 1 }"
if errorlevel 1 (
    echo [ERROR] Failed to download get-pip.py.
    >>"%LOG_FILE%" echo [ERROR] %date% %time% - Failed downloading get-pip.py
    pause
    goto MENU
)
"%PYTHON_EXE%" "%GET_PIP%" --no-warn-script-location >>"%LOG_FILE%" 2>&1
del /q "%GET_PIP%" 2>nul

echo [OK] Python %PY_VER% and pip are ready in %RUNTIME_DIR%.
>>"%LOG_FILE%" echo [OK] %date% %time% - Python %PY_VER% and pip ready
pause
goto MENU

:UPGRADE_PIP
echo.
if not exist "%PYTHON_EXE%" (
    echo [ERROR] %PYTHON_EXE% not found. Please run option [2], [3], or [4] first.
    pause
    goto MENU
)
echo [INFO] Upgrading pip, setuptools (^<81), and wheel...
>>"%LOG_FILE%" echo [INFO] %date% %time% - Upgrading pip, setuptools, wheel
"%PYTHON_EXE%" -m pip install --upgrade "pip>=24.0,<26.0" "setuptools>=77.0.3,<81" "wheel>=0.45.0,<0.46" "backports.tarfile>=1.2.0" --prefer-binary --no-warn-script-location >>"%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [WARNING] Pip upgrade returned warnings. Check logs\update_runtime.log.
) else (
    echo [OK] Upgrade complete.
)
pause
goto MENU

:INSTALL_REQS
echo.
if not exist "%PYTHON_EXE%" (
    echo [ERROR] %PYTHON_EXE% not found. Please run option [2], [3], or [4] first.
    pause
    goto MENU
)
if not exist "%REQ_FILE%" (
    echo [ERROR] %REQ_FILE% not found in project root.
    pause
    goto MENU
)
echo [INFO] Installing packages from unified %REQ_FILE% ...
>>"%LOG_FILE%" echo [INFO] %date% %time% - Installing unified requirements.txt
"%PYTHON_EXE%" -m pip install -r "%REQ_FILE%" --prefer-binary --upgrade-strategy only-if-needed --no-warn-script-location >>"%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [WARNING] Some packages returned warnings. Check logs\update_runtime.log.
) else (
    echo [OK] Package sync complete.
)
pause
goto MENU

:CHECK_RUNTIME
echo.
if not exist "%PYTHON_EXE%" (
    echo [ERROR] %PYTHON_EXE% not found.
    pause
    goto MENU
)
echo [INFO] Python ^& Pip:
"%PYTHON_EXE%" --version
"%PYTHON_EXE%" -m pip --version
echo.
echo [INFO] Checking consolidated media binaries in runtime\bin\:
if exist "%RUNTIME_BIN%\ffmpeg.exe" (
    echo   - ffmpeg.exe  : FOUND (%RUNTIME_BIN%\ffmpeg.exe)
) else (
    echo   - ffmpeg.exe  : NOT FOUND in runtime\bin\
)
if exist "%RUNTIME_BIN%\ffprobe.exe" (
    echo   - ffprobe.exe : FOUND (%RUNTIME_BIN%\ffprobe.exe)
) else (
    echo   - ffprobe.exe : NOT FOUND in runtime\bin\
)
echo.
echo [INFO] Checking numpy and hardware scanner:
"%PYTHON_EXE%" -c "import numpy; print('  - numpy:', numpy.__version__)" 2>nul || echo   - numpy: NOT INSTALLED
if exist "%ROOT_DIR%\scan_cpu_gpu.py" (
    "%PYTHON_EXE%" "%ROOT_DIR%\scan_cpu_gpu.py"
) else (
    "%PYTHON_EXE%" -c "import onnxruntime as ort; print('  - onnxruntime:', ort.__version__, ort.get_available_providers())" 2>nul || echo   - onnxruntime: NOT INSTALLED
)
pause
goto MENU

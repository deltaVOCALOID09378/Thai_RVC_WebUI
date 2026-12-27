@echo off
setlocal EnableExtensions EnableDelayedExpansion

:: ==============================================================================
:: 1. Date     : 27/12/2569 BE (27 December 2026 CE)
:: 2. File     : update_runtime.bat
:: 3. Version  : 1.1 (Portable Python, Pip & Multi-GPU Backend Manager)
:: 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
:: 5. Location : update_runtime.bat (Project Root Directory)
:: ==============================================================================

cd /d "%~dp0"
set "RUNTIME_DIR=%~dp0runtime"
set "PYTHON_EXE=%RUNTIME_DIR%\python.exe"
set "REQ_FILE=%~dp0requirements.txt"

:MENU
cls
echo ==============================================================================
echo   DELTA SYNTH - Portable Runtime ^& Multi-Hardware Backend Manager
echo ==============================================================================
echo   Target Directory : %RUNTIME_DIR%
echo   Requirements     : %REQ_FILE%
echo ==============================================================================
echo.
echo   [1] Upgrade pip, setuptools, wheel in existing runtime\python.exe
echo   [2] Download ^& install Python 3.10.11 Embeddable (64-bit) into runtime\
echo   [3] Download ^& install Python 3.12.8 Embeddable (64-bit) into runtime\
echo   [4] Install / Sync packages from requirements.txt (CPU Default)
echo   [5] Switch ONNX Backend (CPU / AMD DirectML / NVIDIA CUDA / Intel OpenVINO)
echo   [6] Full Hardware ^& Runtime Check (CPU, GPUs, PCIe/USB Devices, Providers)
echo   [0] Exit
echo.
set /p "CHOICE=Select an option [0-6]: "

if "%CHOICE%"=="1" goto UPGRADE_PIP
if "%CHOICE%"=="2" set "PY_VER=3.10.11" & goto INSTALL_PYTHON
if "%CHOICE%"=="3" set "PY_VER=3.12.8" & goto INSTALL_PYTHON
if "%CHOICE%"=="4" goto INSTALL_REQS
if "%CHOICE%"=="5" goto BACKEND_MENU
if "%CHOICE%"=="6" goto CHECK_RUNTIME
if "%CHOICE%"=="0" exit /b 0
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
set /p "B_CHOICE=Select backend [0-4]: "

if not exist "%PYTHON_EXE%" (
    echo [ERROR] %PYTHON_EXE% not found. Install Python first.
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
echo [INFO] Removing old onnxruntime packages to prevent conflicts...
"%PYTHON_EXE%" -m pip uninstall -y onnxruntime onnxruntime-directml onnxruntime-gpu onnxruntime-openvino
echo [INFO] Installing %TARGET_ORT% ...
"%PYTHON_EXE%" -m pip install "%TARGET_ORT%" --no-warn-script-location
echo [OK] Backend switched to %TARGET_ORT%.
pause
goto MENU

:INSTALL_PYTHON
echo.
echo [INFO] Preparing runtime directory for Python %PY_VER% (amd64)...
if not exist "%RUNTIME_DIR%" mkdir "%RUNTIME_DIR%"
set "PY_URL=https://www.python.org/ftp/python/%PY_VER%/python-%PY_VER%-embed-amd64.zip"
set "PY_ZIP=%TEMP%\python-%PY_VER%-embed-amd64.zip"

echo [INFO] Downloading %PY_URL% ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-WebRequest -Uri '%PY_URL%' -OutFile '%PY_ZIP%' -UseBasicParsing } catch { exit 1 }"
if errorlevel 1 (
    echo [ERROR] Download failed. Please check your internet connection.
    pause
    goto MENU
)

echo [INFO] Extracting Python %PY_VER% into %RUNTIME_DIR% ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -Path '%PY_ZIP%' -DestinationPath '%RUNTIME_DIR%' -Force"
if errorlevel 1 (
    echo [ERROR] Extraction failed.
    del /q "%PY_ZIP%" 2>nul
    pause
    goto MENU
)
del /q "%PY_ZIP%" 2>nul

echo [INFO] Enabling site-packages in ._pth file...
for %%F in ("%RUNTIME_DIR%\python*._pth") do (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$c = Get-Content '%%~fF'; $c = $c -replace '#import site', 'import site'; Set-Content -Path '%%~fF' -Value $c -Encoding ASCII"
)

echo [INFO] Installing pip via get-pip.py...
set "GET_PIP=%TEMP%\get-pip.py"
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile '%GET_PIP%' -UseBasicParsing } catch { exit 1 }"
if errorlevel 1 (
    echo [ERROR] Failed to download get-pip.py.
    pause
    goto MENU
)
"%PYTHON_EXE%" "%GET_PIP%" --no-warn-script-location
del /q "%GET_PIP%" 2>nul

echo [OK] Python %PY_VER% and pip are ready in %RUNTIME_DIR%.
pause
goto MENU

:UPGRADE_PIP
echo.
if not exist "%PYTHON_EXE%" (
    echo [ERROR] %PYTHON_EXE% not found. Please run option [2] or [3] first.
    pause
    goto MENU
)
echo [INFO] Upgrading pip, setuptools, and wheel...
"%PYTHON_EXE%" -m pip install --upgrade pip "setuptools>=77.0.3,<81" "wheel>=0.45.0,<0.46" --no-warn-script-location
echo [OK] Upgrade complete.
pause
goto MENU

:INSTALL_REQS
echo.
if not exist "%PYTHON_EXE%" (
    echo [ERROR] %PYTHON_EXE% not found. Please run option [2] or [3] first.
    pause
    goto MENU
)
if not exist "%REQ_FILE%" (
    echo [ERROR] %REQ_FILE% not found in project root.
    pause
    goto MENU
)
echo [INFO] Installing packages from %REQ_FILE% ...
"%PYTHON_EXE%" -m pip install -r "%REQ_FILE%" --no-warn-script-location
echo [OK] Package sync complete.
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
echo [INFO] Checking Display / PCIe / USB-Connected GPUs via Windows CIM:
powershell -NoProfile -Command "Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, AdapterRAM | Format-Table -AutoSize"
echo.
echo [INFO] Checking numpy and onnxruntime providers:
"%PYTHON_EXE%" -c "import numpy; print('numpy:', numpy.__version__)" 2>nul || echo numpy: NOT INSTALLED
"%PYTHON_EXE%" -c "import onnxruntime as ort; print('onnxruntime:', ort.__version__, ort.get_available_providers())" 2>nul || echo onnxruntime: NOT INSTALLED
pause
goto MENU
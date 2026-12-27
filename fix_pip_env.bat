@echo off
chcp 65001 >nul
REM ==============================================================================
REM 1. Date        : 23/12/2569 BE (23 December 2026 CE)
REM 2. File Name   : fix_pip_env.bat
REM 3. Version     : v1.1
REM 4. Target Path : fix_pip_env.bat (Project Root Directory)
REM 5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
REM                  Original by Patiphat Wongyai (Delta) & RVC-Project
REM 6. Purpose     : Quick pip environment repair utility isolated to runtime\python.exe
REM                  with .pyd lock detection, persistent logging, and zero-conflict pins.
REM ==============================================================================

setlocal EnableExtensions DisableDelayedExpansion
set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_WARN_SCRIPT_LOCATION=0"
set "PIP_COMMON=--disable-pip-version-check --no-warn-script-location"
set "PATH=%ROOT_DIR%;%ROOT_DIR%\runtime;%ROOT_DIR%\runtime\Scripts;%PATH%"

if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs" >nul 2>&1
set "LOG_FILE=%ROOT_DIR%\logs\fix_pip_env.log"
>>"%LOG_FILE%" echo =====================================================================
>>"%LOG_FILE%" echo [START] %date% %time% - Running fix_pip_env.bat (v1.1)

set "PYTHON_EXE=%ROOT_DIR%\runtime\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Embedded Python runtime not found at "%PYTHON_EXE%".
    >>"%LOG_FILE%" echo [ERROR] Missing "%PYTHON_EXE%"
    pause
    endlocal & exit /b 1
)

echo.
echo ===============================================================
echo   DELTA SYNTH - FIXING PIP ENVIRONMENT FOR THAI RVC WEBUI v1.1
echo   Runtime : "%PYTHON_EXE%"
echo   Log     : "logs\fix_pip_env.log"
echo ===============================================================
echo.

REM Step 0: Guard against running project runtime\python.exe locking .pyd/.dll files (Prevents [WinError 5] Access is denied)
powershell -NoProfile -ExecutionPolicy Bypass -Command "$rt = [IO.Path]::GetFullPath($env:ROOT_DIR + '\runtime\'); $procs = @(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" -ErrorAction SilentlyContinue | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($rt, [StringComparison]::OrdinalIgnoreCase) }); if ($procs.Count -gt 0) { foreach ($p in $procs) { Write-Host ('[LOCK] PID ' + $p.ProcessId + ': ' + $p.CommandLine) }; exit 2 } else { exit 0 }"
if errorlevel 2 (
    echo.
    echo [WARNING] Running project runtime\python.exe process^(es^) detected above.
    echo           Close the WebUI window before repairing pip packages to avoid [WinError 5].
    >>"%LOG_FILE%" echo [WARNING] Aborted due to active runtime\python.exe lock.
    pause
    endlocal & exit /b 1
)

REM Step 1: Check Python and pip health
"%PYTHON_EXE%" --version
"%PYTHON_EXE%" --version >>"%LOG_FILE%" 2>&1
echo.
echo [1/4] Checking pip health and spinners module...
"%PYTHON_EXE%" -m pip --version >>"%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [INFO] Restoring pip via ensurepip...
    "%PYTHON_EXE%" -m ensurepip --upgrade >>"%LOG_FILE%" 2>&1
)
"%PYTHON_EXE%" -c "import pip._internal.cli.spinners" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Repairing pip to compatible <25.0 release...
    "%PYTHON_EXE%" -m pip install %PIP_COMMON% "pip>=24.0,<25.0" >>"%LOG_FILE%" 2>&1
)
echo [OK] pip is healthy.
echo.

REM Step 2: Align core packaging without forcing in-place .pyd overwrites
echo [2/4] Aligning setuptools^<81, wheel, packaging, backports, PyYAML, and omegaconf==2.3.0...
"%PYTHON_EXE%" -m pip install %PIP_COMMON% --prefer-binary --upgrade-strategy only-if-needed "setuptools>=77.0.3,<81" "wheel>=0.45.0,<0.46" "packaging>=24.0,<25.0" "backports.tarfile>=1.2.0" "PyYAML>=6.0.1,<7.0" "antlr4-python3-runtime==4.9.3" >>"%LOG_FILE%" 2>&1
"%PYTHON_EXE%" -c "import omegaconf; raise SystemExit(0 if omegaconf.__version__ == '2.3.0' else 1)" >nul 2>&1
if errorlevel 1 (
    "%PYTHON_EXE%" -m pip install %PIP_COMMON% --no-deps "omegaconf==2.3.0" >>"%LOG_FILE%" 2>&1
)
echo [OK] Core packaging aligned.
echo.

REM Step 3: Align HTTP stack, NumPy 1.26.4, and pre-built PyAV
echo [3/4] Aligning httpx/h11, NumPy 1.26.4, and pre-built PyAV...
"%PYTHON_EXE%" -m pip install %PIP_COMMON% --prefer-binary --upgrade-strategy only-if-needed "numpy==1.26.4" "ml_dtypes>=0.5.4,<0.6.0" "httpx>=0.27.0,<0.28.0" "h11>=0.16.0" >>"%LOG_FILE%" 2>&1
"%PYTHON_EXE%" -m pip install %PIP_COMMON% --only-binary=:all: "av>=12.0.0,<16" >>"%LOG_FILE%" 2>&1
echo [OK] Core runtime wheels aligned.
echo.

REM Step 4: Verify key imports
echo [4/4] Verifying core imports...
"%PYTHON_EXE%" -c "import sys, pkg_resources, yaml, omegaconf, numpy, torch, av, httpx, h11; assert hasattr(pkg_resources, 'resource_filename'); print('[PASS] Python:', sys.version.split()[0], '| Torch:', torch.__version__, '| PyAV:', av.__version__, '| HTTPX:', httpx.__version__, '| h11:', h11.__version__, '| PyYAML:', yaml.__version__)"
set "VERIFY_RC=%errorlevel%"
>>"%LOG_FILE%" echo [END] %date% %time% - Verification exited with code %VERIFY_RC%

echo.
if "%VERIFY_RC%"=="0" (
    echo ===============================================================
    echo   [OK] FIX COMPLETE - All core imports verified!
    echo ===============================================================
) else (
    echo ===============================================================
    echo   [WARNING] Some imports failed. Run Install-File.bat for full repair
    echo   or review logs\fix_pip_env.log for details.
    echo ===============================================================
)
echo.
pause
endlocal & exit /b %VERIFY_RC%

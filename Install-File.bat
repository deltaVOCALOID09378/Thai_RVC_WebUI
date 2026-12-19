@echo off
chcp 65001 >nul
:: ==============================================================================
:: Date: 15 December 2026
:: File: Install-File.bat
:: Path: Install-File.bat
:: Version: 2.4 (Python 3.10/3.12 Zero-Defect Auto Installer & Repair Suite)
:: Description: Installs and repairs all RVC WebUI and DiffSinger dependencies
::              inside local runtime\python.exe with setuptools==69.5.1,
::              pre-built PyAV (av>=12.0.0,<16), Google Drive desktop.ini &
::              hollow dist-info cleanup, and DiffSinger onnxsim protection.
:: Credits: Made And Checked By DELTA SYNTH [Patiphat Wongyai] & All Code Agentic AI Engine
::          [ Original by "RVC-Project" ]
:: ==============================================================================

setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "NO_PROXY=localhost,127.0.0.1,0.0.0.0"
set "no_proxy=localhost,127.0.0.1,0.0.0.0"
if not exist "%~dp0logs" mkdir "%~dp0logs" >nul 2>&1
set "INSTALL_LOG=%~dp0logs\Install_File.log"
>>"%INSTALL_LOG%" echo [START] %date% %time% - Running Install-File.bat
title DELTA SYNTH - RVC WebUI Auto Installer and Repair Tool (v2.4)

set "PYTHON_EXE=%~dp0runtime\python.exe"
set "SITE_PACKAGES=%~dp0runtime\Lib\site-packages"
set "REQ_FILE1=%~dp0requirements.txt"
set "REQ_FILE2=%~dp0requirements_core.txt"
set "REQ_FILE3=%~dp0requirements_amd.txt"
set "DS_REQ_FILE1=%~dp0DiffSinger\requirements.txt"
set "DS_REQ_FILE2=%~dp0DiffSinger\requirements_ONNX.txt"
set "PROGRAM_PY=%~dp0Program.py"

echo =====================================================================
echo   DELTA SYNTH - RVC WebUI Auto Installer and Repair Tool (v2.4)
echo   Runtime Mode: Local Embedded Python (runtime\python.exe)
echo =====================================================================
echo.
echo [INFO] Project Directory: "%~dp0"

if not exist "%PYTHON_EXE%" (
    echo [FATAL] Embedded Python runtime was not found:
    echo         "%PYTHON_EXE%"
    echo.
    echo Please place this Install-File.bat inside your Thai_RVC_WebUI_v1 root folder
    echo where the "runtime" folder and "Program.py" are located.
    echo.
    pause
    exit /b 1
)

echo [INFO] Python Runtime: "%PYTHON_EXE%"
"%PYTHON_EXE%" --version
echo.

:: ------------------------------------------------------------------------------
:: Step 1: Clean leftover broken pip (~*) dirs, hollow dist-info dirs, and
::         Google Drive desktop.ini metadata files in site-packages
:: ------------------------------------------------------------------------------
echo [1/6] Cleaning leftover broken pip directories and desktop.ini in site-packages...
if exist "%SITE_PACKAGES%" (
    for /d %%D in ("%SITE_PACKAGES%\~*") do (
        echo       Removing leftover folder: "%%~nxD"
        rmdir /s /q "%%~fD" >nul 2>&1
    )
    for /d %%D in ("%SITE_PACKAGES%\*.dist-info") do (
        if not exist "%%~fD\METADATA" (
            echo       Removing hollow dist-info folder: "%%~nxD"
            rmdir /s /q "%%~fD" >nul 2>&1
        )
    )
    del /s /q /f /a:h /a:s "%SITE_PACKAGES%\desktop.ini" >nul 2>&1
    del /s /q /f "%SITE_PACKAGES%\desktop.ini" >nul 2>&1
)
echo [OK] Site-packages cleanup complete.
echo.

:: ------------------------------------------------------------------------------
:: Step 2: Pin setuptools==69.5.1, wheel<0.46, and packaging<25.0
::         (fixes pkg_resources.resource_filename for Gradio 3.x and lightning)
:: ------------------------------------------------------------------------------
echo [2/6] Locking compatible setuptools (69.5.1), wheel, and packaging...
"%PYTHON_EXE%" -m pip install --no-cache-dir --force-reinstall "setuptools==69.5.1" "wheel<0.46" "packaging>=20.0,<25.0" "backports.tarfile"
if errorlevel 1 (
    echo [ERROR] Failed to install compatible setuptools==69.5.1.
    pause
    exit /b 1
)
echo [OK] Compatible setuptools locked successfully.
echo.

:: ------------------------------------------------------------------------------
:: Step 3: Install pre-built PyAV binary wheel (av>=12.0.0,<16 for Py 3.10/3.12;
::         av==10.0.0 binary wheels are no longer available on PyPI)
:: ------------------------------------------------------------------------------
echo [3/6] Installing pre-built PyAV (av>=12.0.0,^<16) binary wheel and All Torch...
"%PYTHON_EXE%" -m pip install --only-binary=:all: "av>=12.0.0,<16" fairseq
"%PYTHON_EXE%" -m pip install --prefix "E:\Thai_RVC_WebUI\runtime" --prefer-binary torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo [WARNING] av 12-15.x wheel unavailable, falling back to av==12.0.0 wheel...
    "%PYTHON_EXE%" -m pip install --only-binary=:all: "av==12.0.0"
)
if errorlevel 1 (
    echo [ERROR] Failed to install pre-built PyAV wheel.
    pause
    exit /b 1
)
echo [OK] PyAV installed successfully.
echo.

:: ------------------------------------------------------------------------------
:: Step 4: Install core RVC requirements.txt
:: ------------------------------------------------------------------------------
echo [4/6] Installing dependencies from requirements.txt...
if exist "%REQ_FILE1%" (
    "%PYTHON_EXE%" -m pip install --prefer-binary -r "%REQ_FILE1%" "%REQ_FILE2%" "%REQ_FILE3%" "%DS_REQ_FILE2%"
    if errorlevel 1 (
        echo [WARNING] Some packages in requirements.txt returned warnings. Continuing verification...
    )
) else (
    echo [WARNING] requirements.txt not found in "%~dp0". Skipping requirements install.
)

:: Re-enforce setuptools==69.5.1 and numpy==1.26.4 in case any dependency upgraded them
"%PYTHON_EXE%" -c "import pkg_resources, numpy; assert hasattr(pkg_resources, 'resource_filename'); assert int(numpy.__version__.split('.')[0]) < 2" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Restoring setuptools==69.5.1 and numpy==1.26.4 after requirements install...
    "%PYTHON_EXE%" -m pip install --no-cache-dir --force-reinstall "setuptools==69.5.1"
    "%PYTHON_EXE%" -m pip install --prefer-binary "numpy==1.26.4" "ml_dtypes==0.5.4" "httpx==0.24.1"
)

:: Verify fairseq availability (use pre-built cp310 wheel on Python 3.10 to avoid Python.h C++ build error)
"%PYTHON_EXE%" -c "import fairseq" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing fairseq==0.12.2 and runtime dependencies...
    "%PYTHON_EXE%" -m pip install --prefer-binary "omegaconf>=2.3.0,<2.4.0" "hydra-core>=1.3.2" "bitarray" "sacrebleu" "portalocker" "regex"
    "%PYTHON_EXE%" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else 1)"
    if not errorlevel 1 (
        "%PYTHON_EXE%" -m pip install --no-deps "https://huggingface.co/Jmica/rvc/resolve/01b388e/fairseq-0.12.2-cp310-cp310-win_amd64.whl"
    ) else (
        "%PYTHON_EXE%" -m pip install --prefer-binary --no-build-isolation --no-deps "fairseq==0.12.2"
    )
)
echo [OK] Core RVC dependencies step finished.
echo.

:: ------------------------------------------------------------------------------
:: Step 5: Protect DiffSinger requirements (fix onnxsim~=0.4.36 Windows Long Path error)
:: ------------------------------------------------------------------------------
echo [5/6] Checking DiffSinger module compatibility (onnxsim wheel)...
if exist "%DS_REQ_FILE1%" (
    "%PYTHON_EXE%" -c "from pathlib import Path; p=Path(r'%DS_REQ_FILE1%'); t=p.read_text(encoding='utf-8',errors='ignore'); n=t.replace('onnxsim~=0.4.36','onnxsim>=0.4.36'); p.write_text(n,encoding='utf-8') if n!=t else None; print('[INFO] Patched onnxsim~=0.4.36 -> onnxsim>=0.4.36' if n!=t else '[INFO] DiffSinger requirements.txt already compatible.')"
    "%PYTHON_EXE%" -m pip install --only-binary=:all: "onnxsim>=0.4.36" "numpy==1.26.4" "ml_dtypes==0.5.4"
) else (
    echo [INFO] DiffSinger\requirements.txt not present. Skipping DiffSinger patch.
)
echo.

:: ------------------------------------------------------------------------------
:: Step 6: Self-Test Verification
:: ------------------------------------------------------------------------------
echo [6/6] Running final environment verification...
"%PYTHON_EXE%" -c "import pkg_resources, numpy, numba, librosa, gradio, av, torch, faiss, fairseq, soundfile; assert hasattr(pkg_resources, 'resource_filename'); assert int(numpy.__version__.split('.')[0]) < 2; print('[PASS] NumPy:', numpy.__version__, '| Gradio:', gradio.__version__, '| PyAV:', av.__version__, '| Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
if errorlevel 1 (
    echo.
    echo =====================================================================
    echo   [FAILED] One or more core modules failed verification.
    echo   Please review the error lines above.
    echo =====================================================================
    pause
    exit /b 1
)

echo.
echo =====================================================================
echo   [COMPLETED] All tools and libraries are installed and verified!
echo =====================================================================
echo.

set /p "RUN_NOW=Launch RVC WebUI now on Port 9378? [Y/N]: "
if /i "%RUN_NOW%"=="Y" goto :launch_now
echo.
echo You can start the program anytime by double-clicking Start-The-Program.bat.
pause
exit /b 0

:launch_now
if exist "%~dp0Start-The-Program.bat" (
    call "%~dp0Start-The-Program.bat"
    exit /b %errorlevel%
)
if exist "%PROGRAM_PY%" (
    "%PYTHON_EXE%" "%PROGRAM_PY%" --port 9378
    exit /b %errorlevel%
)
echo [ERROR] Program.py was not found in "%~dp0".
pause
exit /b 1

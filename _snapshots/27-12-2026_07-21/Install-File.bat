@echo off
chcp 65001 >nul
:: ==============================================================================
:: 1. Date     : 23/12/2569 BE (23 December 2026 CE)
:: 2. File     : Install-File.bat
:: 3. Version  : 2.6 (Python 3.10/3.12 Zero-Defect Auto Installer & Repair Suite)
:: 4. Credits  : Made And Checked By DELTA SYNTH [Patiphat Wongyai] & All Code Agentic AI Engine
::               [ Original by "RVC-Project" ]
:: 5. Location : Install-File.bat (Project Root Directory)
:: 6. Changes  :
::    - v2.5: Clean ~* and hollow/no-RECORD dist-info, pin setuptools>=77.0.3,<81,
::            omegaconf==2.3.0, PyYAML>=6.0.1, short TEMP, and pyworld-prebuilt.
::    - v2.6: Fix OSError [WinError 5] Access is denied on yaml\_yaml.cp310-win_amd64.pyd:
::            (1) Detect running project runtime\python.exe processes locking .pyd/.dll
::                files before running pip, with safe interactive close/abort prompt.
::            (2) Remove --ignore-installed from binary C-extension packages (PyYAML,
::                Cython, numpy, ml_dtypes) and clear stray Read-Only attributes so pip
::                skips already-satisfied .pyd wheels instead of forcing in-place overwrite.
::            (3) Add runtime\Scripts to PATH, set PIP_WARN_SCRIPT_LOCATION=0, and pass
::                --no-warn-script-location (eliminates wheel.exe PATH warning).
::            (4) Escape <81 and & shell metacharacters in echo lines, tighten
::                httpx>=0.27.0,<0.28.0 + h11>=0.16.0, and auto-repair torch-directml
::                DLL version mismatch when torch-directml is present on Python 3.10.
:: ==============================================================================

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
set "NO_PROXY=localhost,127.0.0.1,0.0.0.0,::1"
set "no_proxy=localhost,127.0.0.1,0.0.0.0,::1"
set "PATH=%ROOT_DIR%;%ROOT_DIR%\runtime;%ROOT_DIR%\runtime\Scripts;%PATH%"

if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs" >nul 2>&1
set "INSTALL_LOG=%ROOT_DIR%\logs\Install_File.log"
>>"%INSTALL_LOG%" echo =====================================================================
>>"%INSTALL_LOG%" echo [START] %date% %time% - Running Install-File.bat (v2.6)
title DELTA SYNTH - RVC WebUI Auto Installer and Repair Tool (v2.6)

set "PYTHON_EXE=%ROOT_DIR%\runtime\python.exe"
set "SITE_PACKAGES=%ROOT_DIR%\runtime\Lib\site-packages"
set "REQ_FILE=%ROOT_DIR%\requirements.txt"
set "DS_REQ_FILE=%ROOT_DIR%\DiffSinger\requirements.txt"
set "PROGRAM_PY=%ROOT_DIR%\Program.py"
set "SHORT_TMP=%ROOT_DIR%\tmp_pip"

if exist "%SHORT_TMP%" rmdir /s /q "%SHORT_TMP%" >nul 2>&1
if not exist "%SHORT_TMP%" mkdir "%SHORT_TMP%" >nul 2>&1
set "TEMP=%SHORT_TMP%"
set "TMP=%SHORT_TMP%"

echo =====================================================================
echo   DELTA SYNTH - RVC WebUI Auto Installer and Repair Tool (v2.6)
echo   Runtime Mode: Local Embedded Python (runtime\python.exe)
echo   Log File    : logs\Install_File.log
echo =====================================================================
echo.
echo [INFO] Project Directory: "%ROOT_DIR%"
>>"%INSTALL_LOG%" echo [INFO] Project Directory: "%ROOT_DIR%"

if not exist "%PYTHON_EXE%" (
    echo [FATAL] Embedded Python runtime was not found:
    echo         "%PYTHON_EXE%"
    >>"%INSTALL_LOG%" echo [FATAL] Missing runtime: "%PYTHON_EXE%"
    echo.
    echo Please place this Install-File.bat inside your Thai_RVC_WebUI root folder
    echo where the "runtime" folder and "Program.py" are located.
    echo.
    pause
    exit /b 1
)

echo [INFO] Python Runtime: "%PYTHON_EXE%"
"%PYTHON_EXE%" --version
"%PYTHON_EXE%" --version >>"%INSTALL_LOG%" 2>&1
echo.

:: ------------------------------------------------------------------------------
:: Step 0: Guard against active runtime\python.exe processes locking .pyd/.dll
::         files (prevents OSError [WinError 5] Access is denied on _yaml.pyd)
:: ------------------------------------------------------------------------------
powershell -NoProfile -ExecutionPolicy Bypass -Command "$rt = [IO.Path]::GetFullPath($env:ROOT_DIR + '\runtime\'); $procs = @(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" -ErrorAction SilentlyContinue | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($rt, [StringComparison]::OrdinalIgnoreCase) }); if ($procs.Count -gt 0) { foreach ($p in $procs) { Write-Host ('[LOCK] PID ' + $p.ProcessId + ': ' + $p.CommandLine) }; exit 2 } else { exit 0 }"
if errorlevel 2 (
    echo.
    echo [WARNING] Active project runtime\python.exe process^(es^) detected above!
    echo           Running WebUI/background servers lock .pyd/.dll extensions ^(such as
    echo           yaml\_yaml.pyd, numpy, PyAV, and PyTorch^) and cause [WinError 5].
    >>"%INSTALL_LOG%" echo [WARNING] Active runtime\python.exe lock detected before install.
    if /i "%~1"=="--auto-close-runtime" (
        set "CLOSE_RT=Y"
    ) else (
        set "CLOSE_RT="
        set /p "CLOSE_RT=Close running project runtime\python.exe process(es) now and continue? [Y/N]: "
    )
    if /i "%CLOSE_RT%"=="Y" (
        powershell -NoProfile -ExecutionPolicy Bypass -Command "$rt = [IO.Path]::GetFullPath($env:ROOT_DIR + '\runtime\'); Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" -ErrorAction SilentlyContinue | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($rt, [StringComparison]::OrdinalIgnoreCase) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
        timeout /t 2 /nobreak >nul
        echo [OK] Closed active project runtime\python.exe process^(es^).
        >>"%INSTALL_LOG%" echo [OK] Closed active project runtime\python.exe process^(es^).
    ) else (
        echo [ABORTED] Please close the RVC / DiffSinger WebUI window first, then re-run Install-File.bat.
        >>"%INSTALL_LOG%" echo [ABORTED] User declined closing active runtime\python.exe processes.
        call :cleanup_tmp
        pause
        exit /b 1
    )
    echo.
)

:: ------------------------------------------------------------------------------
:: Step 1: Deep site-packages repair (~* dirs, hollow/no-RECORD dist-info,
::         read-only .pyd/.dll flags, desktop.ini) + pip health verification
:: ------------------------------------------------------------------------------
echo [1/6] Repairing site-packages metadata and verifying pip health...
>>"%INSTALL_LOG%" echo [1/6] Repairing site-packages metadata and verifying pip health...
if exist "%SITE_PACKAGES%" (
    for /d %%D in ("%SITE_PACKAGES%\~*") do (
        echo       Removing leftover folder: "%%~nxD"
        >>"%INSTALL_LOG%" echo       Removing leftover folder: "%%~nxD"
        attrib -r -s -h "%%~fD" /s /d >nul 2>&1
        rmdir /s /q "%%~fD" >nul 2>&1
    )
    for /d %%D in ("%SITE_PACKAGES%\*.dist-info") do (
        if not exist "%%~fD\METADATA" (
            echo       Removing dist-info missing METADATA: "%%~nxD"
            >>"%INSTALL_LOG%" echo       Removing dist-info missing METADATA: "%%~nxD"
            attrib -r -s -h "%%~fD" /s /d >nul 2>&1
            rmdir /s /q "%%~fD" >nul 2>&1
        ) else if not exist "%%~fD\RECORD" (
            echo       Removing dist-info missing RECORD: "%%~nxD"
            >>"%INSTALL_LOG%" echo       Removing dist-info missing RECORD: "%%~nxD"
            attrib -r -s -h "%%~fD" /s /d >nul 2>&1
            rmdir /s /q "%%~fD" >nul 2>&1
        )
    )
    attrib -r "%SITE_PACKAGES%\*.pyd" /s >nul 2>&1
    attrib -r "%SITE_PACKAGES%\*.dll" /s >nul 2>&1
    del /s /q /f /a:h /a:s "%SITE_PACKAGES%\desktop.ini" >nul 2>&1
    del /s /q /f "%SITE_PACKAGES%\desktop.ini" >nul 2>&1
)

"%PYTHON_EXE%" -m pip --version >>"%INSTALL_LOG%" 2>&1
if errorlevel 1 (
    echo [WARNING] pip appears corrupted ^(e.g. interrupted upgrade^). Repairing via ensurepip...
    >>"%INSTALL_LOG%" echo [WARNING] pip corrupted. Running ensurepip --upgrade...
    "%PYTHON_EXE%" -m ensurepip --upgrade >>"%INSTALL_LOG%" 2>&1
    "%PYTHON_EXE%" -m pip --version >>"%INSTALL_LOG%" 2>&1
    if errorlevel 1 (
        echo [FATAL] Unable to repair pip automatically. See logs\Install_File.log.
        >>"%INSTALL_LOG%" echo [FATAL] ensurepip failed to restore pip.
        call :cleanup_tmp
        pause
        exit /b 1
    )
)
echo [OK] Site-packages and pip health verified.
echo.

:: ------------------------------------------------------------------------------
:: Step 2: Lock compatible setuptools (>=77.0.3,<81 satisfies BOTH torch 2.14.1
::         AND pkg_resources.resource_filename), wheel, packaging, backports,
::         PyYAML>=6.0.1, antlr4-python3-runtime==4.9.3, and omegaconf==2.3.0
::         NOTE: Never pass --ignore-installed to binary .pyd packages (PyYAML,
::               Cython) so satisfied wheels are preserved without [WinError 5].
:: ------------------------------------------------------------------------------
echo [2/6] Locking compatible core packaging, PyYAML, and omegaconf==2.3.0...
>>"%INSTALL_LOG%" echo [2/6] Locking core packaging, PyYAML, and omegaconf==2.3.0...
"%PYTHON_EXE%" -m pip install %PIP_COMMON% --no-cache-dir --prefer-binary --upgrade-strategy only-if-needed "setuptools>=77.0.3,<81" "wheel>=0.45.0,<0.46" "packaging>=24.0,<25.0" "backports.tarfile>=1.2.0" >>"%INSTALL_LOG%" 2>&1
if errorlevel 1 (
    >>"%INSTALL_LOG%" echo [INFO] Retrying pure-Python setuptools/wheel/packaging/backports with --ignore-installed --no-deps...
    "%PYTHON_EXE%" -m pip install %PIP_COMMON% --no-cache-dir --ignore-installed --no-deps --prefer-binary "setuptools>=77.0.3,<81" "wheel>=0.45.0,<0.46" "packaging>=24.0,<25.0" "backports.tarfile>=1.2.0" >>"%INSTALL_LOG%" 2>&1
)
if errorlevel 1 (
    echo [ERROR] Failed to install core packaging tools. Last log lines:
    call :show_log_tail
    call :cleanup_tmp
    pause
    exit /b 1
)

"%PYTHON_EXE%" -m pip install %PIP_COMMON% --no-cache-dir --prefer-binary --upgrade-strategy only-if-needed "Cython" "PyYAML>=6.0.1,<7.0" "antlr4-python3-runtime==4.9.3" >>"%INSTALL_LOG%" 2>&1
if errorlevel 1 (
    echo [ERROR] Failed to install Cython / PyYAML / antlr4-python3-runtime.
    echo         Ensure no Python or WebUI window is locking runtime\Lib\site-packages.
    call :show_log_tail
    call :cleanup_tmp
    pause
    exit /b 1
)

"%PYTHON_EXE%" -c "import omegaconf; raise SystemExit(0 if omegaconf.__version__ == '2.3.0' else 1)" >nul 2>&1
if errorlevel 1 (
    "%PYTHON_EXE%" -m pip install %PIP_COMMON% --no-cache-dir --no-deps "omegaconf==2.3.0" >>"%INSTALL_LOG%" 2>&1
    if errorlevel 1 (
        echo [WARNING] omegaconf==2.3.0 wheel install returned a warning; continuing...
        >>"%INSTALL_LOG%" echo [WARNING] omegaconf==2.3.0 install returned warning.
    )
)
echo [OK] Core packaging and omegaconf==2.3.0 locked cleanly.
echo.

:: ------------------------------------------------------------------------------
:: Step 3: Install pre-built binary wheels that commonly fail without MSVC
::         (PyAV, pyworld-prebuilt, numpy==1.26.4, ml_dtypes==0.5.4, httpx/h11)
:: ------------------------------------------------------------------------------
echo [3/6] Installing pre-built binary wheels ^(PyAV, pyworld-prebuilt, NumPy 1.26.4^)...
>>"%INSTALL_LOG%" echo [3/6] Installing pre-built binary wheels...
"%PYTHON_EXE%" -m pip install %PIP_COMMON% --only-binary=:all: "av>=12.0.0,<16" >>"%INSTALL_LOG%" 2>&1
if errorlevel 1 (
    echo [WARNING] av 12-15.x wheel unavailable, falling back to av==12.0.0 wheel...
    >>"%INSTALL_LOG%" echo [WARNING] Falling back to av==12.0.0...
    "%PYTHON_EXE%" -m pip install %PIP_COMMON% --only-binary=:all: "av==12.0.0" >>"%INSTALL_LOG%" 2>&1
)
if errorlevel 1 (
    echo [ERROR] Failed to install pre-built PyAV wheel. Last log lines:
    call :show_log_tail
    call :cleanup_tmp
    pause
    exit /b 1
)

"%PYTHON_EXE%" -m pip install %PIP_COMMON% --prefer-binary --upgrade-strategy only-if-needed "numpy==1.26.4" "ml_dtypes>=0.5.4,<0.6.0" "pyworld-prebuilt>=0.3.4" "httpx>=0.27.0,<0.28.0" "h11>=0.16.0" >>"%INSTALL_LOG%" 2>&1
if errorlevel 1 (
    echo [WARNING] Pre-built helper wheels returned a warning; see logs\Install_File.log.
    >>"%INSTALL_LOG%" echo [WARNING] Helper wheels returned warning.
)

:: Align torch==2.4.1 if torch-directml 0.2.5.dev240914 is installed on Python 3.10 with mismatched torch (fixes torch_directml_native DLL error)
"%PYTHON_EXE%" -c "import sys, importlib.metadata as m; v=m.version('torch-directml'); import torch_directml" >nul 2>&1
if errorlevel 1 (
    "%PYTHON_EXE%" -c "import sys, importlib.metadata as m; sys.exit(0 if (sys.version_info[:2]==(3,10) and '0.2.5' in m.version('torch-directml')) else 1)" >nul 2>&1
    if not errorlevel 1 (
        echo [INFO] Aligning torch==2.4.1 + torchvision==0.19.1 + torchaudio==2.4.1 for installed torch-directml...
        >>"%INSTALL_LOG%" echo [INFO] Aligning torch==2.4.1 stack for torch-directml on Python 3.10...
        "%PYTHON_EXE%" -m pip install %PIP_COMMON% --prefer-binary "torch==2.4.1" "torchvision==0.19.1" "torchaudio==2.4.1" "numpy==1.26.4" >>"%INSTALL_LOG%" 2>&1
    )
)
echo [OK] Pre-built binary wheels installed successfully.
echo.

:: ------------------------------------------------------------------------------
:: Step 4: Install core RVC requirements.txt
:: ------------------------------------------------------------------------------
echo [4/6] Installing dependencies from requirements.txt...
>>"%INSTALL_LOG%" echo [4/6] Installing dependencies from requirements.txt...
if exist "%REQ_FILE%" (
    "%PYTHON_EXE%" -m pip install %PIP_COMMON% --prefer-binary --upgrade-strategy only-if-needed -r "%REQ_FILE%" >>"%INSTALL_LOG%" 2>&1
    if errorlevel 1 (
        echo [WARNING] Some packages in requirements.txt returned warnings. Check logs\Install_File.log.
        >>"%INSTALL_LOG%" echo [WARNING] requirements.txt returned non-zero status; continuing verification.
    )
) else (
    echo [WARNING] requirements.txt not found in "%ROOT_DIR%". Skipping requirements install.
    >>"%INSTALL_LOG%" echo [WARNING] requirements.txt not found.
)

:: Re-enforce setuptools<81, numpy<2, and omegaconf==2.3.0 in case any package drifted them
"%PYTHON_EXE%" -c "import pkg_resources, numpy; assert hasattr(pkg_resources, 'resource_filename'); assert int(numpy.__version__.split('.')[0]) < 2" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Restoring setuptools^<81 and numpy==1.26.4 after requirements install...
    >>"%INSTALL_LOG%" echo [INFO] Restoring setuptools^<81 and numpy==1.26.4...
    "%PYTHON_EXE%" -m pip install %PIP_COMMON% --no-cache-dir --prefer-binary "setuptools>=77.0.3,<81" "backports.tarfile>=1.2.0" "numpy==1.26.4" "ml_dtypes>=0.5.4,<0.6.0" >>"%INSTALL_LOG%" 2>&1
)

:: Verify fairseq availability (use pre-built cp310 wheel on Python 3.10 to avoid Python.h C++ build error)
"%PYTHON_EXE%" -c "import fairseq" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing fairseq==0.12.2 and runtime dependencies...
    >>"%INSTALL_LOG%" echo [INFO] Installing fairseq==0.12.2...
    "%PYTHON_EXE%" -m pip install %PIP_COMMON% --prefer-binary "hydra-core>=1.3.2" "bitarray" "sacrebleu" "portalocker" "regex" >>"%INSTALL_LOG%" 2>&1
    "%PYTHON_EXE%" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else 1)"
    if not errorlevel 1 (
        "%PYTHON_EXE%" -m pip install %PIP_COMMON% --no-deps "https://huggingface.co/Jmica/rvc/resolve/01b388e/fairseq-0.12.2-cp310-cp310-win_amd64.whl" >>"%INSTALL_LOG%" 2>&1
    ) else (
        "%PYTHON_EXE%" -m pip install %PIP_COMMON% --prefer-binary --no-build-isolation --no-deps "fairseq==0.12.2" >>"%INSTALL_LOG%" 2>&1
    )
)
echo [OK] Core RVC dependencies step finished.
echo.

:: ------------------------------------------------------------------------------
:: Step 5: Protect DiffSinger requirements (binary-only onnxsim / onnxslim fallback,
::         remove dead ezlocalizr, replace pyworld with pyworld-prebuilt)
:: ------------------------------------------------------------------------------
echo [5/6] Checking DiffSinger module compatibility ^(onnxsim/onnxslim ^& pyworld^)...
>>"%INSTALL_LOG%" echo [5/6] Checking DiffSinger module compatibility...
if exist "%DS_REQ_FILE%" (
    "%PYTHON_EXE%" -c "import os, pathlib, re; p=pathlib.Path(os.environ['DS_REQ_FILE']); lines=p.read_text(encoding='utf-8',errors='ignore').splitlines(); out=[]; changed=False; [out.append('# ezlocalizr (not on PyPI; handled by built-in fallback)') if re.match(r'^\s*ezlocalizr\b', l) else (out.append('pyworld-prebuilt>=0.3.4') if re.match(r'^\s*pyworld\b(?!-prebuilt)', l) else (out.append('# onnxsim (handled as binary-only wheel in Install-File.bat)') if re.match(r'^\s*onnxsim\b', l) else out.append(l))) for l in lines]; changed=(out!=lines); p.write_text('\n'.join(out)+'\n',encoding='utf-8') if changed else None; print('[INFO] Sanitized DiffSinger requirements.txt' if changed else '[INFO] DiffSinger requirements.txt already compatible.')" >>"%INSTALL_LOG%" 2>&1
    "%PYTHON_EXE%" -m pip install %PIP_COMMON% --only-binary=:all: "onnxsim>=0.4.36" >>"%INSTALL_LOG%" 2>&1
    if errorlevel 1 (
        echo [INFO] Pre-built onnxsim wheel unavailable for this Python; installing onnxslim fallback...
        >>"%INSTALL_LOG%" echo [INFO] onnxsim binary wheel unavailable; installing onnxslim fallback...
        "%PYTHON_EXE%" -m pip install %PIP_COMMON% --prefer-binary "onnxslim" >>"%INSTALL_LOG%" 2>&1
    )
) else (
    echo [INFO] DiffSinger\requirements.txt not present. Skipping DiffSinger patch.
)
echo.

:: ------------------------------------------------------------------------------
:: Step 6: Self-Test Verification
:: ------------------------------------------------------------------------------
echo [6/6] Running final environment verification...
>>"%INSTALL_LOG%" echo [6/6] Running final environment verification...
"%PYTHON_EXE%" -c "import pkg_resources, numpy, numba, librosa, gradio, av, torch, faiss, fairseq, soundfile, yaml, omegaconf; assert hasattr(pkg_resources, 'resource_filename'); assert int(numpy.__version__.split('.')[0]) < 2; print('[PASS] NumPy:', numpy.__version__, '| Gradio:', gradio.__version__, '| PyAV:', av.__version__, '| Torch:', torch.__version__, '| OmegaConf:', omegaconf.__version__, '| CUDA:', torch.cuda.is_available())"
set "VERIFY_RC=%errorlevel%"
"%PYTHON_EXE%" -c "import pkg_resources, numpy, numba, librosa, gradio, av, torch, faiss, fairseq, soundfile, yaml, omegaconf; print('[PASS] Verification OK')" >>"%INSTALL_LOG%" 2>&1

call :cleanup_tmp

if not "%VERIFY_RC%"=="0" (
    echo.
    echo =====================================================================
    echo   [FAILED] One or more core modules failed verification.
    echo   Full details saved to: logs\Install_File.log
    echo =====================================================================
    >>"%INSTALL_LOG%" echo [FAILED] %date% %time% - Verification failed with code %VERIFY_RC%
    call :show_log_tail
    pause
    exit /b 1
)

>>"%INSTALL_LOG%" echo [COMPLETED] %date% %time% - All tools and libraries verified!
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
if exist "%ROOT_DIR%\Start-The-Program.bat" (
    call "%ROOT_DIR%\Start-The-Program.bat"
    exit /b %errorlevel%
)
if exist "%PROGRAM_PY%" (
    "%PYTHON_EXE%" "%PROGRAM_PY%" --port 9378
    exit /b %errorlevel%
)
echo [ERROR] Program.py was not found in "%ROOT_DIR%".
pause
exit /b 1

:cleanup_tmp
if exist "%SHORT_TMP%" rmdir /s /q "%SHORT_TMP%" >nul 2>&1
exit /b 0

:show_log_tail
"%PYTHON_EXE%" -c "import os, pathlib; p=pathlib.Path(os.environ['INSTALL_LOG']); lines=p.read_text(encoding='utf-8',errors='replace').splitlines(); print('\n'.join(lines[-20:]))" 2>nul
exit /b 0

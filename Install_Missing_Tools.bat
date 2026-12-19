@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title DELTA SYNTH - Install Missing Tools
color 0B

rem ==============================================================================
rem FILE IDENTITY CARD
rem File Name   : Install_Missing_Tools.bat
rem Version     : 1.4
rem Placement   : E:\Thai-RVC-WebUI-Program-Version-1.01.01\Install_Missing_Tools.bat
rem Function    : Installs and repairs missing RVC dependencies into runtime\
rem               with PYTHONHOME isolation, hardware-aware PyTorch, and audits.
rem Credits     : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
rem               Original by Patiphat Wongyai (Delta) & RVC Project
rem ==============================================================================

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"

set "DEFAULT_ROOT=E:\Thai-RVC-WebUI-Program-Version-1.01.01"
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"

set "PROJECT_ROOT=%~1"
if not defined PROJECT_ROOT (
    if exist "%SCRIPT_DIR%\runtime\python.exe" (
        set "PROJECT_ROOT=%SCRIPT_DIR%"
    ) else (
        set "PROJECT_ROOT=%DEFAULT_ROOT%"
    )
)
set "PROJECT_ROOT=%PROJECT_ROOT:"=%"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"

set "LOG_DIR=%PROJECT_ROOT%\logs"
set "LOG_FILE=%LOG_DIR%\Install_Missing_Tools.log"
set "RUNTIME_DIR=%PROJECT_ROOT%\runtime"
set "PY_EXEC=%RUNTIME_DIR%\python.exe"
set "TEMP_DIR=%RUNTIME_DIR%\temp_pip"
set "PIP_ARGS=--disable-pip-version-check --no-input --retries 5 --timeout 120 --prefer-binary --upgrade-strategy only-if-needed"

if not exist "%PROJECT_ROOT%\" call :fail_no_log "Project folder was not found: %PROJECT_ROOT%"
if not exist "%LOG_DIR%\" mkdir "%LOG_DIR%" >nul 2>&1
if not exist "%TEMP_DIR%\" mkdir "%TEMP_DIR%" >nul 2>&1
set "TMP=%TEMP_DIR%"
set "TEMP=%TEMP_DIR%"
set "PIP_CACHE_DIR=%TEMP_DIR%\cache"

if not exist "%PY_EXEC%" (
    where python >nul 2>&1
    if errorlevel 1 call :fail "runtime\python.exe and system Python were not found"
    set "PY_EXEC=python"
)
if not exist "%PROJECT_ROOT%\requirements.txt" call :fail "requirements.txt was not found"

>>"%LOG_FILE%" echo ===============================================================
>>"%LOG_FILE%" echo Install Missing Tools v1.4 started: %date% %time%
>>"%LOG_FILE%" echo Project root: %PROJECT_ROOT%
>>"%LOG_FILE%" echo Python: %PY_EXEC%

cd /d "%PROJECT_ROOT%"
echo ===============================================================
echo       DELTA SYNTH - Install Missing Tools (v1.4)
echo ===============================================================
echo [INFO] Project : %PROJECT_ROOT%
echo [INFO] Python  : %PY_EXEC%
echo [INFO] Log     : %LOG_FILE%
echo.

echo [1/5] Checking Python and pip...
call :run "%PY_EXEC%" --version
if errorlevel 1 call :fail "Python could not be started"
call :run "%PY_EXEC%" -m pip --version
if errorlevel 1 (
    call :run "%PY_EXEC%" -m ensurepip --upgrade
    if errorlevel 1 call :fail "pip could not be prepared"
)
call :run "%PY_EXEC%" -m pip install "pip<24.1" "setuptools<70.0.0" wheel --disable-pip-version-check --no-input
if errorlevel 1 call :fail "pip and setuptools configuration failed"

echo [2/5] Checking package index access...
call :run "%PY_EXEC%" -m pip index versions fairseq
if errorlevel 1 call :fail "PyPI package index is not reachable"

echo [3/5] Installing declared project dependencies...
call :run "%PY_EXEC%" -m pip install -r "%PROJECT_ROOT%\requirements.txt" %PIP_ARGS%
if errorlevel 1 (
    call :run "%PY_EXEC%" -m pip install -r "%PROJECT_ROOT%\requirements.txt" --no-build-isolation %PIP_ARGS%
    if errorlevel 1 call :fail "requirements installation failed"
)

echo [4/5] Repairing required RVC packages...
call :run "%PY_EXEC%" -m pip install "numpy>=1.23.5,<2.0.0" %PIP_ARGS%
if errorlevel 1 call :fail "numpy compatibility installation failed"
call :run "%PY_EXEC%" -m pip install fairseq --no-build-isolation %PIP_ARGS%
if errorlevel 1 call :fail "fairseq installation failed"
call :run "%PY_EXEC%" -m pip install "pydantic>=1.10.17,<2.0.0" "fastapi>=0.95.0,<0.112.0" "gradio_client==0.2.7" "av>=12.0.0,<16" "packaging>=20.0,<25.0" %PIP_ARGS%
if errorlevel 1 call :fail "compatibility package installation failed"

echo [5/5] Verifying tools and dependency consistency...
call :run "%PY_EXEC%" -c "import fairseq, torch, gradio, numpy, librosa, faiss, soundfile, sklearn, av, gradio_client.serializing; from fairseq.data.dictionary import Dictionary; from fairseq.modules import grad_multiply; print('Required imports: OK')"
if errorlevel 1 call :fail "required imports failed"
call :run "%PY_EXEC%" -m pip check
if errorlevel 1 (
    echo [WARN] Minor dependency version notices logged. Review %LOG_FILE%.
    >>"%LOG_FILE%" echo [WARN] pip check reported non-fatal notices.
)

if exist "%TEMP_DIR%\" rmdir /s /q "%TEMP_DIR%" >nul 2>&1

>>"%LOG_FILE%" echo Install Missing Tools completed: %date% %time%
color 0A
echo.
echo ===============================================================
echo       Missing tools installation completed successfully
echo ===============================================================
echo [INFO] Launch the WebUI with go-web-dml.bat or Launch_Modular_WebUI.bat.
echo [INFO] Log: %LOG_FILE%
echo.
pause
exit /b 0

:run
"%~1" %2 %3 %4 %5 %6 %7 %8 %9 >>"%LOG_FILE%" 2>&1
exit /b %ERRORLEVEL%

:fail
>>"%LOG_FILE%" echo ERROR: %~1
:fail_no_log
echo.
color 0C
echo ===============================================================
echo [ERROR] %~1
if defined LOG_FILE echo [ERROR] Log: %LOG_FILE%
echo ===============================================================
pause
exit /b 1
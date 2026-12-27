@echo off
:: ============================================================================
:: Date         : 06/11/2569 B.E. / 2026 A.D.
:: File Name    : Start-The-Program.bat
:: Version      : 1.1
:: Credit       : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
::                [ Original by DELTA SYNTH ]
:: Location     : Start-The-Program.bat
:: Description  : Master Unified Launcher for DiffTrainer & DiffSinger AI Suite.
::                Provides comprehensive menu, drag-and-drop routing, and logs.
:: ============================================================================

setlocal EnableDelayedExpansion
chcp 65001 >nul

:: Initialize Directory Paths
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"
set "LOG_DIR=%SCRIPT_DIR%Logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "LOG_FILE=%LOG_DIR%\Start-The-Program.log"

echo ============================================================================ >> "%LOG_FILE%"
echo [LOG START] DELTA SYNTH Master Launcher - %date% %time% >> "%LOG_FILE%"
echo ============================================================================ >> "%LOG_FILE%"

title DELTA SYNTH - DiffTrainer and DiffSinger AI Suite v1.0
color 0C

:: Locate Python Runtime (prefer dedicated DiffSinger Conda env, fallback to ..\runtime\python.exe)
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "NO_PROXY=localhost,127.0.0.1,0.0.0.0"
set "no_proxy=localhost,127.0.0.1,0.0.0.0"

set "PYTHON_EXE="
if exist "D:\miniconda_diffsinger\envs\diffsinger\python.exe" (
    set "PYTHON_EXE=D:\miniconda_diffsinger\envs\diffsinger\python.exe"
)
if not defined PYTHON_EXE (
    for %%P in ("%SCRIPT_DIR%..\runtime\python.exe") do (
        if exist "%%~fP" set "PYTHON_EXE=%%~fP"
    )
)
if not defined PYTHON_EXE (
    if exist "%SCRIPT_DIR%runtime\python.exe" (
        set "PYTHON_EXE=%SCRIPT_DIR%runtime\python.exe"
    ) else (
        where python >nul 2>nul
        if !errorlevel! equ 0 (
            set "PYTHON_EXE=python"
        ) else (
            set "PYTHON_EXE=py"
        )
    )
)
echo [INFO] Python Runtime: "%PYTHON_EXE%" >> "%LOG_FILE%"

:: Locate Tkinter-capable Python for Desktop GUI tools (difftrainer.py / quickinference.py)
:: Note: Windows Embedded runtime\python.exe does not bundle tkinter; DiffSinger Conda env includes tkinter
set "GUI_PYTHON_EXE="
"%PYTHON_EXE%" -c "import tkinter" >nul 2>nul
if !errorlevel! equ 0 (
    set "GUI_PYTHON_EXE=%PYTHON_EXE%"
)
if not defined GUI_PYTHON_EXE (
    for %%G in ("D:\miniconda_diffsinger\envs\diffsinger\python.exe" "%SCRIPT_DIR%..\.venv\Scripts\python.exe" "%SCRIPT_DIR%.venv\Scripts\python.exe") do (
        if not defined GUI_PYTHON_EXE if exist "%%~fG" (
            "%%~fG" -c "import tkinter" >nul 2>nul
            if !errorlevel! equ 0 set "GUI_PYTHON_EXE=%%~fG"
        )
    )
)
if not defined GUI_PYTHON_EXE (
    for /f "delims=" %%G in ('where python 2^>nul') do (
        if not defined GUI_PYTHON_EXE (
            "%%~fG" -c "import tkinter" >nul 2>nul
            if !errorlevel! equ 0 set "GUI_PYTHON_EXE=%%~fG"
        )
    )
)
echo [INFO] Desktop GUI Python: "%GUI_PYTHON_EXE%" >> "%LOG_FILE%"

:: Handle Drag and Drop
if not "%~1"=="" (
    echo [INFO] Detected dragged item: "%~1"
    echo [INFO] Dragged item: "%~1" >> "%LOG_FILE%"
    
    if /i "%~x1"==".py" (
        echo [LAUNCH] Executing dragged Python script...
        "%PYTHON_EXE%" "%~1"
        pause
        exit /b 0
    )
    if /i "%~x1"==".bat" (
        echo [LAUNCH] Calling dragged batch script...
        call "%~1"
        pause
        exit /b 0
    )
    if exist "%~1\" (
        echo.
        echo ============================================================================
        echo   FOLDER DETECTED: "%~1"
        echo ============================================================================
        echo   [1] Generate dsdict.yaml ^(AutoDsDict^)
        echo   [2] Export OpenUtau Voicebank
        echo   [3] Run Suite Optimizer
        echo   [4] Run Audio AutoClean
        echo   [0] Cancel and Open Main Menu
        echo ============================================================================
        set /p "DROP_CHOICE=Select action [0-4]: "
        if "!DROP_CHOICE!"=="1" (
            "%PYTHON_EXE%" "dt_modules\autodsdict.py" "%~1" "%~1"
            pause
            exit /b 0
        )
        if "!DROP_CHOICE!"=="2" (
            set "VB_NAME=%~nx1"
            set "EXP_ROOT=%~dp1OpenUtau_Export"
            "%PYTHON_EXE%" -c "import sys; sys.path.insert(0, r'%SCRIPT_DIR%'); from dt_modules.basicexport import run_OU_config; run_OU_config(r'!VB_NAME!', r'!EXP_ROOT!', r'%~1', r'%~1', None, True)"
            pause
            exit /b 0
        )
        if "!DROP_CHOICE!"=="3" (
            "%PYTHON_EXE%" "%SCRIPT_DIR%AI_Agent_Commands_And_Archive\Command_Runners\diffsinger_suite_optimizer.py" "%~1"
            pause
            exit /b 0
        )
        if "!DROP_CHOICE!"=="4" (
            "%PYTHON_EXE%" "%SCRIPT_DIR%autoclean.py" "%~1"
            pause
            exit /b 0
        )
    )
)

:MAIN_MENU
cls
echo ============================================================================
echo   DELTA SYNTH -- DiffTrainer and DiffSinger AI Dual-Engine Suite
echo   Made And Checked By DELTA SYNTH and All Code Agentic AI Engine
echo ============================================================================
echo   Active Python: "%PYTHON_EXE%"
echo ============================================================================
echo.
echo   [1] DiffTrainer Desktop GUI (CustomTkinter - Training and Config)
echo   [2] DiffSinger WebUI (Gradio - Training, ONNX Export and Packaging)
echo   [3] Quick Inference GUI (Standalone Audio Synthesis)
echo   [4] 1-Click Auto Pipeline (Automated Training and Export)
echo   [5] AutoDsDict Generator (Automated Thai and Multilingual Dictionary)
echo   [6] DiffSinger Suite Optimizer (Rule 10 Acoustic Alignment)
echo   [7] OpenUtau Voicebank Exporter (Interactive Exporter)
echo   [8] Audio AutoClean Utility (Dataset Noise and Silence Cleanser)
echo   [9] Dependency Setup and Diagnostic Check (Install-File.bat)
echo   [0] Exit
echo.
echo ============================================================================
set /p "CHOICE=Select an option [0-9]: "

if "%CHOICE%"=="1" goto :RUN_DIFFTRAINER
if "%CHOICE%"=="2" goto :RUN_WEBUI
if "%CHOICE%"=="3" goto :RUN_QUICKINFERENCE
if "%CHOICE%"=="4" goto :RUN_PIPELINE
if "%CHOICE%"=="5" goto :RUN_AUTODSDICT
if "%CHOICE%"=="6" goto :RUN_OPTIMIZER
if "%CHOICE%"=="7" goto :RUN_OU_EXPORTER
if "%CHOICE%"=="8" goto :RUN_AUTOCLEAN
if "%CHOICE%"=="9" goto :RUN_INSTALLER
if "%CHOICE%"=="0" goto :EXIT_PROGRAM

echo [ERROR] Invalid selection. Please enter a number between 0 and 9.
timeout /t 2 >nul
goto :MAIN_MENU

:RUN_DIFFTRAINER
echo [LAUNCH] Starting DiffTrainer Desktop GUI...
echo [LAUNCH] difftrainer.py >> "%LOG_FILE%"
if defined GUI_PYTHON_EXE (
    echo [INFO] Desktop GUI Python: "%GUI_PYTHON_EXE%"
    "%GUI_PYTHON_EXE%" "%SCRIPT_DIR%difftrainer.py"
) else (
    echo [ERROR] No Python interpreter with tkinter found for Desktop GUI.
    echo [INFO] Embedded runtime\python.exe does not include tkinter.
    echo [INFO] Launching DiffSinger WebUI ^(Gradio^) instead...
    echo [FALLBACK] app.py ^(no tkinter^) >> "%LOG_FILE%"
    "%PYTHON_EXE%" "%SCRIPT_DIR%app.py"
)
goto :MENU_RETURN

:RUN_WEBUI
echo [LAUNCH] Starting DiffSinger WebUI...
echo [LAUNCH] app.py >> "%LOG_FILE%"
"%PYTHON_EXE%" "%SCRIPT_DIR%app.py"
goto :MENU_RETURN

:RUN_QUICKINFERENCE
echo [LAUNCH] Starting Quick Inference Tool...
echo [LAUNCH] quickinference.py >> "%LOG_FILE%"
if defined GUI_PYTHON_EXE (
    echo [INFO] Desktop GUI Python: "%GUI_PYTHON_EXE%"
    "%GUI_PYTHON_EXE%" "%SCRIPT_DIR%quickinference.py"
) else (
    echo [ERROR] No Python interpreter with tkinter found for Quick Inference GUI.
    echo [INFO] Please use Option [2] DiffSinger WebUI or install Python with Tcl/Tk.
)
goto :MENU_RETURN

:RUN_PIPELINE
echo [LAUNCH] Starting 1-Click Auto Pipeline...
echo [LAUNCH] auto_pipeline.py >> "%LOG_FILE%"
set /p "EXP_NAME=Enter Experiment Name: "
if "%EXP_NAME%"=="" (
    echo [ERROR] Experiment name is required.
    pause
    goto :MAIN_MENU
)
set "CFG_FILE=configs\variance.yaml"
set /p "CFG_INP=Enter Config File [Default: %CFG_FILE%]: "
if not "%CFG_INP%"=="" set "CFG_FILE=%CFG_INP%"
"%PYTHON_EXE%" "%SCRIPT_DIR%auto_pipeline.py" --config "%CFG_FILE%" --exp_name "%EXP_NAME%"
goto :MENU_RETURN

:RUN_AUTODSDICT
echo [LAUNCH] Calling AutoDsDict Generator...
echo [LAUNCH] Run_AutoDsDict.bat >> "%LOG_FILE%"
call "%SCRIPT_DIR%AI_Agent_Commands_And_Archive\Command_Runners\Run_AutoDsDict.bat"
goto :MAIN_MENU

:RUN_OPTIMIZER
echo [LAUNCH] Calling DiffSinger Suite Optimizer...
echo [LAUNCH] Run_DiffSinger_Optimizer.bat >> "%LOG_FILE%"
call "%SCRIPT_DIR%AI_Agent_Commands_And_Archive\Command_Runners\Run_DiffSinger_Optimizer.bat"
goto :MAIN_MENU

:RUN_OU_EXPORTER
echo [LAUNCH] Calling OpenUtau Voicebank Exporter...
echo [LAUNCH] Run_OU_Voicebank_Exporter.bat >> "%LOG_FILE%"
call "%SCRIPT_DIR%AI_Agent_Commands_And_Archive\Command_Runners\Run_OU_Voicebank_Exporter.bat"
goto :MAIN_MENU

:RUN_AUTOCLEAN
echo [LAUNCH] Running Audio AutoClean Utility...
echo [LAUNCH] autoclean.py >> "%LOG_FILE%"
set /p "CLEAN_DIR=Enter path of folder to clean: "
if exist "%CLEAN_DIR%" (
    "%PYTHON_EXE%" "%SCRIPT_DIR%autoclean.py" "%CLEAN_DIR%"
) else (
    echo [ERROR] Directory not found: "%CLEAN_DIR%"
)
goto :MENU_RETURN

:RUN_INSTALLER
echo [LAUNCH] Starting Install-File.bat...
echo [LAUNCH] Install-File.bat >> "%LOG_FILE%"
call "%SCRIPT_DIR%Install-File.bat"
goto :MAIN_MENU

:MENU_RETURN
echo.
echo [INFO] Execution completed.
pause
goto :MAIN_MENU

:EXIT_PROGRAM
echo [EXIT] Terminating Master Launcher.
echo [LOG END] Session finished at %date% %time% >> "%LOG_FILE%"
exit /b 0

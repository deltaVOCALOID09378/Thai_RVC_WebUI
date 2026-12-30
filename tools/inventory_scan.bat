@echo off
:: ============================================================================
:: Date        : 29/12/2569 BE (29 December 2026 CE)
:: File Name   : inventory_scan.bat
:: Version     : v1.1
:: Target Path : tools/inventory_scan.bat
:: Purpose     : Read-only file inventory scanner wrapper with persistent log
:: ============================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0.."
if not exist "logs" mkdir "logs"
set "LOG_FILE=logs\inventory_scan.log"
echo ============================================================================ >> "%LOG_FILE%"
echo [START] %date% %time% - Launching inventory_scan.bat (v1.1) >> "%LOG_FILE%"
if exist "runtime\python.exe" (
    echo [INFO] Running tools\inventory_scan.py via runtime\python.exe >> "%LOG_FILE%"
    "runtime\python.exe" "tools\inventory_scan.py" >> "%LOG_FILE%" 2>&1
    set "EXIT_CODE=!errorlevel!"
) else (
    echo [WARN] runtime\python.exe not found, running fallback counter >> "%LOG_FILE%"
    set count=0
    for /r %%f in (*) do set /a count+=1
    echo TOTAL FILES: !count! >> "%LOG_FILE%"
    set "EXIT_CODE=0"
)
echo [END] %date% %time% - Finished with exit code !EXIT_CODE! >> "%LOG_FILE%"
type "%LOG_FILE%"
exit /b !EXIT_CODE!

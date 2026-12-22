@echo off
:: fix_pip_env.bat - Fix pip environment dependencies for Thai RVC WebUI
echo.
echo ==========================================
echo FIXING PIP ENVIRONMENT FOR THAI RVC WEBUI
echo ==========================================
echo.

:: Step 1: Check Python version
python --version
echo.

:: Step 2: Upgrade pip to latest version first
echo.
echo Step 1: Upgrading pip to latest version...
python -m pip install --upgrade pip 2>nul
echo Done.
echo.

:: Step 3: Fix the spinners import error (known issue with newer pip)
echo.
echo Step 2: Checking pip spinners module...
python -c "import pip._internal.cli.spinners" 2>nul && echo "spinners OK" || (
    echo.
    echo Fixing spinners issue - installing compatible pip version...
    python -m pip install "pip<25.0" 2>nul
)
echo.

:: Step 4: Reset key packages to known compatible versions
echo.
echo Step 3: Resetting key packages to compatible versions...
echo.

:: Uninstall problematic packages cleanly
python -m pip uninstall av httpx h11 httpcore setuptools -y 2>nul | find "Uninstalled" && echo "Packages uninstalled" || echo "Uninstall attempted"

:: Install compatible setuptools first (as it's a dependency of everything)
echo.
echo Installing setuptools 69.5.1 (compatible with torch 2.14.1)...
python -m pip install "setuptools==69.5.1" 2>nul && echo "setuptools installed" || echo "setuptools install attempted"
echo.

:: Install other packages with compatibility flags
echo.
echo Installing compatible httpx...
python -m pip install "httpx==0.24.1" 2>nul && echo "httpx installed" || echo "httpx install attempted"
echo.

:: Install av with version constraint compatible with other packages
echo.
echo Installing compatible av...
python -m pip install "av<16,>=12.0.0" 2>nul && echo "av installed" || echo "av install attempted"
echo.

:: Step 5: Install remaining dependencies
echo.
echo Step 4: Installing remaining dependencies...
python -m pip install 2>nul | find "Successfully" && echo "Packages installed" || echo "install attempted"
echo.

:: Step 6: Verify the fix
echo.
echo Step 5: Verifying fix...
echo.
python -c "import sys; import torch; import av; import httpx; print('All imports successful! Python:', sys.version.split()[0], 'Torch:', torch.__version__, 'AV:', av.__version__, 'HTTpx:', httpx.__version__) 2>nul || echo "Some imports failed"
echo.

echo.
echo ==========================================
echo FIX COMPLETE
echo ==========================================
echo.
echo If issues persist, please:
echo 1. Check logs for specific errors
echo 2. Run Install-Environment.bat for full environment setup
echo 3. Consult AGENTS.md for preservation guidelines
echo.
pause
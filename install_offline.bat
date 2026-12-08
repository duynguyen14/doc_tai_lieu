@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"
set "VENV_DIR=%~dp0.venv-cpu"

echo [1/4] Checking Python version (requires Python 3.13 x64)...
python --version
if errorlevel 1 (
    echo ERROR: python not found in PATH. Install Python 3.13.x 64-bit first.
    pause
    exit /b 1
)

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [2/4] Creating virtual environment at "%VENV_DIR%"...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 exit /b 1
) else (
    echo [2/4] Reusing existing virtual environment at "%VENV_DIR%"...
)

echo [3/4] Verifying and installing offline wheels from .\wheelhouse (no Internet)...
"%VENV_DIR%\Scripts\python.exe" -m tools.offline verify --wheelhouse "%~dp0wheelhouse"
if errorlevel 1 exit /b 1

"%VENV_DIR%\Scripts\python.exe" -m tools.offline install --wheelhouse "%~dp0wheelhouse"
if errorlevel 1 exit /b 1

echo [4/4] Validating local models and .env configuration...
"%VENV_DIR%\Scripts\python.exe" -c "from app.core.config import get_settings; from app.assets import validate_assets; s = get_settings(); [validate_assets(s, group=g) for g in ('ocr', 'mrz', 'extraction')]; print('ALL MODEL ASSETS VALIDATED OK!')"
if errorlevel 1 exit /b 1

echo.
echo Offline installation complete! Start the server with: run_offline.bat
pause

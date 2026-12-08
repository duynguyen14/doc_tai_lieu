@echo off
setlocal

cd /d "%~dp0"
set "VENV_DIR=%~dp0.venv-cpu"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True"
set "CUDA_VISIBLE_DEVICES="

if not exist "%~dp0logs" mkdir "%~dp0logs"

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo ERROR: Virtual environment not found. Please run install_offline.bat first.
    pause
    exit /b 1
)

echo Starting Document Extraction CPU Stack (MRZ:18007, OCR:18001, API:18002)...
"%VENV_DIR%\Scripts\python.exe" -m tools.run

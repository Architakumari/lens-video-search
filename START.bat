@echo off
echo ============================================
echo   LENS - Video Search Engine Setup
echo ============================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.11 from python.org
    pause
    exit /b
)

:: Create venv if not exists
if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
)

:: Activate
call .venv\Scripts\activate.bat

:: Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip --quiet

:: Install torch CPU
echo Installing PyTorch (CPU)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --quiet

:: Install rest
echo Installing other packages...
pip install open-clip-torch opencv-python-headless faiss-cpu fastapi "uvicorn[standard]" python-multipart loguru pillow numpy scenedetect --quiet

echo.
echo ============================================
echo   Setup complete! Starting server...
echo   Open http://localhost:8000 in browser
echo ============================================
echo.

python run.py
pause

@echo off
REM X-Learn AI - one-time setup. Double-click this file.
cd /d "%~dp0"
echo [1/3] Creating the .venv environment (skipped if it exists)...
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if errorlevel 1 ( echo Python not found. Install Python 3.11-3.13 from python.org. & pause & exit /b 1 )
echo [2/3] Installing packages (about 600 MB the first time)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 ( echo Install failed - send a screenshot. & pause & exit /b 1 )
echo [3/3] Checking...
".venv\Scripts\python.exe" -c "import tensorflow as tf, keras, cv2, streamlit; print('TensorFlow', tf.__version__, 'OK')"
echo.
echo Done. Double-click run_app.bat to start the app.
pause

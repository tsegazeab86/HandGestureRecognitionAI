@echo off
setlocal
cd /d "%~dp0"

echo ======================================================
echo   Hand Gesture Recognition AI - Windows EXE Builder
echo ======================================================
echo.

set "SCRIPT=main_gui_control.py"

if not exist "%SCRIPT%" (
    echo ERROR: %SCRIPT% was not found in:
    echo %CD%
    echo.
    echo Available GUI files may include main_gui.py or main_gui_ml.py.
    echo Open this BAT file in Notepad and change SCRIPT to the GUI file you use.
    pause
    exit /b 1
)

if not exist "gesture_features.py" (
    echo ERROR: gesture_features.py was not found.
    pause
    exit /b 1
)
if not exist "hand_landmarker.task" (
    echo ERROR: hand_landmarker.task was not found.
    pause
    exit /b 1
)
if not exist "gesture_classifier.joblib" (
    echo ERROR: gesture_classifier.joblib was not found.
    pause
    exit /b 1
)

echo Checking PyInstaller...
python -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
    echo PyInstaller is not installed. Installing it now...
    python -m pip install pyinstaller
    if errorlevel 1 (
        echo ERROR: Could not install PyInstaller.
        echo Check that Python and pip work in this terminal.
        pause
        exit /b 1
    )
)

echo.
echo Building from %SCRIPT%...
echo This can take several minutes. Please keep this window open.
echo.

python -m PyInstaller --noconfirm --clean --onedir --console --name HandGestureAI ^
  --collect-all mediapipe ^
  --collect-all cv2 ^
  --collect-all sklearn ^
  --collect-all joblib ^
  --collect-all PIL ^
  --hidden-import=gesture_features ^
  --hidden-import=scipy._external.array_api_compat.numpy.fft ^
  --add-data "hand_landmarker.task;." ^
  --add-data "gesture_classifier.joblib;." ^
  "%SCRIPT%"

if errorlevel 1 (
    echo.
    echo BUILD FAILED. Copy the complete error message and send it for troubleshooting.
    pause
    exit /b 1
)

echo.
echo ======================================================
echo BUILD FINISHED
 echo Run: dist\HandGestureAI\HandGestureAI.exe
 echo Keep the complete dist\HandGestureAI folder together.
echo ======================================================
pause
endlocal

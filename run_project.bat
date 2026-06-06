@echo off
setlocal

REM Move to the folder where this batch file is located.
cd /d "%~dp0"

REM Use the local virtual environment if it already exists.
if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else (
    REM Fall back to python from PATH if the virtual environment is missing.
    set "PYTHON=python"
)

REM Install the required packages before running the assignment script.
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Failed to install requirements.
    exit /b 1
)

REM Run the complete machine learning assignment workflow.
"%PYTHON%" -u seizure_assignment.py
if errorlevel 1 (
    echo Project run failed.
    exit /b 1
)

echo.
echo Project completed. Check the results folder.
pause

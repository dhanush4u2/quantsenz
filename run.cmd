@echo off
setlocal EnableExtensions

cd /d "%~dp0"

set "SERVER_URL=http://127.0.0.1:8000"
set "VENV_PY=%~dp0venv\Scripts\python.exe"

if exist "%VENV_PY%" (
    set "PYTHON=%VENV_PY%"
) else (
    set "PYTHON=python"
)

for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:":8000 .*LISTENING"') do (
    set "PORT_PID=%%P"
)

if defined PORT_PID (
    echo QuantSense is already running on port 8000.
    echo Opening the frontend at %SERVER_URL% ...
    start "" "%SERVER_URL%"
    exit /b 0
)

echo Starting QuantSense server on %SERVER_URL% ...
start "" /B "%PYTHON%" -c "import time, webbrowser; time.sleep(10); webbrowser.open('http://127.0.0.1:8000')"
"%PYTHON%" api\server.py
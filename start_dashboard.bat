@echo off
setlocal
cd /d "%~dp0"

if not exist "outputs\metrics.json" (
    echo [Fine Radar] Warning: outputs\metrics.json not found.
    echo Run "python -m fine_radar.train" first if the dashboard appears empty.
)

set "PYTHONPATH=src;."
set "PYTHON_CMD=python"
if exist ".venv\Scripts\python.exe" set "PYTHON_CMD=.venv\Scripts\python.exe"

echo [Fine Radar] Starting dashboard at http://127.0.0.1:8000 ...
echo Press Ctrl+C in this window to stop the server.
start "" "http://127.0.0.1:8000"
"%PYTHON_CMD%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
endlocal

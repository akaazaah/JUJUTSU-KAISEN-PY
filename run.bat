@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  where uv >nul 2>nul
  if errorlevel 1 (
    echo [crow-jutsu-cam] uv was not found. Install it from https://docs.astral.sh/uv/ and run this file again.
    pause
    exit /b 1
  )
  echo [crow-jutsu-cam] first run: installing dependencies with uv...
  uv sync
  if errorlevel 1 (
    echo [crow-jutsu-cam] dependency install failed.
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" main.py %*
if errorlevel 1 (
  echo.
  echo [crow-jutsu-cam] exited with an error. If no webcam was found, try: run.bat --camera 1   or   run.bat --demo
  pause
)
endlocal

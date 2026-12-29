@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Run setup first: py -3.11 -m venv .venv
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run main.py
pause

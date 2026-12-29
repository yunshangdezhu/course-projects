@echo off
chcp 65001 >nul
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "源码\app_gui.py"
) else (
  python "源码\app_gui.py"
)
if errorlevel 1 pause

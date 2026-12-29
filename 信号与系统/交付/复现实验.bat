@echo off
chcp 65001 >nul
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "源码\run_experiment.py"
) else (
  python "源码\run_experiment.py"
)
pause

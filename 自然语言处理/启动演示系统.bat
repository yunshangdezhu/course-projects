@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY_EXE="
if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if %errorlevel% equ 0 (
        set "PY_EXE=python"
    )
)

if "%PY_EXE%"=="" (
    echo [错误] 未找到 Python 环境！
    echo 如在全新电脑上首次运行，请先阅读「全新电脑部署说明.md」，安装 Python 3.10~3.12 后双击「全新电脑一键安装依赖.bat」。
    pause
    exit /b 1
)

echo 正在启动【中文医疗问询意图识别与智能分诊原型系统】...
echo 使用解释器：%PY_EXE%
echo 首次加载离线 MedBERT 模型约需 3~6 秒，请稍候...
echo.
"%PY_EXE%" "src\app_demo.py" --port 8000
if %errorlevel% neq 0 (
    echo.
    echo [提示] 启动失败。如提示缺少依赖库，请先双击运行「全新电脑一键安装依赖.bat」。
    echo        如提示 8000 端口被占用，可改用命令：%PY_EXE% src\app_demo.py --port 8080
)
pause

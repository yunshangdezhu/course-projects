@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   中文医疗问询智能分诊原型系统 — 全新电脑一键安装依赖脚本
echo ============================================================
echo.

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [错误] 当前电脑未检测到 Python！
    echo 请先安装 Python 3.10 ~ 3.12（64位），安装时务必勾选 "Add python.exe to PATH"。
    echo 官网下载地址：https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

python --version
echo.
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 正在创建独立虚拟环境 .venv ...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo [错误] 创建虚拟环境失败，请确认 Python 版本为 3.10~3.12。
        pause
        exit /b 1
    )
) else (
    echo [1/3] 检测到已有虚拟环境 .venv，直接复用。
)

echo [2/3] 正在升级 pip（使用清华镜像源）...
".venv\Scripts\python.exe" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

echo [3/3] 正在安装现场演示所需全部依赖（默认 CPU 版 PyTorch，普通笔记本/教室电脑即可直接运行）...
".venv\Scripts\python.exe" -m pip install -r requirements_demo.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if %errorlevel% neq 0 (
    echo.
    echo [提示] 安装过程出现错误，请检查网络连接，或查看「全新电脑部署说明.md」手动执行安装命令。
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   依赖安装完成！
echo   现在可直接双击「启动演示系统.bat」打开浏览器体验（无需联网下载模型）。
echo   如需重新绘图或重新生成 PPT/Word，可执行：
echo     .venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
echo ============================================================
pause

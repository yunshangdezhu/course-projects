@echo off
setlocal

if not exist build mkdir build

where cl >nul 2>nul
if %errorlevel%==0 goto :build_msvc

set "VCVARS="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" call :try_vswhere
if defined VCVARS goto :init_msvc

call :try_vs "C:\Program Files\Microsoft Visual Studio\18\Community"
call :try_vs "C:\Program Files\Microsoft Visual Studio\18\Professional"
call :try_vs "C:\Program Files\Microsoft Visual Studio\18\Enterprise"
call :try_vs "C:\Program Files\Microsoft Visual Studio\18\BuildTools"
call :try_vs "C:\Program Files\Microsoft Visual Studio\2022\Community"
call :try_vs "C:\Program Files\Microsoft Visual Studio\2022\Professional"
call :try_vs "C:\Program Files\Microsoft Visual Studio\2022\Enterprise"
call :try_vs "C:\Program Files\Microsoft Visual Studio\2022\BuildTools"
call :try_vs "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
call :try_vs "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community"
call :try_vs "C:\Program Files (x86)\Microsoft Visual Studio\2019\Professional"
call :try_vs "C:\Program Files (x86)\Microsoft Visual Studio\2019\Enterprise"
call :try_vs "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"
call :try_vs "C:\Program Files (x86)\Microsoft Visual Studio\2017\Community"
call :try_vs "C:\Program Files (x86)\Microsoft Visual Studio\2017\BuildTools"
if defined VCVARS goto :init_msvc

where g++ >nul 2>nul
if %errorlevel%==0 goto :build_mingw

echo [ERROR] No MSVC (cl) or MinGW (g++) compiler found.
exit /b 1

:try_vswhere
for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call :try_vs "%%I"
if not defined VCVARS (
    for /f "usebackq delims=" %%I in (`"%VSWHERE%" -all -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call :try_vs "%%I"
)
exit /b 0

:try_vs
if defined VCVARS exit /b 0
if exist "%~1\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%~1\VC\Auxiliary\Build\vcvars64.bat"
exit /b 0

:init_msvc
call "%VCVARS%" >nul
if errorlevel 1 (
    echo [ERROR] Failed to initialize MSVC environment.
    exit /b 1
)

:build_msvc
echo [MSVC] Building ShapeStudio.exe with static CRT (/MT)...
cl /nologo /std:c++17 /EHsc /O2 /MT /W3 /utf-8 /DUNICODE /D_UNICODE /Isrc ^
   /Fobuild\ /Febuild\ShapeStudio.exe ^
   src\Shape.cpp src\ShapeDocument.cpp src\ShapeStudioApp.cpp ^
   gdiplus.lib comdlg32.lib user32.lib gdi32.lib ole32.lib ^
   /link /SUBSYSTEM:WINDOWS /MANIFEST:EMBED
if errorlevel 1 exit /b 1
del /q build\*.obj 2>nul
del /q build\*.manifest 2>nul
echo [OK] Built build\ShapeStudio.exe
exit /b 0

:build_mingw
echo [MinGW] Building ShapeStudio.exe...
g++ -std=c++17 -O2 -Wall -static -mwindows -municode -DUNICODE -D_UNICODE -Isrc ^
    src\Shape.cpp src\ShapeDocument.cpp src\ShapeStudioApp.cpp ^
    -lgdiplus -lcomdlg32 -luser32 -lgdi32 -lole32 ^
    -o build\ShapeStudio.exe
if errorlevel 1 exit /b 1
echo [OK] Built build\ShapeStudio.exe
exit /b 0

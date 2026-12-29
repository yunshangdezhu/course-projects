@echo off
chcp 65001 >nul
setlocal
set "PY=C:\Users\yunshangdezhuc\AppData\Local\Programs\Python\Python314\python.exe"
if "%~1"=="" goto usage
set "TEST_DIR=%~1"
if "%TEST_DIR:~-1%"=="\" set "TEST_DIR=%TEST_DIR:~0,-1%"
set "STU_ID=25124332"
set "FIRST2=%~2"
if "%FIRST2%"=="" goto run_default
if "%FIRST2:~0,1%"=="-" goto run_flags
set "STU_ID=%~2"
"%PY%" "%~dp0src\predict.py" --test_dir "%TEST_DIR%" --student_id "%STU_ID%" --ensemble "%~dp0outputs\final\ensemble_fast.json" %3 %4 %5 %6 %7 %8
goto done
:run_default
"%PY%" "%~dp0src\predict.py" --test_dir "%TEST_DIR%" --student_id "%STU_ID%" --ensemble "%~dp0outputs\final\ensemble_fast.json"
goto done
:run_flags
"%PY%" "%~dp0src\predict.py" --test_dir "%TEST_DIR%" --student_id "%STU_ID%" --ensemble "%~dp0outputs\final\ensemble_fast.json" %2 %3 %4 %5 %6 %7 %8
goto done
:usage
echo ============================================================
echo   Nucleus 4-Class Classifier (25-Model Fast Backup, ID 25124332)
echo ============================================================
echo Drag and drop the test folder or .zip onto this .bat file!
echo CLI: run_predict.bat "path_to_test.zip"
echo 0.2s format switch: run_predict.bat "path_to_test.zip" --from_probs --label_format int --no_ext
pause
exit /b 1
:done
set "RC=%ERRORLEVEL%"
if defined NO_PAUSE exit /b %RC%
setlocal enabledelayedexpansion
set "_CL=!cmdcmdline!"
if not "!_CL:%~nx0=!"=="!_CL!" (
    echo.
    pause
)
exit /b %RC%

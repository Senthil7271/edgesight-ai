@echo off
REM ==============================================================================
REM EdgeSight AI - Windows Laptop Launcher (ONNX Runtime CPU + Webcam)
REM ==============================================================================
setlocal
cd /d "%~dp0"

set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1

echo ==============================================================================
echo Launching EdgeSight AI Vision Suite on Windows Laptop...
echo ==============================================================================

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py %*
    goto :done
)

py -3.11 --version >nul 2>&1
if %errorlevel%==0 (
    py -3.11 main.py %*
    goto :done
)

python main.py %*

:done
endlocal

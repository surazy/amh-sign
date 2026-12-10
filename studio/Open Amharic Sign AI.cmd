@echo off
setlocal
set OPENBLAS_NUM_THREADS=1
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0amharic_sign_gui.py"
) else if exist "%~dp0..\.venv\Scripts\python.exe" (
    "%~dp0..\.venv\Scripts\python.exe" "%~dp0amharic_sign_gui.py"
) else if exist "%~dp0..\..\work\smplx-env\Scripts\python.exe" (
    "%~dp0..\..\work\smplx-env\Scripts\python.exe" "%~dp0amharic_sign_gui.py"
) else (
    python "%~dp0amharic_sign_gui.py"
)
if errorlevel 1 pause

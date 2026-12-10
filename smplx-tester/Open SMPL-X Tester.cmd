@echo off
setlocal
set OPENBLAS_NUM_THREADS=1
"%~dp0.venv\Scripts\python.exe" "%~dp0smplx_picker.py"
if errorlevel 1 pause

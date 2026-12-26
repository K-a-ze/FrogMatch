@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist .venv\Scripts\python.exe (
 echo Run the installer first.
 pause
 exit /b 1
)
.venv\Scripts\python.exe -X utf8 launch.py
if errorlevel 1 pause

@echo off
rem Show whether it records, and the last reading. See docs\BRONKHORST.md. Uses the same Python as the dashboard.
set "PYTHON=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" "%~dp0..\bronkhorst_logger.py" status
echo.
pause

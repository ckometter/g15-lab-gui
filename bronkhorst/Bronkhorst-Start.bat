@echo off
rem Switch the recording on. See docs\BRONKHORST.md. Uses the same Python as the dashboard.
set "PYTHON=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" "%~dp0..\bronkhorst_logger.py" start
echo.
pause

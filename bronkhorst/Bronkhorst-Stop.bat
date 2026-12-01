@echo off
rem Switch the recording off; it stays off. COM4 is then free for FlowSuite. See docs\BRONKHORST.md. Uses the same Python as the dashboard.
set "PYTHON=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" "%~dp0..\bronkhorst_logger.py" stop
echo.
pause

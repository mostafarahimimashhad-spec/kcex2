@echo off
setlocal
cd /d %~dp0
python -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
python research.py --days 365
if errorlevel 1 exit /b 1
python research.py --days 30
if errorlevel 1 exit /b 1
echo Both factor tests finished. See results\365d and results\30d.

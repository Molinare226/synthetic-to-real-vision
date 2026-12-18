@echo off
cd /d "%~dp0"
set PYTHONPATH=src
.venv\Scripts\python.exe -m segment_ocr.glucose_api --open
pause

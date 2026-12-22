@echo off
cd /d "%~dp0"
py -3.12 download_brats_data.py
if errorlevel 1 echo Download or validation failed. See the message above.
pause

@echo off
rem DeepFaceLive + dfl_upgrade installer / updater
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0DFL_Setup.ps1" %*
pause

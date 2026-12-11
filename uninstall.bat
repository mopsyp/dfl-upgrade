@echo off
cd /d "%~dp0"
echo Restores the original DeepFaceLive files and deletes the upgrade Python env.
echo Your userdata folder is not touched.
choice /M "Continue"
if errorlevel 2 exit /b
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% dfl_upgrade.py uninstall
pause

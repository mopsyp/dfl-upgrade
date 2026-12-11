@echo off
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% dfl_upgrade.py install --backend nvidia
pause

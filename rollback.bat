@echo off
cd /d "%~dp0"
echo Wraca do poprzedniej wersji dfl_upgrade.
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% dfl_upgrade.py update --rollback
pause

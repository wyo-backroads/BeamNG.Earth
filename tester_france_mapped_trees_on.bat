@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if errorlevel 1 exit /b 1
set "BNE_FR_MAPPED_TREES=on"
echo French gardens / mapped trees on / Dense vegetation
call ".\tester_france_cover_dense.bat" %*
exit /b %errorlevel%

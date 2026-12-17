@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if errorlevel 1 exit /b 1
set "BNE_VEG_OVERHAUL=on"
set "BNE_FR_COVER=scatter"
echo France cover test / scatter / vegetation overhaul ON
call ".\tester_france.bat" %*
exit /b %errorlevel%

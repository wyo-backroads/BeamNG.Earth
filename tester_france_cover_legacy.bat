@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if errorlevel 1 exit /b 1
set "BNE_VEG_OVERHAUL=off"
set "BNE_FR_COVER=off"
echo France cover test / legacy / vegetation overhaul OFF
call ".\tester_france.bat" %*
exit /b %errorlevel%

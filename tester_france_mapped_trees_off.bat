@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if errorlevel 1 exit /b 1
set "BNE_FR_MAPPED_TREES=off"
echo French gardens / mapped trees off / Dense vegetation
call ".\tester_france_cover_dense.bat" %*
exit /b %errorlevel%

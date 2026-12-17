@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "BNE_EU_ROAD_DETAILS=on"
set "BNE_TOWNSIGNS=off"
set "BNE_FR_ROADS=on"
set "BNE_FR_HOUSES=on"
set "BNE_FR_HOUSES_INFER=on"
if exist "%~dp0build\regional-pr505-eb73b0f7\manifest.json" set "BNE_REGIONAL_DIR=%~dp0build\regional-pr505-eb73b0f7"
echo BeamNG.Earth French Scenery Tester
echo France V4.2.1 - Optimized / BeamNG.Earth 1.11.2
set "BNE_FR_CLIFF_MODE=A"
set "BNGEARTH_PERF_REPORT="
set "FR_LAUNCH="
:arguments
if "%~1"=="" goto ready
if /i "%~1"=="--launch-game" (
  set "FR_LAUNCH=1"
) else if /i "%~1"=="--performance-report" (
  set "BNGEARTH_PERF_REPORT=1"
) else if /i "%~1"=="--cliff-test" (
  set "BNE_FR_CLIFF_MODE="
  for %%G in (A B C D) do if /i "%~2"=="%%G" set "BNE_FR_CLIFF_MODE=%%G"
  if not defined BNE_FR_CLIFF_MODE goto usage
  shift
) else goto usage
shift
goto arguments
:usage
echo Usage: tester_france.bat [--cliff-test A/B/C/D] [--performance-report] [--launch-game]
exit /b 2
:ready
if "%BNE_FR_CLIFF_MODE%"=="D" set "BNE_CLIFFS=off"
echo Cliff diagnostic %BNE_FR_CLIFF_MODE% [A full, B stock contact, C no contact, D cliffs off]
if not defined FR_LAUNCH echo Launch BeamNG.drive manually after the server is ready.
rem Use Dense for this run. Keep explicit comparison profiles and leave the player's settings file alone.
if not defined BNE_VEG_OVERHAUL if not defined BNE_FR_COVER echo France V4.2 / Dense vegetation ON for this session
if not defined BNE_VEG_OVERHAUL set "BNE_VEG_OVERHAUL=on"
if not defined BNE_FR_COVER set "BNE_FR_COVER=dense"
echo Gardez cette fenetre ouverte pendant la partie.
if defined FR_LAUNCH goto launch_game
call .\run_server.bat -- --regional-poles europe
exit /b %errorlevel%

:launch_game
call .\run_server.bat --launch-game -- --regional-poles europe
exit /b %errorlevel%

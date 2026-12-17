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
rem Use Dense for this run. Keep explicit comparison profiles and leave the player's settings file alone.
if not defined BNE_VEG_OVERHAUL if not defined BNE_FR_COVER echo France V4.2 / Dense vegetation ON for this session
if not defined BNE_VEG_OVERHAUL set "BNE_VEG_OVERHAUL=on"
if not defined BNE_FR_COVER set "BNE_FR_COVER=dense"
echo Gardez cette fenetre ouverte pendant la partie.
if /i "%~1"=="--launch-game" goto launch_game
call .\run_server.bat -- --regional-poles europe
exit /b %errorlevel%

:launch_game
call .\run_server.bat --launch-game -- --regional-poles europe
exit /b %errorlevel%

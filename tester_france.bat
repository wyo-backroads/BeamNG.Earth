@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if errorlevel 1 exit /b 1
set "BNE_EU_ROAD_DETAILS=on"
set "BNE_TOWNSIGNS=off"
set "BNE_FR_ROADS=on"
set "BNE_FR_HOUSES=on"
set "BNE_FR_HOUSES_INFER=on"
if exist "%~dp0build\regional-pr505-eb73b0f7\manifest.json" set "BNE_REGIONAL_DIR=%~dp0build\regional-pr505-eb73b0f7"
set "BNGE_FRANCE_PROFILE=quality"
set "BNGE_FRANCE_LAUNCH=game"
if /i "%~1"=="--server-only" set "BNGE_FRANCE_LAUNCH=server"
if /i "%~1"=="--preview-roads" set "BNGE_FRANCE_PROFILE=preview"
if /i "%~1"=="--classic-roads" set "BNGE_FRANCE_PROFILE=classic"
if /i "%~1"=="--saved" set "BNGE_FRANCE_PROFILE=saved"
echo BeamNG.Earth France V4.2 / 1.11.4-beta / %BNGE_FRANCE_PROFILE%
rem Use Dense for this run. Keep explicit comparison profiles and leave the player's settings file alone.
if /i not "%BNGE_FRANCE_PROFILE%"=="saved" (
    if not defined BNE_VEG_OVERHAUL if not defined BNE_FR_COVER echo France V4.2 / Dense vegetation ON for this session
    if not defined BNE_VEG_OVERHAUL set "BNE_VEG_OVERHAUL=on"
    if not defined BNE_FR_COVER set "BNE_FR_COVER=dense"
)
echo Gardez cette fenetre ouverte pendant la partie.
if /i "%~1"=="--launch-game" goto launch_game
call .\run_server.bat -- --regional-poles europe
exit /b %errorlevel%

:launch_game
call .\run_server.bat --launch-game -- --regional-poles europe
exit /b %errorlevel%

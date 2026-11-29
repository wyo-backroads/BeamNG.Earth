@echo off
setlocal
cd /d "%~dp0"

set "BNE_CH_SCENERY=on"
set "BNE_EU_ROAD_DETAILS=on"
set "BNE_TOWNSIGNS=on"
set "BNE_DIRSIGNS=on"
set "BNE_ROADSIGNS=on"
set "BNE_SIGNTAGS=on"

echo Swiss scenery mode for BeamNG.Earth.
echo Keep this window open while you play.
call "%~dp0run_server.bat" -- --regional-poles europe
endlocal

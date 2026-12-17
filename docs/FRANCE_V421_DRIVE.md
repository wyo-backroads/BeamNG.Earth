# Windows driving and crash checklist

**France V4.2.1 — Optimized**  
Based on BeamNG.Earth 1.11.2 with selected compatible upstream improvements.

## Start here

1. Close the other Earth server and BeamNG.drive. Keep your previous ZIP, any local edits, crash reports, logs and private cliff textures. Do not clear the cache. The original recovery source is 22c742b82bb25d6c20ffae3e32f2e1f51a683ea8.
2. Extract the entire ZIP with Windows Explorer or 7-Zip to a new short writable path such as C:\Earth421. Include the .venv folder. Open BeamNG.Earth-1.11.2-beta and check FRANCE_BUILD.json. Leave your existing tester folder intact.
3. Double-click **tester_france.bat**. It uses the bundled x64 runtime and matching earthfast.pyd. Allow the development mod refresh if prompted. This refresh updates the Earth mod in the selected game user profile. Back up an edited installed mod first. If no game folder is found, run BeamNG.drive once to create its user folder. You can explicitly select a user folder using the bundled interpreter and install.py with --no-venv and --user-dir.
4. Keep the server console open and wait for readiness. Launch BeamNG.drive manually, select Freeroam and the BeamNG.Earth level. Keep normal Internet access for map, imagery and regional downloads. The first visit can rebuild generated data and cook textures. No Steam launch, graphics preset, renderer or experimental setting is forced by normal startup.
5. Dense is the normal session default. Keep the regular 1.11.2 roads for comparisons. Enable Natural cliffs and Road-cut cliffs if previously disabled. Use the same saved detail, graphics and traffic choices for each test. Restart the server and game between comparisons. The supplied cover and mapped-tree launchers remain available. Closing a diagnostic run and starting the normal batch restores its session defaults. Saved game choices remain yours.

## First priority, crash isolation

Use Command Prompt in the extracted tester folder. Each command starts a separate run. Stop the previous server and game before each new run. Use --performance-report with the manual launcher. The separate --launch-game shortcut bypasses this report supervisor.

```bat
tester_france.bat --cliff-test A --performance-report
tester_france.bat --cliff-test B --performance-report
tester_france.bat --cliff-test C --performance-report
tester_france.bat --cliff-test D --performance-report
```

| Run | Purpose | Validate the comparison |
|---|---|---|
| A | Complete V4.2 scenery with repaired contact material | Expect contact true in the client sample. For the exact old code use the separate original recovery build. |
| B | Identical strip geometry using stock rocks_desert_ca | Expect contact true. If the log says INVALID test B, the stock material was unavailable. Discard that run. The stock look will differ. |
| C | Suppress contact strips on the client only | Expect contact false. Faces, talus, banks and cliff collision stay enabled. |
| D | Original dynamic cliff master switch off | Expect contact false. Compare remaining road and terrain behavior. This run deliberately changes dynamic cliff collision. |

Start on Vulkan at **44.34430, 3.39986**. Hold the same vehicle, camera and time of day. Start without traffic and record the initial quality setting. Wait for the scene to settle. Drive past 44.34233, 3.39830 and return. While parked, change Medium to High, wait 60 seconds, then High to Medium and wait 60 seconds. Repeat twice if stable. Alternate a long jump to Normandy with a return to the crash area three times. Wait for each load and log the time, visible objects, late terrain and any warnings. Stop on failure and preserve the evidence before another launch. Do not keep provoking a known failure. If stable, repeat the most informative pair with AI traffic and an alternative supported renderer chosen manually. No renderer switch has been tested in BeamNG here.

## Second priority, uninterrupted roads

| Order | Location | What to inspect from the vehicle |
|---|---|---|
| 1 | A13 Le Torpt, 49.33699, 0.37856 | Drive both carriageways across the intersecting road. Check the deck, approach, wheel contact, underpass, median and shoulders in both directions. Stop if there is a trench. |
| 2 | Beuzeville, 49.33756, 0.36510 and La Gohaigne, 49.3181, 0.3129 | Gantries, approach diagrams, destinations, exits, lane changes and barrier ends. |
| 3 | A29 Gonneville, 49.38368, 0.24724 and N1029, 49.48723, 0.21570 | Continuous protection, vegetation, toll lanes, equipment and signs. |
| 4 | A20 Noailles, 45.09877, 1.51877 and Rue du Midi, 45.09919, 1.52116 | Approach protection, lane taper, directions, roundabout guidance and duplicates. |
| 5 | A62 ramps, 43.81386, 1.35800 | Fuel and service access, greenery, advance and final signs. |
| 6 | Margny, 49.42798, 2.81905 | Mapped boundaries, shared dividers, hedges, driveways, lawns, buildings and tree positions. |
| 7 | Long-session coverage | Paris, Lille, Brive, Toulouse, Millau, Corsica, forest, mountain pass, coastal cliff and a border crossing. Note tunnel portals, floating meshes, delayed collision or repeated uploads. |

Use a controlled in-game environment for 130, 180 and 250 km/h passes. Begin with a cold visit and repeat without clearing the cache. Compare the same route with and without AI. Record whether assets are visible and collidable as you arrive, not just whether the server reports them.

## Keep the evidence

For normal driving with diagnostics, run `tester_france.bat --performance-report`. No diagnostic overlay is required. Check **performance\<session>\summary.txt** and **session.json** inside the tester. The supervisor refreshes them roughly every 10 seconds and on a clean shutdown. Server restarts can create separate session folders. Close the game first, wait for the next sample, then stop the server with Ctrl+C. Save both files with the game log, crash report if any and FRANCE_BUILD.json. Inspect private logs before sharing. The collector keeps numeric samples and counters locally and does not transmit the files. Existing upstream telemetry choices are separate.

In Windows Task Manager, enable Dedicated GPU memory and Shared GPU memory on the Details tab for BeamNG.drive.x64.exe and watch the GPU Performance pane. For a timestamped recording use Performance Monitor with GPU Process Memory, Dedicated Usage and Shared Usage, selecting instances containing the game PID. Sample every second. Include Process, Private Bytes and Working Set for the game and Python workers. Compare the same parked view after each return. Note both the peak during reload and the settled values after 60 seconds. Save Event Viewer Application and System entries for driver resets or application errors. A small last sample cannot exclude a shorter spike.

To recover the original tester, close both processes, extract the separately supplied original ZIP to its own folder and run its tester_france.bat to refresh the installed mod. No Git reset or deletion of cached maps is required.

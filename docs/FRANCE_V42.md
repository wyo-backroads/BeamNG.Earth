# French vegetation, gardens and mountain roads

## Run the V4.2 Windows tester

Close BeamNG.drive and the old server. Extract the complete French tester ZIP into a fresh folder so you can keep V4 for comparison. The tester includes matching native modules. You can skip the source build steps below.

Read [the integration report](FRANCE_V42_INTEGRATION.md) for V4.2 on 1.11.4-beta. Run `tester_france.bat` for the main drive (checks 01–21). It defaults to Dense even if the saved vegetation overhaul setting is off. Look for `Dense vegetation ON for this session` in the tester window. The French tester EXE uses the same script with `--launch-game`. Neither changes the saved vegetation preference.

The comparison launchers and explicit `BNE_VEG_OVERHAUL` and `BNE_FR_COVER` environment values still take precedence. If you need to force Dense regardless of those variables, use `tester_france_cover_dense.bat`. For the rails check with the overhaul disabled (26), run `tester_france_cover_legacy.bat` and switch grass off separately. Restore grass and restart with `tester_france.bat` afterwards.

Let the installer update the unpacked mod, keep the server window open and wait for the launcher to start BeamNG.drive with Vulkan. Choose Freeroam → BeamNG.Earth. Check the France landscape line in `%LOCALAPPDATA%\beamng-earth\logs\server.log` for `profile=dense`. Wait for terrain, vegetation and collision to settle before comparing views.

## Try a development copy on Windows

For a source build, use the V4.2 commit on `integration/france-v42-1.11.4-beta` and rebuild the native module. The integrated build requires the French functions in native version 702. Earlier standalone V4 and V4.2 used native version 699. The French server checks the new entry points and the mapped-tree audit signature at startup.

Leave any current tester and its binaries in their own directory. Close BeamNG and the running server. A native build needs 64-bit CPython 3.10 or newer, Git, the stable Rust MSVC toolchain, CMake and the Visual Studio C++ build tools with a Windows SDK. Open a 64-bit Developer PowerShell in the new checkout.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r server\requirements.txt
.\.venv\Scripts\python.exe tools\build_native.py
if ($LASTEXITCODE) { throw 'Native build failed' }
.\tester_france.bat
```

Use another supported installed Python version in the first command if needed. Allow the normal installer to prepare the matching mod in the selected BeamNG user folder. The installer replaces that folder's unpacked BeamNG.Earth mod. Use a separate game user folder for isolation. Keep the server window open and launch BeamNG.drive with Vulkan. Choose Freeroam → BeamNG.Earth. Check the server log under `%LOCALAPPDATA%\beamng-earth\logs` for the France landscape line. A mixed install or a missing native symbol needs a rebuild.

For a Linux source check, use the virtual environment and native build steps in CONTRIBUTING.md. Run `BNE_VEG_OVERHAUL=on BNE_FR_COVER=scatter bash ./tester_france.sh`. The experimental setting is separate from cliff detail.

## Controls

| Launch | Result |
| --- | --- |
| tester_france.bat | Defaults to the overhaul with Dense cover for this session, up to 9,000 singles per tile. |
| tester_france_cover_legacy.bat | Disables the overhaul for this session. Look for `overhaul=False` in the France landscape line. |
| tester_france_cover_baseline.bat | Forces the overhaul with V4 scatter rules, enhanced cover disabled. Other V4.2 changes stay active. |
| tester_france_cover_scatter.bat | Enhanced scatter, rows, intermediate shrubs and banks, 6,000 single rows per tile. |
| tester_france_cover_dense.bat | Same placements with up to 9,000 singles. |
| tester_france_cover_full.bat | Same placements with up to 15,000 singles. Use for diagnosis. |
| tester_france_mapped_trees_off.bat / tester_france_mapped_trees_on.bat | Compare mapped trees in Dense while keeping the legacy global switch unchanged. |

Stop the server between runs. Each wrapper scopes changes to that run. Retain the same camera, time, weather, season, field of view and traffic. Use High cliffs, High tree density, Normal tree distance and High ground cover for the integration profile. Use `--saved` for the older Medium cliff comparison. Recheck Medium tree density separately. Tree density, draw distance, grass, and cliff settings are independent.

Use the GE Lua console after the terrain loads. Record each result before changing anything.

```lua
dump(require('beamngEarth/groundcover').status())
dump(require('beamngEarth/trees').status())
require('beamngEarth/groundcover').setFrenchNearDensity(1.5)
require('beamngEarth/groundcover').setFrenchNearDensity(2)
require('beamngEarth/groundcover').setFrenchNearDensity(1)
```

Change one factor at a time and allow the scene to settle between commands. The factor changes the near natural and dry grass passes only, resets at level end and does not save a preference. The count of requested GroundCover elements measures attempts. The tree manager counts live Forest items, including scenery props. Record arriving, settled, teleported and returned views. Check both pending and retiring counts. Investigate rising live counts on identical return trips.

For a full rollback close the game and the development server and run the unchanged V4 launcher from its original directory to restore its matching mod. Keep the cache. The new plan format, road and vegetation keys isolate incompatible content. No new runtime data service is required.

## Engineering notes

* The existing national gate and layer evidence select the French rules. Existing measured canopy, paths, roads, water, managed fields, buildings and mapped boundaries constrain growth. The map cell owns the root. Surveyed points precede inferred rows, and unsafe moves are counted. Dry low bank plants on final grades require a verified footprint for changes of at least 1.5 m. Larger cuts use the wider contact check. Trees retain the original grade safeguard.
* Grading precedes single-row selection on enhanced tiles. Clumps have a separate 2,000-row allowance. Leafy silhouettes beyond ordinary near limits reuse a subset of the same stock plants. The full tile is still transmitted. Per-distance resending is outside this change.
* Garden geometry uses mapped runs, entrances, visibility, yard depth and occupied space. A gap can remain when the evidence is weak. The default base infrastructure reader is important for short property lines. The optional compact source can omit them. No cadastral ownership is inferred.
* French terrain probes can fit steel on a supported shoulder beside a sustained fall or keep a mapped parapet. The original global drop-rail option can be off while French road protection is active. The setting for foliage has no role in the decision.
* Narrow foot and cycle paths and deck approaches follow separate terrain rules. Integrated road plans use format 117. The map land-layer version changes for scrub. The legacy global natural-features switch, unrelated terrain controls and V4 cliff code remain available.
* Review tools, photographs, working data, benchmark fixtures and comparison reports stay outside the install. The normal source installer generates textures. Do not copy an unprocessed mod tree by hand.

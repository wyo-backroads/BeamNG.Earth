# Abandoned railways in the French tester

Open **BeamNG.Earth → Settings → World → Show abandoned railways**. A fresh French
installation starts with the switch off. A saved choice survives upgrades, quality changes
and restarts. Turn it on for the former appearance. Use **Restart world server** at the top
of the settings page. Wait for the world to reload before checking tracks or contact. If
the server cannot restart from the menu, close the tester and run `tester_france.bat`
again. No manual cache deletion is needed.

## What qualifies

The French profile hides a railway row only when all its mapped vertices lie in the
French department polygons and one of these conditions holds.

* The joined railway way is explicitly tagged `railway=abandoned`.
* No current railway value is available and the union of Overture `is_abandoned`
  intervals covers the whole segment, including any bridge sections.

A conflicting construction or disuse flag, a preserved or tourist line, another railway
classification or a gap in flag coverage keeps the row. A majority of abandoned flags
can affect the wear texture without justifying removal. A separate road, path, platform
or bridge record remains independent. A retired railway carrying its own rail-only
bridge disappears with its track. Nearby active lines keep shared crossing equipment.
The normal renderer still decides whether to draw each surviving feature.

## Startup and cache behavior

The Lua schema and the World page share `showAbandonedRailways` in
`settings/beamngEarth.json`. The restart supervisor applies this setting with
`experimental.py` before importing the world generator or starting workers. On adds
`BNE_SHOW_ABANDONED_RAILWAYS=on`. Off leaves it absent. Manual environment overrides
follow the other restart settings. The filter is scoped to French road scenery
(`BNE_FR_ROADS`). Other countries keep their existing behavior.

`MapData` joins current track tags to raw transportation records, then filters before
crossing promotion, curve fitting and adjacent-cell generation. This covers the tile
reader, parquet fallback and CIP cell data. Overture source arrays stay intact. If a
missing tag build arrives, the decoder reconsiders the original rows, so an active or
heritage classification can restore a line. Derived road cache keys include the
visibility policy. The normal startup switch keys separate plans, cell facts, terrain
and rendered outputs across restarts. Nothing is baked into the client asset files.

## Offline verification

Run the focused server, Lua and settings bridge checks from the repository root.

```sh
python tools/run_tests.py test_railvisibility test_experimental test_srvrestart test_railways test_railtags
python tools/run_lua_tests.py test_settings
node mod/tests/test_railvisibility.mjs
```

The JavaScript test can take an extracted `beamng_earth` mod directory as its first
argument. It exercises the shipped store with Vue state and the game transport stubbed.
It cannot confirm visibility, contact or frame time in BeamNG.drive.

`tools/audit_fr_railways.py --help` describes the independent replay. Use the survey
CSV from the evidence package and the same cached PMTiles and rail shards for all runs.
Set `BNE_REGIONAL_DIR` to the packaged regional directory. Run from a clean tester
environment, first against the original checkout with its matching native module and
`--mode baseline`, then against the candidate with `--mode hide`, `--mode show`, and
`--mode hide` in separate processes. For example, with the V4 source releases already
cached, the following exports a pair of adjacent road tiles for every development pin.
It also saves the split meshes for the selected survey window.

```sh
python tools/audit_fr_railways.py --tree . --cache MAP_CACHE --csv selection.csv \
  --release 2026-11-18.0 --week 2026-12-11T20:16:07Z --split dev --mode hide \
  --out hide-dev.jsonl --export shapes --lines 800311
```

Each replay keeps one transport cell in scope, uses a flat height datum and checks
serialized meshes in both tile orders. Triangle and byte counts refer to the two
tiles together. Grade plans, crossing props and decal counts are separate. This is
a repeatable generator check. Inspect terrain and drive both ways in the client for
final acceptance.

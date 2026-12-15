# Dry riverbank terrain in the French tester

On a sloping reach the ground used to dip twice. `SeaCarver._carve_lines` follows the mapped centreline, taking width evidence from the river outline when available. The native `carve_segments` writes positive depths under the channel and a ramp of negative depths up the bank. The ramp extends four metres. Beyond it the raster contains zero. The bilinear sample therefore tended back to zero at the outer edge. Even a tiny nonzero sample made `block_carve` cut high ground almost down to river level. The repeated trenches were already present before road grading, height quantization, diagonal splitting or cliff overlays.

## Repair

The extra arguments of `earthfast.sea_cell_lookup` are `bank_heights=None` and `bank_range=0.0`. Only the terrain call supplies them, for a sparse second lookup against the same four samples. The French tester checks the bundled department polygons at dry points where the old cap would lower the ground. The fit is independent of the order of the queries, camera anchor, grid or block. It applies with water enabled independently of cliff display settings.

At the outer edge the ramp uses its full height for an unsupported corner. An exact zero alongside a wet pixel can be the toe. That zero stays at the toe because the apron spans more than a pixel diagonal. If the original ground rises above the outer cap, a cubic transition recovers the excess rise over the same ramp. The local water level varies along the reach. The terrain stays between the original cut and the pre-carve ground. A sufficiently low bank keeps its original height. The lookup never digs farther or creates a wet sample.

The ordinary public depth, level, outline, River nodes and cached water rasters retain their meanings. The correction runs before road grading, deck seats, site pads, terrain quantization and TerrainBlock serialization. The far tiles that carve water use the same ground function. There is no new shape, collider, render pass, user setting, download or national preload. The new dry caps need a matching native build. The ordinary water raster folder can be reused.

## Reproduce

Prepare the selection, imagery-free elevation and map snapshots and wall sidecars as in [French cliff sampling](FR_CLIFF_SAMPLING.md). Include the separate `08` reference. Use `BNE_REGIONAL_DIR` with the same offline regional data while running the following commands from the updated checkout. Both server trees must contain matching release kernels.

```sh
.venv/bin/python tools/run_tests.py test_line_banks test_seacarve test_riverlines test_heightmap test_ground_rules
.venv/bin/python tools/audit_fr_shore.py before INPUT SHORE --tree PREVIOUS --split dev
.venv/bin/python tools/audit_fr_shore.py after INPUT SHORE --tree . --split dev
.venv/bin/python tools/audit_fr_shore.py compare INPUT SHORE --split dev --preview sh05 sh18 sh39
```

Repeat the three commands with `--split known` for 08 and with `--split held` only after freezing changes. Use `--preview all` for all paired views of the requested split. Once `dev` and `known` snapshots exist, run `.venv/bin/python tools/audit_fr_shore.py benchmark INPUT SHORE`. The benchmark alternates the two cap modes on one warmed release kernel, with one warm-up and 21 measured pairs at the known river and a quiet control. Each run must reproduce the corresponding independent snapshot's ground exactly. This measures the carve stage. CPU milliseconds include worker threads. Wall milliseconds include contention with other processes.

## Reading the measurements

- Each comparison uses the same 240 m square of station samples. The independent survey uses a 1 m grid. The photo replay is centred 80 m east of the pin to span both banks. Repeat at 1 and 2 m, moving the anchor 0.625 m east and north as a separate phase test. The grid uses the 1/64 m height quantum unless more range is required.
- Inputs include the z14 water cell and eight neighbours, z15 channel elevations and the independently loaded ground elevation. The replay discards line probes beyond the largest possible raster influence plus an apron of two stations. Existing ocean fallback is used without bathymetry downloads. Road grades use locally clipped ground sections and batter fitting. The separate no-water solve supplies the local reference surface.
- The height comparison decodes the native writer's TerrainBlock data and checks it against the same quantized grid as the PNG path. The diagnostic crop has a dummy material. The comparisons use alternating receiver diagonals. For display, green strips linearly join successive River nodes using local width, level and road clearance. The reach is restricted to local stations and the observed cell for width probes.
- A tooth counts one landward vertex whose dip below both neighbours on a row, column or diagonal exceeds the pre-existing maximum dip by at least 0.5 m. The outer row and column are omitted. Adjacent detections may belong to one notch. This is a measure of introduced dips, not a count of distinct defects.
- Deviation is the median distance in metres from receiver edge crossings of the local carved level plus 5 cm to the nearest edge of the original unexpanded rasterized river polygon. Only grid edges touching positive depth contribute. A blank means one of the two contours was unavailable. It is sensitive to mapped width, raster pitch, islands, other water, grading and line-only reaches. It measures neither survey accuracy nor the client water spline.
- Eligibility means a signed dry sample would cut the ground. Output counts retain zero changes and remaining dips. An improvement requires a lower tooth count. Unchanged counts with remaining dips and shores lacking any local cap are unresolved. A control with any altered cap is flagged for review.
- Overlaps count changed grid heights within a mapped building outline, a ground road's modelled half-width, a deck projection or 2.5 m of a mapped wall. Bridge crossings can legitimately change the exposed bank below a deck. `post_grade_overshoot` checks for changed vertices below the previous solve or above the no-water solve beyond rounding. Inspect overlaps in game, including mapped buildings above channels and bridge supports.

This fix preserves the water data. It cannot reconstruct an absent river, resolve surveyed boundary disagreements, or guarantee exact agreement between a River's width estimate and a polygon. A cell with no water polygon can have no carved bed even if it contains a River line. The tests isolate local terrain. Full regional deck and foundation solves, client LOD and water shaders, traffic, driving collision and frame times require a game check.

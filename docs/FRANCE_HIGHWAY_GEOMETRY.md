# French highway geometry and support replay

Use this alongside [the motorway inventory](FRANCE_MOTORWAY_AUDIT.md).
It checks a bounded road clip through the native curve fitter, local grader,
paint generator, bridge support planner and final colliding deck writer. It
does not run the game.

## Inputs and repeatable commands

Use the repository Python environment and matching release modules in both
source directories. Set `BNE_REGIONAL_DIR` to the same regional data bundle
for each run. Prepare a UTF-8 CSV with headers `site,lat,lon,split`. Give each
independent feature complex a distinct alphanumeric ID. Keep known pins,
development sites and held regions separate. Use the same CSV and input
directory for both runs.

```sh
python tools/audit_fr_highway_geometry.py --help
python tools/audit_fr_highway_geometry.py --sites corridors.csv --split dev \
    --clips INPUT --fetch --source PREVIOUS --out BASELINE
python tools/audit_fr_highway_geometry.py --sites corridors.csv --split dev \
    --clips INPUT --out CANDIDATE
```

The first command with `--fetch` downloads missing PMTiles, elevation and land
cover samples using the release and extent in `tools/fr_cliff_sample.py`. Omit
the flag to require existing input. If supplementary OSM records are available,
pass the same `--tags DIR` in both runs with one Overpass JSON file per site
named `<site>.json`. The baseline source path contains its own `server/` tree.
Use a fresh output directory for each source, dataset and option combination.
Use `--resume` only for interruptions to that same run. To rerun a subset, pass
`--site ID` once for each desired row. Aggregate CSV files describe the selected
subset. Per-site JSON outputs remain available after an interruption.

The default replay builds one 256 m tile northeast of the pin and inventories
bridge parts intersecting the surrounding 820 m square. For diagnostic
comparisons and driving pins add `--full --trace` on both runs. This includes
all four central tiles, warm repeats and binary arrays of ENU paths for offline
plotting. These arrays are diagnostics only.

## Reading results

* `results.csv` gives per-site input and output counts, maximum vertex turns
  in degrees, emitted paint length by role in metres, support inventory,
  CPU time in milliseconds and road mesh sizes. Warm changes compare the
  complete serialized road bytes. The traffic measurement covers a 960 m
  window. Long paint means a clipped stroke over 20 m. Endpoints shared by
  two complete strokes flag possible duplicates. Gaps between individual
  dashes count towards neither coverage nor missing paint. Polygonal paint,
  crossings and dash gaps need separate inspection.
* `spans.csv` lists every solved bridge part. `deck_path` hashes the sampled
  XYZ centreline. The span solve uses surrounding ground crossings and actual
  grade plans in isolation. Short joints, abutments and nearby structures need
  the full streamed chain for final vertical clearance. Components over
  3.8 km are counted in the inventory and omitted from the local solve.
* `supports.csv` records the centres and elevations of emitted supports.
  The colliding deck uses Visible Mesh Final. Each shape is serialized with
  collider unalignment and decoded. The footprint measurement samples the
  pre-serialization solids at up to 20 cm intervals, including the maximum
  wall flare, separate columns and caps. It subtracts road half-width, tests
  5.5 m of headroom and conservatively protects the entire projected width of
  negative-level roads without explicit tunnel evidence. A blank lateral gap
  means no eligible overlapping height in the local search. Use the production
  continuous segment test for siting. The independent samples are a
  cross-check, not a certification of client collision.

The bounded grader uses a 650 m plan apron and extrapolates remote endpoints
from the local DEM boundary. It omits underpass lowering, water flattening,
lidar observations, neighboring chain constraints, the live traffic simulation
and streamed LOD. The sampled paint clearance compares triangle centroids
against the locally quantized terrain. An outlier can also be a steep-cell cap
or a path on another level. Recheck it with the complete scene before drawing
a conclusion about visibility.

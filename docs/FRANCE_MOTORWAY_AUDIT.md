# French motorway infrastructure replay

Use the server Python environment and a matching build of the native `earthfast` module.
Run from the checkout root. Set `--cache` to the map store containing `dem/` and choose
the Overture release of the test drive. The examples enable downloads for missing map and
elevation inputs. Omit `--fetch` on both commands for an offline replay with a populated cache.

## Reproduce Saint-Germain and La Chanourdie

```sh
python tools/audit_fr_decisions.py --generated --way 476392354 --way 364818030 \
    --cache MAP_CACHE --release 2026-11-18.0 --fetch --out signs.json
python tools/audit_fr_infrastructure.py --cache MAP_CACHE --release 2026-11-18.0 --fetch \
    --at 44.13778 3.01953 --at 44.13632 3.02470 --at 44.13675 3.02418 \
    --at 45.18713 1.49132 --radius 200 --routes --signs signs.json \
    --out roads.json --geojson roads.geojson
```

For a regional report, replace the way selectors and the point selectors with the
same `--bbox WEST SOUTH EAST NORTH` on both commands. For example, use
`--bbox 1.512 45.094 1.525 45.106` around Noailles. Include a margin for advance signs
and portals. Keep selections local as the tools replay real road tiles. The replay checks barriers
on all selected neighbouring tiles, including diagonals, and counts a module only on its owner
tile. At the outer edge of the selection, widen the radius before diagnosing a gap.

The optional `--routes` looks up missing route labels in Overture `road_routes` where membership
covers the entire road or lane section. Imported refs have `ref_source` set to `road_routes`.
Unknown refs stay empty. A `route_warning` records failures to read this optional layer.

Repeat `--signs` for separate generated decision reports from the same release and catalogue.
Choose the same source revision for both commands. A decision inventory alone cannot verify
placement. Without sign reports the infrastructure replay can still check barriers and paint.
Inspect the decision entries for evidence and placement failures. Absence from the decision
catalogue leaves signage unverified.

## Read the results

- Each `--at LAT LON` requests a circle in metres (default radius 200). The audit covers
  entire intersecting geotiles. Shared tiles run once, using the first site's terrain survey.
  The zero-based `tiles[].sites` lists all matching selectors, with a box last.
- In `summary`, compare categories A, B and C separately. The lengths describe sampled
  carriageways. Two directions can share one restraint. `protected_m` sums mapped,
  inferred and equivalent structure intervals. `required_m` adds unresolved intervals.
  Documented exceptions are separate. A null percentage means no measured requirement.
  `roadside_m` tracks the outer side independently.
- Open the optional GeoJSON in a GIS. Mapped protection is blue, inferred green,
  equivalent structures purple, exceptions amber and unresolved intervals red.
  Inspect the line properties and JSON `intervals` for reasons, road details, markings,
  sign status and mesh or collision evidence.
- Inspect `failures`, `requested_tiles` and `dem_stats` before comparing coverage. A missing tile
  makes the report incomplete and the command exits unsuccessfully, as does a replay with no
  sampled intervals. A successful replay can still have unresolved gaps. Elevation provider
  fallback samples such as `mapterhorn:standin` warrant a repeat with primary data.
- Compare `tiles[].milliseconds` on the same machine, selection and cache state. These cover
  offline generation, packing and inspection after site setup. `counts.forest_json_bytes`
  measures the serialized guardrail JSON object alone, before compression. `outer` includes
  `drop` rows. Custom wall runs and bridge parapets are separate. In-game streaming,
  collision loading, driver clearance and frame time still need a BeamNG drive.

This replay uses the road worker's generation functions and a local terrain survey. Live session
overrides, neighboring client tiles and custom structures may affect the streamed result.
It is a scenery diagnostic for the simulator. Map data © OpenStreetMap contributors, ODbL 1.0.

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

## Audit a connected corridor

This example follows the N1029 and A29 from Pont de Normandie past Gonneville.
Use the same map release, cache, switch values and selection for both runs.

~~~sh
python tools/audit_fr_infrastructure.py --cache MAP_CACHE --release 2026-11-18.0 --fetch \
    --bbox 0.242 49.3795 0.281 49.445 --motorway-corridor \
    --out corridor.json --geojson corridor.geojson
~~~

The corridor option selects road tiles along all Overture motorway and trunk roads
and their links in the box. It follows the lines between vertices, includes a 30 m
margin for adjacent owners and deduplicates tile keys. The replay uses all the roads
in each selected tile. Results include end overhangs and nearby roads. Filter by
road class and source feature for a specific ramp. The `corridor_sources` table
records available Overture attributes and joined OSM lane evidence by feature ID.
Missing columns indicate absent data. Each `profile_m` field holds sampled minimum
and maximum distances within the emitted audit interval. A negative `paving_gap`
can coexist with a positive `running_gap` when inferred shoulders overlap.

## Read the results

- Each `--at LAT LON` requests a circle in metres (default radius 200). The audit covers
  entire intersecting geotiles. Shared tiles run once, using the first site's terrain survey.
  The zero-based `tiles[].sites` lists all matching selectors, with a box last.
- In `summary`, compare categories A, B and C separately. The lengths describe sampled
  carriageways. Two directions can share one restraint. `protected_m` sums mapped,
  inferred and equivalent structure intervals. `required_m` includes both unresolved
  intervals and `marker_only_m`. White J11 guides carry no crash protection credit.
  The checker requires two neighbouring emitted posts bracketing a station. It never
  extends a run beyond its endpoints. `tiles[].median_j11` lists the prop rows in the
  tile frame. Their separate JSON size excludes packaging and compression.
  Exceptions are separate.
  Inspect rows marked `review_exception` and totals by reason in `review_exception_m`.
- At a widening, `jersey` or `jersey_end` can appear alongside `fr_dba`. The
  generator first checks the stock 50 cm concrete footprint. It uses the 60 cm
  French model where the final position, including any filler offset, clears
  the taper. Compare individual intervals as well as totals so that a new
  protected section cannot hide a loss elsewhere in the corridor.
  These are heuristic screens, including possible accesses, junction setbacks and unpaired ramps.
  The replay cannot establish legal access from proximity. These metres are excluded
  from the calculated requirement and do not contribute to protected length. A null percentage means no measured requirement.
  `roadside_m` tracks the outer side independently.
- Open the optional GeoJSON in a GIS. Mapped protection is blue, inferred green,
  equivalent structures purple, visual guidance light blue, exceptions amber and
  unresolved intervals red. A parallel slip can see the median of a separate through
  pair. The `separate_mainline_median` reason requires an intervening carriageway
  travelling in the ramp direction and a compatible opposite mainline.
  In `tiles[].replacement_checks`, review any failed verge replacements. The centre
  coordinates are tile-local metres. A centre candidate is still subject to later checks.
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

## Settings and evidence

Use the French road-detail preset. A manual server launch uses `BNE_FR_ROADS=on`
and `BNE_EU_ROAD_DETAILS=on`. Median inference defaults on. For a control run set
`BNE_FR_FORCE_MOTORWAY_MEDIANS=off` before launching the server. Restart after
a change. This skips inferred French medians and their reserved centre paint.
Mapped restraints, bridge parapets, shoulders and signs keep their own owners.
Unset the override or set it to `on` to restore the normal preset.

The inspection station spacing is at most 2.5 m. Each road centre sample has one
geotile owner. Adjacent selected tiles can supply the corresponding restraint.
Include a margin around the route of interest for this reason. The nearest aligned
segments are checked at the relevant height. A bridge column can be seated on
the concrete footprint of the parapet. Widened slab noses require the actual
edge and outward normal to locate that footprint. A marker post cannot satisfy
a restraint requirement.

* A includes one-way motorway and trunk carriageways and physical divisions
  within a measured two-way road. B covers conditional pairs such as links and
  high-speed divided primary and secondary roads. C denotes an excluded layout.
* `median_gap` includes incomplete source geometry, a missing partner,
  inadequate space and failed geometry checks. Review `reason` before editing.
  Treat `incompatible_pair` as a possible attribution conflict at a fork.
* `check_inside_edge`, `check_shoulder_paint`, `check_reserve_stripes` and
  `check_lane_divider` compare aligned paint to nominal lane offsets, with
  allowance for dashed gaps. Tapers, ramp transitions and tile ends can still
  trigger review. Inspect the actual lane paths before changing paint.
* `near_forest` denotes eligibility for normal client-side near collision.
  It does not establish that the running game loaded the shape. Frame time,
  physical contact, traffic AI and visibility need in-game testing.

## Scenery references

The placement assumptions use Cerema's [January 2022 guide](https://piles.cerema.fr/IMG/pdf/cerema_guide_methodologique_dispositifs_de_retenue_en_section_courante_janvier_2022_cle02b2d2.pdf)
on highway restraints, including its discussion of ICTAAL §7.1.1 and tables 15–16.
See also the [2019 amendment, article 6](https://equipementsdelaroute.cerema.fr/IMG/pdf/arrete_2019-07-04_rner_cle7b239a.pdf)
to article 4 of the French restraint rules. Marker, diagram and stripe patterns
use the [IISR consolidated texts](https://equipementsdelaroute.cerema.fr/versions-consolidees-de-2025-des-9-parties-de-l-a528.html),
parts 1, 5 and 7. Check the [amendment register](https://equipementsdelaroute.cerema.fr/iisr-historique-des-arretes-a632.html)
for later changes. Interpret OSM classes with the [French mapping guidance](https://wiki.openstreetmap.org/wiki/FR:Cartographie_des_routes_en_France).
These are visual approximations in a game.

## Reproduce the navigation and structure sprint

Use one audit process at a time. To limit peak memory, select fewer incoming
ways with each invocation. The camera coordinates can be several hundred
metres from the actual split. These selectors identify incoming OSM ways.

```sh
python tools/audit_fr_decisions.py --generated --cache MAP_CACHE --release 2026-11-18.0 --fetch \
    --way 22958924 --way 1547245589 --way 254822465 --way 1547245587 \
    --way 198593912 --way 1310598961 --way 194923855 --way 463231168 --way 114770159 \
    --out normandy.json --geojson normandy.geojson
```

* At La Mertaverne, follow D2701 toward the A10. Compare the two arrows on
  the final shared assembly with the painted lanes. Toulouse and Bordeaux
  belong on the left, Montargis and Paris on the right. Inspect both sides
  of the sign tile boundary. The earlier diagram is a separate warning.
* At La Gohaigne, check the A13 approaches and the short common connector.
  Its two incoming links merge just 103 m before a new choice. A single
  diagram can fit on this stretch, without assigning both exits to separate
  lanes that do not exist. Keep the audit's five second reading threshold.
  A short lead still needs review even when both destinations render.
* At Beuzeville, check both directions of exit 28. Distinguish navigation
  from a service-area reminder sharing an exit ID. If two branches lead to
  the same motorway with no distinguishing legends, inspect the source gap
  before adding a board. Confirm an actual destination on each approach.

Use `delivered`, `covers`, `faces`, the actual support checks and `lead_m`
together. A sign on one branch can coexist with missing guidance on the other.
Verify visibility and readability at driving speed in the simulator.


## French exit noses

The French highway generator skips generic ramp tabs, including the white standalone
SORTIE board and its two supports. The J14a beacon follows the rendered gore in the road
tile. Numbered and destination panels use the separate highway sign stream. When
checking an exit, enable both streams and inspect the final and advance boards after a
cold load and a reload. The infrastructure replay alone does not verify all sign props.

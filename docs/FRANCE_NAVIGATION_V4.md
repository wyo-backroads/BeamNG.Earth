# French direction data and replay

The normal French tester consumes the regional direction plans, mapped route
memberships, local endpoint graph, `fr_decisions.zip` and the bundled
`fr_distance_boards.json.gz`. Run with the launcher flags and matching
native library. A missing regional shard still allows connected public street
names, route numbers and live destinations. A plain ring diagram is logged
as unresolved. It must not count as a labelled approach.

## D42b and position arrows

The road tile supplies a directed ring. A mapped roundabout bridge can close
a gap in the circuit even when the lower road is in the open. Supplemental
arcs are routing context only. Only their endpoints may join ground roads.
The membership and elevation checks in the ordinary graph remain in force.

The advance and position planners use the same exit preference. More direct
evidence wins, followed by corroboration count and a documented route, then
the stable source identity. A route estimate may be shared only on a matched
outgoing way and a currently legal movement. The recipient receives neither
the original distance nor its lane, support or survey position. Explicit
direction restrictions follow the actual arc of the circuit. A single
unnamed splitter can lead to a uniquely connected named public continuation.

IISR part 5, article 83-4 sets approximately six seconds for a single D42b.
The native planner rounds to a five metre station, tries both sides of the
target on the same connected approach, leaves nine metres of approach at
the far end and rejects a lead shorter than 3.5 seconds or 45 metres. Those
last safety limits are simulation choices. Speed is bounded to 25–90 km/h
with 50 urban or 60 rural when absent. Surveyed and mini layouts retain
their existing stations. Nominal ownership precedes placement retries.
The board prints the selected distance. Driver legibility, sight lines
through vegetation and the streamed transition still need a client drive.

## Directed confirmations

The July 2025 SDNSD links and scheme amendments are compiled with
`tools/build_fr_liaisons.py`. The importer checks the source PDF digest.
`tools/fr_liaisons.py` preserves revisions, table record IDs, both endpoints,
itinerary order and notes. A matching route and destination only corroborate
a legend after the road graph supplies the movement. The pole key combines
department and canonical name. Ambiguous aliases are flagged separately.
A reference match on a shared section does not prove an end-to-end route.

The v2 station package preserves the original routed names and distances.
Refresh the existing index from a clean baseline, using any suitable OSM
extract to recover stations overlapping an actual directed fork.

```sh
python tools/build_fr_distanceboards.py --refresh original.json.gz \
  --relocate snapshot.osm.pbf --source-label 'provider and date' \
  --out server/data/fr_distance_boards.json.gz
```

This release uses the 28 November 2026 French confirmation snapshot and a
13 December Geofabrik Limousin extract for downstream road geometry. The
fork check covers all entries in the national package. It tests the same
approach way within six seconds plus the 60 m placement allowance. An
unrelated crossing is insufficient. A recovery needs contiguous same-route
directed nodes, a downstream on-ramp, a ground site, no measured competitor,
and a subsequent through legend confirming the destination. The target
is 15 seconds beyond the entry. The builder does not distinguish every
20-second bifurcation case. For a rounded original distance, subtracting
the measured shift retains about ±0.5 km input uncertainty. Where the
extract ends, keep the conflict in the archive with its reason and prevent
a misleading advance at the fork. The archive can be refreshed with a
larger snapshot. Missing or incompatible versions emit no estimated boards.

For a new graph use `--planet SNAPSHOT --country-bands COUNTRY_BANDS
--source-label LABEL` in place of `--refresh` and `--relocate`. The builder
uses directed road costs, real ramp access and the final short distance
to the OSM centre. It accepts name:fr aliases in the place input. A bare
frontier node supplies no access and no city distance. A later repeated
through pole can supplement one short legend only along the continuous
chain with supporting national link evidence and independent routed access.
Mainline names are sorted by decreasing distance. Four through names are
retained on motorway confirmations, including a nearer intermediate,
prioritizing corroborated corridors. Omitted names and reasons remain in
the package. Existing surveyed registers keep priority.

## Tests and offline validation

Run the ordinary repository tests including `test_fr_v4_navigation`,
`test_fr_local_directions`, `test_fr_distanceboards`, `test_fr_liaisons` and
`test_fr_connectors`. See [the motorway replay](FRANCE_MOTORWAY_AUDIT.md)
and `tools/audit_fr_navigation.py --help`. A local audit distinguishes
missing destinations, packed road-sign meshes and correct turns. When
available, the actual exported outlet ID and travel direction must match
the source branch. An offline geometry match cannot certify in-game
readability.

Reference for the station and ordering rules is the
[September 2025 consolidated IISR, part 5](https://equipementsdelaroute.cerema.fr/IMG/pdf/iisr_5epartie_vc_20250904mb_partie_modifie_par_arrete_avril2025etsept2025_relu_dsr.pdf).

## Regional outage fallback

The supplementary archive holds 10,304 mapped approaches across 60 cells.
It uses all available cached priority cells of regional build
`c02f3d4300959998` and the complete priority compilation from the same
13 December Geofabrik extract as above. This partial archive supplements
the national logic. It cannot replace live national regional coverage.
A successful live response, including an empty result, always wins.
The same source-way, movement and legacy mileage checks apply during an
outage. Rebuild it with the repository tools below.

```sh
python tools/extract_fr_direction_network.py snapshot.osm.pbf graph --priority
python tools/build_fr_priority_directions.py graph priority.zip
python tools/build_fr_ring_backup.py --regional REGIONAL_DIR --priority priority.zip --out server/data/fr_ring_directions.zip
```

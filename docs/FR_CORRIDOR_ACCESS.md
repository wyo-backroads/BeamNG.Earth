# French sign continuity from motorway to town

Use [check_fr_corridor_access.py](../tools/check_fr_corridor_access.py) to trace the roads that connect a signed motorway movement to a local destination. This offline check reports paths and matching catalogue entries. Use the [generated replay](FRENCH_NAVIGATION_REPLAY.md) separately for placement and packing. Visibility still requires a drive.

## Prepare a cross-border sample

Use the project Python environment with NumPy, SciPy, osmium and the normal server imports available. For the country mask, point `BNE_REGIONAL_DIR` at a local regional data directory with its manifest and `country_bands.bin`. The run below used regional build `c02f3d4300959998`.

Download the [Geofabrik France extracts](https://download.geofabrik.de/europe/france.html) for Basse-Normandie and Haute-Normandie into a working directory outside the checkout. The replay used `basse-normandie-261212.osm.pbf` and `haute-normandie-261212.osm.pbf`, both at `2026-12-12T21:21:21Z`. © OpenStreetMap contributors, [ODbL 1.0](https://www.openstreetmap.org/copyright). Run from the repository root.

```sh
export BNE_REGIONAL_DIR=/path/to/regional
D=/path/to/work
python tools/extract_fr_direction_network.py --priority "$D/basse-normandie-261212.osm.pbf" "$D/basse"
python tools/extract_fr_direction_network.py --priority "$D/haute-normandie-261212.osm.pbf" "$D/haute"
python tools/check_fr_corridor_access.py --network "$D/net" \
  --prepare "$D/haute" "$D/basse" --bbox -0.54 49.10 .66 49.57
python tools/build_fr_priority_directions.py "$D/net" "$D/priority.zip" --jobs 1
```

The bounding box is west, south, east, north in degrees. Include the connecting roads and competing itineraries in the buffer. Preparation retains complete ways intersecting the selection by bounding box, reindexes references and joins the extracts on original OSM identities. It rejects mismatched replication timestamps and conflicting duplicate records. The Normandy join produced 50,261 ways, 376,830 distinct source road nodes and 3,024 addressable place and facility targets. Repeating the join gave byte-identical arrays and notes.

The local priority build produced 27,047 intersection plans, 2,314 roundabout plans and 332 mini-roundabout plans. These 29,693 plans form a bounded test inventory. Keep it separate from the published France-wide cells. In particular, the published regional build above has priority metadata dated 3 November 2026. Its local plan IDs and labels can differ from the December reconstruction.

## Replay movements

Each `--decision` takes an OSM junction node, incoming way and goal ID. It checks the goal separately for every immediate exit, including restricted exits in the report. A `--route` takes the goal first, then ordered triples of junction node, incoming way and required outgoing way. This allows a longer itinerary supported by actual destination tags to be checked independently of the lowest-cost path. Use a fresh process with `--catalogue "$D/old.zip"` to check the same routes against an older motorway catalogue.

```sh
python tools/check_fr_corridor_access.py --network "$D/net" --priority "$D/priority.zip" \
  --decision 25555356 463231168 26695507 --decision 25555074 194923855 26695507 \
  --decision 11936763109 1547245587 1909836591 --decision 2606025975 1310598961 390343899 \
  --decision 1299228233 114770159 412476714 --decision 1298890271 1547245589 412476714 \
  --decision 1298890284 254822465 390343899 --decision 1298890271 1547245589 390343899 \
  --decision 1298890397 198593912 26695507 --decision 1299228233 114770159 26698408 \
  --decision 2606025975 1310598961 412476714 --decision 950392453 330354200 390343899 \
  --decision 213675805 789032065 390343899 --decision 11936763109 1547245587 390343899 \
  --route 390343899 2606025975 1310598961 1310598961 11936763109 1547245587 156197210 \
    950392453 330354200 884702103 213675805 789032065 156197222 --out "$D/corridors.json"
```

The priority graph snaps places to indexed local road access points. It checks way direction, passenger access, barriers and node-based turn restrictions, conservatively closing affected via ways where its edge state cannot prove legality. The search uses the existing static road cost, excludes residential shortcuts outside the last 1.5 km around the goal, and rejects returns to the approach. Limits are 85,000 weighted cost units per route and 150,000 settled edges per leg. `no_path_in_search` is inconclusive. For example, this priority extract omits ordinary service roads. A failed onward search through a rest area does not prove that its exit is closed.

The report preserves ordered way and junction IDs, path length in metres and the source of each indexed legend. `station_m` is measured along the route from the initial junction. A goal name on another approach or another roundabout exit cannot confirm the selected direction. The inventory lists only matches encountered on the path, including unmatched panels for an indexed approach. It does not inventory every intersection or prove a legend actually fit on a board.

## Normandy results

The 14 comparisons yielded 26 bounded routes and two inconclusive searches among 28 immediate choices. The separately constrained Honfleur route also reached its target. Every checked sequence of way and node IDs stayed unchanged between the previous motorway catalogue (`6dab339e72740f51c1b2`) and the updated catalogue (`69064847785e8efb82df`). A path demonstrates reachability. It cannot establish official wording or justify replacing a mapped destination.

| Incoming way | Goal | First outgoing way | Path length | Competing movement |
|---|---|---|---:|---:|
| 463231168 | Beuzeville | 114770152 | 4,456 m | 49,359 m |
| 194923855 | Beuzeville | 114770148 | 4,017 m | 27,360 m |
| 198593912 | Beuzeville via A13 | 682384837 | 8,168 m | Service-area search inconclusive |
| 114770159 | Caen | 114770159 | 61,185 m | Outside search coverage |
| 114770159 | Pont-Audemer, diagnostic only | 114770151 | 35,256 m | 41,699 m |
| 1310598961 | Caen | 1310598955 | 56,760 m | 65,461 m |
| 1310598961 | Honfleur | 1310598961 | 18,615 m | 25,967 m |
| 1547245587 | Le Havre | 156197210 | 36,900 m | 38,781 m |

**Beuzeville to Caen.** On 114770159 the two A13 branches now distinguish Paris via 114770151 and Caen via 114770159. On the Caen path, three of the first five indexed movements previously named Caen. All five now do so, at 0, 3,218, 4,555, 13,610 and 22,047 m. The next decision at 1298817244 remains ineligible. The sample does not establish uninterrupted sign coverage all the way to the city. The Pont-Audemer comparison is a reachability check only. Paris lies outside this extract.

**A13 to Beuzeville.** The two exits converge on public access node 2584860602. The motorway exit and the next three priority choices at 12192745690, 4575959938 and 14331889300 all mention Beuzeville. The final named occurrence is about 1,420 m before that node. The last three matched regional panels use other names, including Honfleur. At 1859173930, 32 m before the goal, no priority panel matched the final turn. This leaves a local guidance question inside the village. The priority sample excludes separate local sign sources.

**La Gohaigne to Honfleur.** The shortest route via airport exit 81531704 at node 950392453 is 6,656 m from that fork. Its destination is Deauville-Normandie. Staying on 884702103 until the explicitly tagged Honfleur exit 156197222 at node 213675805 leads to the same access node 780203781 after 9,696 m. The ordered itinerary from 2606025975 is 21,655 m, or 3,040 m longer than the route via the airport. The old catalogue named Honfleur on three of the four selected motorway movements, omitting it on the through branch at the airport exit. The updated one names it on all four, at 0, 1,305, 11,959 and 18,047 m, preserving the airport destination on the other branch. The first local priority choice after the signed exit also mentions Honfleur. One further local choice omits it at 5225397923 before it reappears at 5225397598.

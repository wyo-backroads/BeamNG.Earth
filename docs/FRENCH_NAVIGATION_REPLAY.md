# French navigation and structure checks

Use the repository server environment and matching earthfast build. The Normandy replay used ABI version 699 and the Overture 2026-11-18.0 snapshot. Run the commands at the project root with a writable map cache. The examples assume a POSIX shell. Omit `--fetch` for offline operation once all map layers and terrain tiles are present. A partially populated cache can give incomplete results.

## Inventory and driving decisions

```sh
export BNE_FR_ROADS=on BNE_EU_ROAD_DETAILS=on
CACHE=/path/to/map-cache
RELEASE=2026-11-18.0
python tools/audit_fr_navigation.py --regional --cache "$CACHE" --fetch --out france.json
python tools/audit_fr_navigation.py --mode motorway --route A29 --out a29-inventory.json
python tools/audit_fr_navigation.py --mode local --bbox .21451 49.48675 .21732 49.48912 \
  --generated --cache "$CACHE" --release "$RELEASE" --fetch --out port.json --geojson port.geojson
python tools/audit_fr_navigation.py --region trip.geojson --radius 120 \
  --generated --cache "$CACHE" --release "$RELEASE" --fetch --out trip.json --geojson trip-overlay.geojson
python tools/audit_fr_decisions.py --way 22958924 --way 1547245587 --way 254822465 --way 476392354 \
  --generated --cache "$CACHE" --release "$RELEASE" --fetch --out forks.json
```

The box order is west, south, east, north. GeoJSON uses longitude then latitude. Supply a LineString track for a corridor or boundaries for a municipality or department. Select boundary features with `--town` using the name or nom property, or `--department` using code or ref. Split large areas into small boxes and retain the default owner halo. Replay includes the full box around a route, which can be expensive. Regional index discovery stays offline from the game. The regional inventory gives national manifest counts when unfiltered and loads individual plans for a selected area. The different indexes can refer to the same junction.

A motorway record identifies an incoming road and a decision. Local observations join by decision, incoming feature and direction. The local audit follows drawn vertices through the regional CDAE writer. The motorway audit checks panel content, lane arrows, supports and packed output. The navigation wrapper also flags close boards and missing stages, including single diagrams on short stems. Review a short connector before adding a final board or moving a diagram onto a different feeder. Preserve the one-diagram rule at 100 m on eligible roundabout approaches.

Open the GeoJSON overlay in a GIS. Green means the offline checks passed, amber needs review, purple lacks evidence, red is unsigned and grey needs verification. Review tile errors first. An unchecked record is source evidence only. A clear support and verified mesh still require a drive to assess occlusion, sightlines and readability. Local lane assignments can be unverified.

## Structures and road continuity

```sh
python tools/audit_fr_structures.py --at 47.92890 1.88319 --at 47.94768 1.90426 --radius 70 \
  --generated --cache "$CACHE" --release "$RELEASE" --fetch --out towers.json
python tools/audit_fr_structures.py --bbox .2707 49.4497 .2725 49.4510 \
  --generated --cache "$CACHE" --release "$RELEASE" --fetch --out toll.json
python tools/audit_fr_connectivity.py --at 49.41279 .26985 --radius 34 \
  --cache "$CACHE" --release "$RELEASE" --fetch --out bridge.json
python tools/profile_fr_sign_stream.py --at 47.9499269 1.8515912 --tile 0 -1 \
  --cache "$CACHE" --release "$RELEASE" --fetch --out stream.json
```

Here `--at` takes latitude then longitude. Use repeat sites or small boxes to shard nationwide checks. Look for claims, retained aliases, collision ownership and generated tower support samples. The ownership replay checks the skyline selection filter. A full distant skyline and custom bridge scene still need client testing.

The bridge audit compares mapped spans with the solved parts, then samples serialized road, slab and collision triangles at roughly 1 m intervals. The pavement clips after widening. The slab follows centreline ownership. The AI check tests graph proximity. Inspect source links and run traffic in both directions to establish driveability. The command returns a failure on possible gaps, including ground more than 15 cm above the deck centreline. The Normandy case still flags four approach ends. Do not clear a warning by widening the tolerance.

The profiler builds fresh sign output and reopens it twice. Input caches can already contain geographic data. Check output hashes, CPU time, wall time and process memory alongside the server memory log. Run a separate game trial to measure aggregate worker load, GPU cost and actual streaming. Keep the release, cache state, camera, time, weather, traffic, graphics and worker settings fixed.

## Sources

- [Cerema consolidated IISR, Part 5](https://equipementsdelaroute.cerema.fr/versions-consolidees-de-2025-des-9-parties-de-l-a528.html) for diagram and direction panel families.
- [Port traffic study](https://www.seine-maritime.gouv.fr/content/download/39953/266031/file/Annexe_16_Etude-trafic.pdf) for network context. Branch legends require local route evidence.
- [Pont de Normandie operator](https://www.pontsnormandietancarville.fr/lhistoire/pont-de-normandie/le-pont-en-details/) for structural context.
- [Sanef Beuzeville](https://www.autoroutes.sanef.com/index.php/fr/mon-voyage/peage-de-beuzeville) for current free-flow tolling.
- See SOURCES.md for the source snapshot and licensing of the electronic toll gantry data.

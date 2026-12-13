# Optional Overture destination evidence

The offline direction builder can read [Overture transportation segment destinations](https://docs.overturemaps.org/schema/reference/transportation/segment/) and [connector identities](https://docs.overturemaps.org/schema/reference/transportation/connector/). The schema was checked against the 2026-11-18.0 Parquet release and the [published segment definition](https://github.com/OvertureMaps/schema/blob/main/schema/transportation/segment.yaml) on 13 December 2026. The France sample uses OpenStreetMap-derived records. Credit © OpenStreetMap contributors and Overture Maps Foundation under ODbL 1.0. See SOURCES.md and CREDITS.md for the transport data terms.

## Build and compare

Use the same Python environment as the other offline builders. The first command reads small areas through the existing STAC, range and Parquet cache. Omit `--fetch` to require cached inputs. All boundaries use west, south, east, north. Repeat `--bbox` with compact regions covering both approaches and exits. Adjacent or overlapping regions share an index. Include the split itself and enough neighboring data to see its declared connector.

```sh
python tools/overture_destinations.py --cache "$CACHE" --release 2026-11-18.0 --fetch \
  --bbox .300 49.310 .385 49.350 --bbox 1.839 47.937 1.864 47.962 \
  --bbox 3.012 44.124 3.037 44.149 --bbox 1.479 45.175 1.504 45.200 \
  --out control.json

python tools/audit_overture_destinations.py --ways "$WAYS" --nodes "$NODES" --rules "$RULES" \
  --inventory previous-inventory.json --index control.json --out coverage.json

python tools/run_tests.py test_overture_destinations test_overture_tolerant test_mapdata --par 1
```

The comparison needs a prior `tools/audit_fr_navigation.py` inventory, trusted local sign-builder intermediates and a matching passenger-car supplement from `tools/extract_fr_movement_rules.py`. Only motorway movements in the requested boxes are counted. The comparison separates already named movements, unnamed branches with candidate labels, missing evidence and movements that cannot be verified. An additional candidate still needs evidence reconciliation and a placement check.

Supply `--overture control.json` to `tools/build_fr_decisions.py` alongside the matching road inputs. Its metadata records the input digest. Without this argument, OSM evidence and the other resolution paths remain active. Rebuild this file when either the chosen transport release or geographic coverage changes. The projection uses a separate local row group cache. It adds no columns to player road tiles, no network hosts and no searches during gameplay.

## Matching rules

- Preserve the incoming segment, original heading scope, both connector IDs, exit segment, final heading, source records and versions, rule ordinal, ordered typed labels and symbols. Keep direct references separate from references reached farther along the route.
- Accept a direct transition only if both segments declare the same junction connector. Require a unique OSM node from that connector and a unique OSM way at each side of the transition. A road segment may cover several ways. Use its source intervals immediately before and after the connector in the direction of travel. Ignore sources for unrelated properties such as route relations.
- Check the actual connector position along each segment, including interior junctions. Use the 4 m coordinate tolerance only to check that the identity match still fits. Reject impossible directions, reversals and scoped access denials. If a multi-step prohibition could begin at the turn, abstain. Where a heading scope is absent, consider each viable direction separately. Check the directed incoming and outgoing tangents against the OSM triplet. Endpoint identity alone cannot resolve an interior connector.
- The OSM graph must independently permit the movement. There is no routing on the rendering layer or onward path inference from these isolated records. A rule with a different connector sequence would require explicit passage through the intermediate graph. Keep that rule unresolved.
- The identity of a record is its release, incoming segment and ordinal. Retain both directions for an unscoped rule where supported. Processing the same source in an adjacent area cannot increase its weight. Prefer a match with complete inputs over an observation clipped by area selection. Preserve a rule's original wording even if a stronger reviewed panel wins. The resolver treats duplicate OSM legends as related observations.
- An absent destinations column yields no rules. If a declared source release cannot be fetched, the extraction fails visibly. A maintainer can omit that input to continue building from the other sources.

## Four Normandy records

At Overture release 2026-11-18.0 the first box contained 1,011 road segments and 50 destination rules. Twenty rules passed the structural checks. Twenty-one lacked an admissible outgoing side, six lacked an admissible incoming side and three lacked connector or segment data inside the box. These rejection totals include self-references at segment endpoints, where the claimed direction has no continuation. Label order from the source remains available in the index.

| Incoming OSM way | Junction node | Direct evidence |
|---|---|---|
| 198593912 | 1298890397 | Paris on 682384837 with A 13 and E 46. Aire de Beuzeville-Sud on 156197212. |
| 1547245587 | 11936763109 | Aire de Beuzeville-Sud and Paris on 198593912. Amiens, Calais, Honfleur, Le Havre and Pont de Normandie on 156197210. |
| 1310598961 | 2606025975 | No scoped rule on the incoming segment. A rule on a downstream road does not establish this fork's direction. |
| 114770159 | 1299228233 | Neither A13 direction had a rule. Both need another source. Immediately upstream, the turn from 114770155 into 114770159 was explicitly prohibited. |

The four boxes together contained 2,247 road segments with 194 rules. Seventy passed the structural checks. The normalized file was byte-identical when generated again offline with reversed box order. These figures count source observations before matching the OSM graph. They do not measure signs delivered to the game.

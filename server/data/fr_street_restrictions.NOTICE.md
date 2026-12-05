# French mapped street restrictions

OpenStreetMap contributors provide these 616 explicitly tagged sign nodes under the Open Database License 1.0. [OpenStreetMap copyright and license](https://www.openstreetmap.org/copyright)

The Dresden Overpass mirror reported the OSM base timestamp `2026-12-04T21:21:30Z`. The first query searched for B2a, B2b, B2c and B33. The second searched for B6a2, B6a3, B6b2, B25 and B43. Both queried `traffic_sign`, `traffic_sign:forward` and `traffic_sign:backward` within `(41.2,-5.4,51.25,9.7)` and included enclosing highway ways. The builder filters for France and keeps a road ID when one mapped motor road contains the sign node. [Dresden Overpass endpoint](https://ovp.dresel.systems/api/interpreter)

Rebuild these selected families with `tools/build_fr_regulatory_signs.py` and the complete Overpass JSON responses. The runtime draws a speed figure only when it is specified and keeps mapped parking extent and tow-away plates with their parent signs.

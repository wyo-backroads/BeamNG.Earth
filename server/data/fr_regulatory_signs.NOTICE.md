# French mapped regulatory signs

This catalogue contains explicitly tagged OpenStreetMap nodes in metropolitan France and Corsica. OpenStreetMap contributors provide the source data under the Open Database License 1.0. [OpenStreetMap copyright and license](https://www.openstreetmap.org/copyright)

The Dresden Overpass mirror reported the same OSM base timestamp, `2026-11-30T21:26:17Z`, for all nine source batches. The queries searched `traffic_sign`, `traffic_sign:forward`, and `traffic_sign:backward` for the modelled sign codes, with case-insensitive matching and optional `FR:` prefixes. They used the bounding box `(41.2,-5.4,51.25,9.7)` and returned every mapped motor road containing each sign node. The builder applies the France country polygon and retains a road reference only when a single mapped motor road contains the node. [Dresden Overpass endpoint](https://ovp.dresel.systems/api/interpreter)

Build from complete Overpass JSON responses with `tools/build_fr_regulatory_signs.py`. The builder also accepts a dated France `.osm.pbf` snapshot or local OSM map XML. It keeps the original sign and direction tags so the game can validate facing, supplementary panels, and lane placement. Coverage follows explicit source mapping.

The December 6 supplements query mainland France and Corsica for explicit C114 nodes and ways tagged `priority_road=end` or a directional form of that tag. Rebuild them with `--cycle-ends` or `--priority-ends`, respectively. The builder applies the same country boundary and removes repeated end tags on consecutive parts of the same directed approach. [Supplement Overpass source](https://maps.mail.ru/osm/tools/overpass/api/interpreter)

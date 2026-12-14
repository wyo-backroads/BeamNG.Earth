# Supplemental French turn, passage, parking and speed evidence

© OpenStreetMap contributors, [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [copyright and attribution](https://www.openstreetmap.org/copyright). The complete editable derivative database is `fr_road_controls.json.gz`, separate from the code licence. Its inputs map each file to the OSM base timestamp and SHA-256 of the decompressed source response. These are selected records from public mirrors. Players make no Overpass requests.

All queries used the bounds `(41.2,-5.4,51.25,9.7)`. The point and way records use the project's country bands to select France. The relation index uses the enclosing rectangle, which overlaps adjacent countries. It has no coordinates and can be used only when matching the actual road members. The French placement pass checks the final country.

* `prio-fr.json` and `park-fr.json` came from [maps.mail.ru](https://maps.mail.ru/osm/tools/overpass/api/interpreter) on 14 December 2026. Use the union of ways tagged priority=forward or priority=backward, and separately the union of ways with parking:left:restriction, parking:right:restriction or parking:both:restriction equal to no_parking. Request `out geom`. Other side tags on those records can also carry explicit no_stopping evidence.
* `c18.json` and `end.json` came from [Dresden](https://ovp.dresel.systems/api/interpreter), OSM base 11 December 2026. For C18 select nodes, and for B33 select nodes, ways and relations. Match each of traffic_sign, traffic_sign:forward and traffic_sign:backward using the case-insensitive token expression `(^|[^a-z0-9])C18([^a-z0-9]|$)` or its B33 counterpart. Request `out geom`. Unqualified C18 and numberless B33 nodes supplement the existing explicit register catalogue.
* `relations-german.json` came from [overpass-api.de](https://overpass-api.de/api/interpreter) on 14 December 2026. Select the union of relations with restriction=no_left_turn or restriction=no_right_turn and request `out body`. A subsequent, unused recursion for the via geometry timed out. Only complete member references from the body output are used. They include 1,195 via-way records. There is no claim of exhaustive coverage.

Rebuild with the matching native module on PYTHONPATH and the country bands from the regional data pack.

```sh
python tools/build_fr_road_controls.py --borders country_bands.bin prio-fr.json park-fr.json c18.json end.json --relations relations-german.json
```

Coordinates use longitude and latitude in ten-millionths of a degree. Turn rows contain the French code, relation ID, incoming and outgoing way IDs, and either a via node ID or ordered via way IDs. Exact source data can change between downloads. The runtime fingerprints the compressed catalogue.

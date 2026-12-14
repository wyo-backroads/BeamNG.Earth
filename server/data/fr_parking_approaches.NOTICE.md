# Directed approaches to parking in France

© OpenStreetMap contributors, [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [copyright and attribution](https://www.openstreetmap.org/copyright). The editable derived database `fr_parking_approaches.json.gz` is separate from the code licence. It records the base dates and SHA-256 digests of the uncompressed source responses. No Overpass requests are made by players.

The December 2026 index contains 221 directed approaches to 194 lots and 66 standalone pedestrian-access transitions. These are scenery candidates derived from mapped roads and parking areas. Only an explicit transition to a road tagged `foot=no` can add B9a. The existing mapped-sign catalogue retains its own explicit regulatory signs.

## Rebuilding

Use complete Overpass JSON with geometry, including way node IDs. Supply the project's country bands and matching native kernel. Regenerating against live data will change the results.

```sh
python tools/build_fr_parking_approaches.py --borders country_bands.bin lots*.json tour*.json access*.json
```

The input responses came from [maps.mail.ru](https://maps.mail.ru/osm/tools/overpass/api/interpreter) on 14 December 2026 and [Dresden](https://ovp.dresel.systems/api/interpreter) with OSM base 11 December 2026. The 27 lots files used the first mirror except batches 9, 12, 15, 18, 21, 22 and 26, which used Dresden. All four tour files used Dresden.

* For lots, the bounding boxes come from the existing `fr_service_facilities.json.gz` rest and service area rings with OSM way identifiers and planar area above 4,400 m². The calculation uses 111,320 metres per degree and the cosine of the first point's latitude for longitude. Sort the 1,462 rings by decreasing area then decreasing ID. Expand each box by 0.00058 degrees north and south and 0.00091 degrees east and west. Use consecutive batches of 55 boxes.
* For tours, select parking ways in (41.2, -5.4, 51.25, 9.7) with `access=visitors` or `access=visitor` on the first mirror or exact names on Dresden. The names are Parking visiteurs, Parking Visiteurs, Parking des visiteurs, Parking des Visiteurs, Parking du Belvédère, Parking de la Plage and Parking touristique. Request `out center`. Use named results in way-ID order first, followed by access-tagged results. Keep free surface lots matching the builder's parking filter and the French country bands. Around each of the 82 centres use ±0.0024 degrees latitude and ±0.0035 degrees longitude, in batches of 26.
* Use each batch to form the union of `way(south,west,north,east);` statements at six decimal places, assigning the result to `.a`. Return `(way.a[highway];way.a[amenity=parking];);out geom;`. The builder processes each response independently. It tests lot boundaries, directed aisle starts and shared road nodes. The routing endpoint is the first usable turn into the aisle. A nearby parking centroid cannot authorize a sign.

## Additional pedestrian-access inputs

The fourteen access files use the same Dresden mirror. Select `way[foot=no](south,west,north,east)->.a;` then `way.a[highway~"^(service|unclassified|living_street|residential)$"];out geom;` in each window below. These windows describe the source extraction only. Neither the builder nor the runtime applies a region whitelist.

| Batch prefix | South | West | North | East | Eligible way IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| access0 | 41.2 | −5.4 | 46.6 | 2.0 | 54 |
| access1 | 46.6 | −5.4 | 51.25 | 2.0 | 387 |
| access2 | 41.2 | 2.0 | 46.6 | 9.7 | 279 |
| access4 | 49.2 | 2.0 | 51.25 | 6.9 | 177 |
| access5 | 46.6 | 2.0 | 49.2 | 6.2 | 284 |
| access6 | 46.6 | 6.2 | 49.2 | 8.4 | 56 |

The larger northeastern query (3) timed out and was discarded. Batches 4–6 replace it. Keep ways passing the builder's local-access and direction filters, at least 20 m long, starting in France. Exclude driveways, busways and foot-specific qualified rules. In source order, per batch of up to 125 IDs, request `way(id:...)->.a;node(w.a:1,-1)->.b;way(bn.b)[highway];out geom;`. This supplies incident roads at both endpoints and allows an audit of transitions instead of repeating the same sign at every split. A standalone event also requires either shared pedestrian access or explicitly public access and excludes positively tagged roadside sidewalks. Standalone rows stop after the approach way ID. Shared-pole restrictions are recorded on the parking approach only.

Parking rows contain station longitude and latitude, a forward point in the same order, approach way ID, remaining distance in centimetres, the explicit pedestrian restriction flag, parking polygon ID, aisle way ID and the ordered connecting way IDs. Coordinates are in ten-millionths of a degree. The runtime checks approach identity, direction, placement and final country. The cache identity includes the compressed file digest.

Coverage is selective. The snapshot omits small sites outside these windows, incomplete geometry, ambiguous approaches, unsigned access without a mapped aisle and paid or private lots. This road model does not resolve individual gate nodes or every turn relation. Information signs describe simulator scenery, not legal routing advice.

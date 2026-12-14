# French toll crossings, roof passages and former sites

© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The editable data files are separate from the code licence. [Geofabrik](https://download.geofabrik.de/europe/france.html) supplies the base extracts. The [Overture Maps Foundation](https://docs.overturemaps.org/attribution/) 2026-11-18.0 buildings layer locates candidate OSM roof footprints. Only OSM records and cell indices are included here.

## Coverage and interpretation

* `fr_toll_crossings.json.gz` contains 1,769 public conventional points from 28 November 2026. We checked these OSM nodes and the associated ways through the OpenStreetMap API on 14 December 2026. These are mapped crossings, often several at one facility. Equipment, staff and payment methods may vary by lane.
* `fr_toll_passages.csv` records 134 OSM way versions at 91 crossing nodes under 47 roofs. A public crossing must be a member of a road tagged `tunnel=building_passage`. Its coordinates must lie under one OSM roof with `building=roof` or `wall=no`, no conflicting enclosure and at most one level. If the roof version differs from Overture, both archived and current records must qualify and have identical sequences of member nodes. The CSV records both versions. Only fully covered tunnel intervals on the specified road versions may be treated as ground. A changed road version needs a new review.
* `fr_toll_gantries.json.gz` contains 55 electronic crossings. The 12 December 2026 Geofabrik extracts for Auvergne, Basse-Normandie, Bourgogne, Haute-Normandie and Île-de-France supply 53. Two further A4 points are from the 14 December 2026 OpenStreetMap API, nodes 90457331 and 2279710264. [Sanef](https://www.autoroutes.sanef.com/fr/assistance/boulay/comment-fonctionne-boulay) describes the 72-hour deadline and local payment terminal.
* `fr_toll_history.json.gz` indexes four disused reader points, two demolished booth footprints and seven gantries of uncertain operational status. The source is the [QLever OSM planet endpoint](https://qlever.dev/osm-planet) with current tags verified against the [OpenStreetMap API](https://api.openstreetmap.org/) on 14 December 2026. Way locations use a representative vertex. This evidence cannot activate signs or reconstruct structures. Current building footprints retain their ordinary scenery ownership and safety checks.

The inventory is incomplete. OSM can omit or delete former objects and is not an operator register. Changes in service, local payment exemptions, removal of an old booth and the start of a new reader need independent evidence. No toll-data requests are made while driving.

## Rebuild

Use the project's Python environment. Prepare a local OSM JSON export of current elements with type, ID, version, tags and way member nodes. Include public crossings from the base inventory, their referenced ways and all matching OSM roofs from the pinned Overture building cache. The optional archive uses the same format for earlier roof versions.

```sh
python tools/build_fr_toll_passages.py --cache PMTILES_CACHE --release 2026-11-18.0 --osm current.json --archive previous-roofs.json
python tools/build_fr_toll_gantries.py --base original-gantries.json.gz --source "Geofabrik France regional extracts 2026-12-12, OSM API A4 2026-12-14" --country-bands country_bands.bin supplement.json
python tools/build_fr_toll_history.py --query former.json electronic.json --osm nodes.json ways.json --country-bands country_bands.bin --source "OpenStreetMap via QLever, checked against OpenStreetMap API on 2026-12-14"
```

The gantry supplement must be disjoint and operationally reviewed. Use the original 53-record base for this increment. Save SPARQL JSON results for `tools/fr_toll_former.rq` and `tools/fr_toll_electronic.rq` from QLever. Check for result truncation, filter to France and retrieve current OSM API elements of the unresolved candidates. Preserve their versions and timestamps. Rebuilding from different snapshots will change the output.

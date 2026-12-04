# French winter equipment zone signposts

The offline catalogue contains 144 opposing B58 entry and B59 exit pairs and 40 B58 RAPPEL posts. The signpost locations are estimates for scenery. The builder uses timed winter equipment coverage from fully verified commune statuses. It excludes partial and uncertain coverage and requires stable inside and outside samples on the same mapped road. It selects two-way departmental approaches, away from motorway ramps and tunnels. Longer approaches can get a reminder inside the zone.

- Zone statuses come from Alpiroute’s 1 December 2026 reconciliation of published prefectural orders, under Licence Ouverte 2.0. [Data and licence](https://alpiroute.com/donnees)
- Commune polygons come from Etalab’s IGN ADMIN EXPRESS 2026 administrative contours, under ODbL 1.0. [Data and licence](https://www.data.gouv.fr/datasets/contours-administratifs)
- Road alignments come from OpenStreetMap contributors under ODbL 1.0. The Overpass extract uses the `2026-12-03T23:00:51Z` OSM snapshot. [OpenStreetMap copyright and licence](https://www.openstreetmap.org/copyright)

Use `tools/build_fr_winter_zones.py` with the source CSV, commune GeoJSON, and Overpass road geometry. The release extract covers approach areas in the Alps, Jura and Vosges, Massif Central, and on both sides of the French Pyrenees. Each entry records the source OSM way and a face bearing. Exact mapped signs take precedence in the runtime placer.

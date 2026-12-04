# French Alps gondola pilot

`fr_gondolas.json.gz` contains gondola routes, terminals and pylons mapped by OpenStreetMap contributors and distributed under ODbL 1.0. Each route keeps its OpenStreetMap way ID and original point order. The two Transarc sections share one mapped station at Les Plagnettes. [OpenStreetMap copyright and attribution](https://www.openstreetmap.org/copyright) · [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/)

| Area | Gondola | OpenStreetMap way |
| --- | --- | --- |
| Chamonix valley | Flégère | [25277191](https://www.openstreetmap.org/way/25277191) |
| Chamonix valley | Planpraz | [187932942](https://www.openstreetmap.org/way/187932942) |
| Chamonix valley | Charamillon | [23186074](https://www.openstreetmap.org/way/23186074) |
| Chamonix valley | Vallorcine | [37281908](https://www.openstreetmap.org/way/37281908) |
| Portes du Soleil | Ardent | [446569623](https://www.openstreetmap.org/way/446569623) |
| Portes du Soleil | Super-Châtel | [24898714](https://www.openstreetmap.org/way/24898714) |
| Les Arcs | Transarc I | [1344604210](https://www.openstreetmap.org/way/1344604210) |
| Les Arcs | Transarc II | [1344604208](https://www.openstreetmap.org/way/1344604208) |

The gondolas appear in the operators’ resort and lift guides. [Mont-Blanc Natural Resort](https://domaineschamonix.montblancnaturalresort.com/fr/billetterie/chamsummerdeal) · [Portes du Soleil](https://www.portesdusoleil.com/app/uploads/lesportesdusoleil/2025/05/PLAN-BIKE-PARK_MORZINE.pdf#page=1) · [Les Arcs](https://www.lesarcs.com/fr/telecabine-transarc-1)

Rebuild with `tools/build_fr_gondolas.py` and a France border band file. The script’s docstring contains the Overpass query. The source timestamp is `2026-12-04T06:25:37Z`. The builder checks that each selected route is in France and has mapped terminal stations, at least two mapped pylons, and support spans of at most 600 m. [Overpass endpoint used for this extract](https://maps.mail.ru/osm/tools/overpass/api/interpreter)

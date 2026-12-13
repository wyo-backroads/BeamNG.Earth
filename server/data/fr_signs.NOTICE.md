# French sign snapshots — ODbL 1.0

**© OpenStreetMap contributors.** These derivative databases are available under
the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
[OpenStreetMap copyright and attribution](https://www.openstreetmap.org/copyright).
They are separate from the MIT code and original mesh assets.

`fr_town_signs.json.gz` contains 43,114 mapped sign candidates and 40,917
settlement centres (cities, towns, villages and the hamlets referenced by signs).
`fr_direction_signs.json.gz` contains 2,061 candidates derived from white/black
`type=destination_sign` relations with explicit destination text and usable
outgoing geometry. Counts are source candidates, not a promise every candidate
will render: runtime country, road, orientation and clearance filters still apply.

These are metropolitan France/Corsica snapshots from Overpass on 29 October 2026,
not a global sign inventory. The town requests have several source timestamps;
the compressed JSON metadata retains them and the direction snapshot's timestamp.
Nodes/relations keep their OSM IDs; road references are retained when supplied.
Sources are restricted to FR by the separate country database. Stored JSON is the
complete editable derivative database. The fetch/build tools document queries,
selection and omissions; `fr_sign_sources.json` records source response hashes.

Names come from OSM. An unnamed mapped city-limit node may take the nearest
unambiguous named settlement within 1,500 m; these records carry `name_estimated`.
Missing town-sign orientations can be estimated from a matching settlement
centre. A separate runtime fallback may add estimated
entries at sustained built-up transitions on otherwise unmapped approaches.
These estimates are not surveyed sign positions or administrative town boundaries.
Direction arrows never invent destination names or routing distances. Unsupported
colours and ambiguous geometry are omitted; most tourist/hiking signs are excluded.

Tools: `tools/fetch_fr_sign_data.py`, `tools/build_fr_sign_data.py`,
`tools/build_fr_direction_data.py`. Requests use public Overpass only during
explicit developer acquisition; players never query it for these bundled signs.
Refreshing OSM data changes content; inspect it and update the runtime SHA pins.

`fr_exit_fallbacks.json.gz` and `fr_through_fallbacks.json.gz` use the Geofabrik
France extract `france-261128.osm.pbf`. They retain connected, directed road
paths, mapped destination names and evidence for each recovered guide. The
through index also retains explicit bridge legends and groups of lanes with
matching destination and numbered-route tags. The inferred records can follow
connected bridge segments and keep the mapped European route numbers. Matching
destination lists at both ends can support a longer gap on the same directed
road. The runtime uses published and reviewed legends first.
`fr_service_approaches.json.gz`
contains short approach samples for comparing service ramps across map snapshots.
The compressed data includes source metadata. The companion build tools are
`build_fr_exit_fallbacks.py`, `build_fr_through_fallbacks.py` and
`build_fr_service_approaches.py` in `tools/`.

`fr_service_facilities.json.gz` contains closed French OSM service and rest
area polygons, mapped amenities inside them and additional directed ramp links
where a unique posted site name matches ahead. The national Geofabrik France
service polygons and amenity nodes near signed approaches are supplemented
with OSM map extracts for the A10 Orléans and A89 Brive service areas.
Coverage is incomplete, particularly for amenities mapped only as buildings.
The builder is `tools/build_fr_service_facilities.py`. Pass the national
polygon geometry and amenity nodes before newer XML extracts so updated
observations take precedence. Rebuild after refreshing `fr_service_areas.json`
to renew the ramp association fingerprint.

`fr_distance_boards.json.gz` uses the same Geofabrik France extract for directed
road routing and the bundled OSM place centres for destination access. The
builder samples eligible corridors every 20 km and estimates distances from
the mapped network. Photographed and mapped distances take priority.

`fr_substitution_refs.json` uses the same France extract to recover mapped S
numbers from directed destination tags at matching sign stations. The runtime
keeps those numbers with their mapped approach. The file records the source
metadata and ODbL attribution. The builder is `tools/build_fr_substitution_refs.py`.

`fr_decisions.zip` indexes directed, two-branch motorway and expressway
choices in the [Geofabrik France extract](https://download.geofabrik.de/europe/france/france-261128.osm.pbf)
of 28 November 2026. © OpenStreetMap contributors under ODbL 1.0.
Format 2 also uses the 12 December 2026 Geofabrik France and Normandy extracts
and a sample of Overture Maps Foundation transportation release 2026-11-18.0
(ODbL 1.0). Attribution and build steps are in
[the replay guide](../../docs/FRENCH_NAVIGATION_REPLAY.md).
The extracted and normalized `fr_liaisons_2025.json.gz` comes from the
Ministère chargé des transports, SDNSD Annexe 2 (2025) and SDSDI amendments,
[Licence Ouverte 2.0](https://www.sdnsd.developpement-durable.gouv.fr/mentions-legales-a1489.html).
See [itinerary sources and dates](../../docs/FR_LIAISONS.md).
The archive stores the approach split into source ways, surveyed lane
destinations where tagged, connected route references, and reasons for
withholding suggestions without adequate evidence. A matching row in
`fr_entry_gantries.json` preserves the reviewed board text. No runtime
network download is needed. Each JSON member covers half a degree in
longitude and latitude and owns each fork by its node. The ZIP comment
records the input hashes and format. Regenerate with
`tools/build_fr_decisions.py`, passing the same trusted local first and
second passes, country bands and snapshot URL as the exit fallback builder.

Corsican territorial route cartouches are styled after the
[photographed T301 directional sign](https://commons.wikimedia.org/wiki/File:Route_territoriale_301_-_Corse.jpg).

- https://wiki.openstreetmap.org/wiki/Tag:traffic_sign=city_limit
- https://wiki.openstreetmap.org/wiki/Key:direction
- https://wiki.openstreetmap.org/wiki/Relation:destination_sign
- https://overpass-api.de/

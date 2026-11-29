# French road signs in BeamNG.Earth

On Windows, launch the fork with `tester_france.bat`. On Linux, run
`BNE_EU_ROAD_DETAILS=on ./run_server.sh -- --regional-poles europe`.
Keep **Highway signs** enabled for the guide boards and toll scenery and **Trees** enabled
for the roadside safety boards. They all appear automatically as you drive.

If the earlier French road signs ZIP is still installed, deactivate it in
BeamNG.drive’s Mod Manager to avoid duplicate signs at the test sites.

## Test routes

| Test route | BeamNG.Earth map pin | Drive toward |
| --- | --- | --- |
| D301 / D941 | `50.452833, 2.563944` | Béthune exit, eastbound |
| D301 / D57 | `50.46210, 2.53701` | Houdain exit, southeastbound |
| A26 Exit 13 | `49.61057, 3.65141` | Reims, southeastbound |
| A26 Exit 4 paired gantry | `50.678528, 2.244020` | Arras, southeastbound |
| A26 Exit 4 ramp toll | `50.66824, 2.25616` | Thérouanne, off Exit 4 |
| A26 Setques toll plaza | `50.71905, 2.17249` | Setques, toward the canopy |
| Calais A16 / A26 split | `50.9349, 1.8965` | Dunkerque, eastbound |
| Calais A216 shared advance signs | `50.9455024, 1.9047803` | A16, southbound |
| N89/E70 Artigues-près-Bordeaux | `44.8687823, -0.5004103` | Bordeaux, westbound |
| N118 Saclay | `48.7227358, 2.1679996` | Paris, northbound |
| D751 Port-Saint-Père | `47.1302072, -1.7466757` | D758 exit, westbound |
| A47 Aire Pays du Gier guide and variable-message display | `45.4896376, 4.5107469` | Lyon, eastbound |
| A47 Givors, Lyon and Valence kilometre board | `45.5032472, 4.5655954` | Lyon, eastbound |
| Bordeaux A630 / A62 | `44.77822, -0.56630` | Exit 19, eastbound |
| Bordeaux A630 procedural stack | `44.780618, -0.578787` | Exit 18, east-southeast |
| Bordeaux A630 Exit 18 cantilever | `44.7832967, -0.5880527` | Exit 18, eastbound |
| Aire de Thouars Nord cantilever | `44.7804071, -0.5772593` | Thouars Nord, westbound |
| Villenave-d’Ornon roundabout directions | `44.7786634, -0.5723694` | Le Brucat, east-southeast |
| Haillicourt and Houdain country-road directions | `50.4637731, 2.5587949` | Junction, eastbound |
| A5 distance board | `48.22920, 4.17964` | Langres, eastbound |
| A11 130/110 rain reminder and safety corridor | `48.5116, 1.7640` | Chartres, westbound |
| A7 safety corridor | `45.4500, 4.8290` | Vienne, southbound |
| A10 safety corridor | `45.0420, -0.4475` | Virsac, northwestbound |

BeamNG.Earth fits supports to the loaded road. At Calais, the Exit 47 advance
stack sits above the two blue stacks on the A16/A26 split gantry. The actual
Exit 47 decision is farther ahead. Up to three advance boards on the same
carriageway can share a one-sided gantry when all are within 50 m of one another
and the support has clearance. The Calais A216 pair shows 500 m for Tunnel sous
la Manche and 1,000 m for Dunkerque and Lille. At Bordeaux, the advance boards use
right-side cantilevers where the road and shoulder can accommodate them.
On the A5, the photographed distances are shown at a reviewed test station.
Elsewhere, generated boards take destinations and kilometer values from the
road index.

French autoroutes and divided expressways use a shared decision gantry when
the road and shoulders have clearance. The through board uses mapped destinations
or the current route number. The fork ships an OpenStreetMap sign index for
metropolitan France, including Corsica. It supplies mapped exits and through
destinations alongside the weekly sign feed. Roads indexed as `primary` or
`secondary` qualify when they are tagged `motorroad=yes` or `expressway=yes` and
have a divided carriageway in the generated map.

Toll scenery follows mapped toll lanes. The same canopy and booth modules fit
ramp-scale toll stations and wider plazas. Setques and Thérouanne use dedicated
canopies with grounded supports on their mapped footprints. The booth planner
checks for direct access from the paved lanes, and advance signs leave space
from nearby direction gantries. Payment icons are lane-specific when
the map identifies the payment method. Other lanes show directional arrows.
The booths are scenery and vehicles can drive through the open lanes.

Named service areas on exit signs get their own blue strip and a separate
advance board when the approach has room. Aire Pays du Gier's pictograms come
from the photographed board and mapped amenities at the service area. French
kilometre boards use matching `destination` and `destination:distance` tags
where available. The A47 example uses the photographed values on an eastbound
test approach.

The overhead traffic fixtures come from `traffic_sign=variable_message` and
`man_made=surveillance` with `surveillance:zone=traffic` and `camera:mount=gantry`.
The road geometry determines the supports. Displays show a dark standby face.

The *corridor de sécurité* boards are planned at 300 m intervals on the A7,
A10, A11 and A62. The 130/110 rain reminder needs an explicitly mapped 130 km/h
dry limit. Both use the live road and skip shoulders with insufficient
clearance. [French trial sites](https://www.legifrance.gouv.fr/jorf/id/JORFSCTA000045570830)

## Development updates

The procedural signs are part of the fork’s world server. When merging a
later upstream `dev` build into `french-road-sign-addon`, run the French sign
checks in the quality gate before packaging the fork.

The source extract is recorded in `server/data/fr_signs/manifest.json`. To refresh
it, install `osmium==4.3.2` into the project's Python environment and run the
builder with a Geofabrik France PBF and the regional `country_bands.bin` file.
Build into a fresh directory, then replace the bundled index as a unit.

```sh
python tools/build_sign_tags.py france-latest.osm.pbf build/signs-fr-next \
  --france-overlay --country-bands /path/to/country_bands.bin
```

Run `python tools/build_french_motorway_safety.py` from the repository root to
rebuild the four safety models and lossless face sources. The regular installer
cooks the sources into mipmapped BC7 sRGB DDS textures. Typoroute L1 and D-DIN
are distributed under the SIL Open Font License. [Font notices](../../tools/fonts/town/NOTICE.md)

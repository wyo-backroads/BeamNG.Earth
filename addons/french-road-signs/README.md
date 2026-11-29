# French road signs for BeamNG.Earth

Put [beamng-earth-french-road-signs.zip](beamng-earth-french-road-signs.zip)
in your BeamNG.drive `mods` folder. If you have an earlier copy, replace it
with the game closed. Start BeamNG.Earth as usual. The add-on places the
authored models as you approach the sites in its placement catalogue.

Automatic placement uses the BeamNG.Earth modding API v1 in single-player.
The mounts are estimated from mapped road geometry and the reference photos.
The add-on checks the ground loaded by the game before placing a sign.

## Drop-in test routes

These coordinates put you on the approach to each sign or set of signs.

| Test route | BeamNG.Earth map pin | Drive toward |
| --- | --- | --- |
| D301 / D941 exit and D301 median stack | `50.452816, 2.562127` | Béthune exit, eastbound |
| D301 roadside confirmation stack | `50.45286, 2.5680` | Houdain, westbound |
| D301 / D57 exit | `50.46354, 2.53539` | Houdain, southeastbound |
| Calais A16 / A26 gantry | `50.9352822, 1.8991439` | Dunkerque, eastbound |
| Bordeaux A630 / A62 gantry | `44.7782225, -0.5663038` | Exit 19, eastbound |
| A5 kilometer-distance board | `48.22920, 4.17964` | Langres, eastbound |
| A11 130/110 rain reminder | `48.5116, 1.7640` | Chartres, westbound |
| A7 safety corridor panels | `45.4500, 4.8290` | Vienne, southbound |
| A10 safety corridor panels | `45.0420, -0.4475` | Virsac, northwestbound |

The A26 Exit 13 example and nationwide procedural sign styles use the native
fork build below.

## Model names

| Search for in the Asset Browser | Sign |
| --- | --- |
| `bne_fr_d301_signs_d57_exit` | D57 cantilever exit for Bruay and Houdain |
| `bne_fr_d301_signs_d941_exit` | D941 cantilever exit for Béthune, Ruitz, Haillicourt and Z.I. de Ruitz |
| `bne_fr_d301_signs_d301_median` | D301 median through sign for A26, Lens, Liévin and Barlin |
| `bne_fr_d301_signs_d301_roadside` | D301 roadside confirmation sign for Bruay, Berck, Le Touquet, Amiens, Houdain, Divion and Saint-Pol-sur-Ternoise |
| `bne_fr_d301_signs_calais_gantry` | A16/E40 and A26/E15 gantry with Exit 47, the ferry terminal, toll panels and lane arrows |
| `bne_fr_d301_signs_bordeaux_gantry` | Bordeaux ring road and A62/E72 gantry with route badges, Exit 19 and lane arrows |
| `bne_fr_d301_signs_a5_distance` | A5/E54/E17 roadside board showing kilometer distances to Mulhouse, Lyon, Dijon, Nancy and Chaumont |
| `bne_fr_d301_signs_rain_speed_reminder` | Motorway safety board with 130 km/h dry and 110 km/h in rain |
| `bne_fr_d301_signs_corridor_slow` | *Corridor de sécurité* panel 1, *je ralentis* |
| `bne_fr_d301_signs_corridor_move` | *Corridor de sécurité* panel 2, *je m’éloigne* |
| `bne_fr_d301_signs_corridor_change_lane` | *Corridor de sécurité* panel 3, *je change de voie si possible* |

## Native fork build

For the fork’s procedural French sign styles, start this branch of BeamNG.Earth
with `tester_france.bat` on Windows or
`BNE_EU_ROAD_DETAILS=on ./run_server.sh -- --regional-poles europe` on Linux.
Use the **Highway signs** setting for the streamed guide boards. The four
authored safety models also need the sign ZIP above in the BeamNG.drive `mods`
folder. Keep **Trees** enabled for their roadside streaming layer.

| Test route | BeamNG.Earth map pin | Drive toward |
| --- | --- | --- |
| D301 / D941 | `50.452833, 2.563944` | Béthune exit, eastbound |
| D301 / D57 | `50.46210, 2.53701` | Houdain exit, southeastbound |
| A26 Exit 13 | `49.61057, 3.65141` | Reims, southeastbound |
| Calais A16 / A26 split | `50.9349, 1.8965` | Dunkerque, eastbound |
| Bordeaux A630 / A62 | `44.77822, -0.56630` | Exit 19, eastbound |
| Bordeaux A630 procedural stack | `44.780618, -0.578787` | Exit 18, east-southeast |
| Bordeaux A630 Exit 18 cantilever | `44.7832967, -0.5880527` | Exit 18, eastbound |
| Aire de Thouars Nord cantilever | `44.7804071, -0.5772593` | Thouars Nord, westbound |
| Villenave-d’Ornon roundabout directions | `44.7786634, -0.5723694` | Le Brucat, east-southeast |
| Haillicourt and Houdain country-road directions | `50.4637731, 2.5587949` | Junction, eastbound |
| A5 distance board | `48.22920, 4.17964` | Langres, eastbound |
| A11 safety corridor | `48.51085, 1.75607` | Chartres, westbound |

The guide signs use native streamed assemblies with the reviewed layouts and
destination text. BeamNG.Earth fits each support to the loaded road. At the
Calais A16/A26 fork, the Exit 47 advance stack sits above the two blue lane
stacks on one gantry. The actual Exit 47 decision is farther ahead. At Bordeaux,
advance boards use right-side cantilever arms where the road and shoulder can
accommodate them. The A5 face uses the photographed distances at a test
station on the road segment with the same destinations.

The fork also uses the Calais and A5 layouts for procedural signs elsewhere in
France. It takes destination names and distances from the road index and builds
the plates and supports for that road. These generated signs are part of the
fork's France mode. The drop-in ZIP provides the authored props at the test
sites above.

The *corridor de sécurité* boards are planned at 300 m intervals on the A11
toward Chartres and A62 toward Toulouse. The 130/110 board is eligible at sparse
motorway reference points with an explicitly mapped 130 km/h dry limit. A
board can be skipped when the loaded terrain, road, or roadside objects leave
insufficient clearance. [French trial sites](https://www.legifrance.gouv.fr/jorf/id/JORFSCTA000045570830)

## Manual props

1. Download [beamng-earth-french-road-signs.zip](beamng-earth-french-road-signs.zip).
   Leave it zipped and put it in your BeamNG.drive user folder’s `mods` directory.
   If you already installed the first test build, replace that ZIP while the game is closed.
   The launcher’s **Manage User Folder** menu can locate the folder.
2. Launch BeamNG.drive and load the BeamNG.Earth level or a stock Free Roam map.
   Leave your existing BeamNG.Earth mod enabled to test both together.
3. Press **F11**, open **Window → Asset Browser**, and search for
   `bne_fr_d301_signs`. Drag the meshes into the scene. Their pivots are at
   ground level and the faces point along local −Y. Align the gantry frames
   with the road and rotate the signs to face approaching traffic.
4. Drive past the signs to check legibility and placement. On the Earth level,
   test near your current location during the same session because the streamed
   map moves its origin as you travel. For persistent scenery, place the assets
   on a regular map.

The ZIP ships its models, materials, placement data, and client extension
under the add-on’s own paths. The automatic Calais and Bordeaux mounts use
longer frames for the mapped carriageways, with the same sign faces. To
compare the standalone prop with the preview, place
`bne_fr_d301_signs_d941_exit` and look at the front of the cantilever.
The face has a yellow D941 route tab, a green BÉTHUNE panel, and white
destination panels below it.

## Build and verify

From the repository root, run `python tools/package_french_road_signs.py`
with Pillow, NumPy, and the fork’s bundled `earthfast` extension. The builder
checks placements, virtual paths, and material identifiers against the fork,
and packs the sign faces as mipmapped BC7 sRGB DDS textures. [BeamNG texture cooker documentation](https://documentation.beamng.com/modding/materials/texture_cooker/)

From the repository root, run `luajit addons/french-road-signs/tests/test_auto_spawn.lua`
to test the spawn and cleanup lifecycle with BeamNG.Earth's Lua API and mocked
BeamNG.drive engine calls.

Base revision checked against the add-on was
[`8852909`](https://github.com/exencendre/BeamNG.Earth/commit/885290949b7fc910ada19b9f0e93a758cc058a16).
Typoroute L1 is by Gwenaël Jouvin and licensed under the SIL Open Font License.
See the fork’s [font source and notice](../../tools/fonts/town/Typoroute-SOURCE.md).
D-DIN is distributed under the SIL Open Font License as documented in the
[font notices](../../tools/fonts/town/NOTICE.md).

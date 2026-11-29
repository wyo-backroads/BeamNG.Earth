# French road signs for BeamNG.Earth

This optional scenery pack adds eleven placeable assemblies to the French
infrastructure set. It covers exits and direction signs from the Rocade
Minière, two stacked motorway gantries, a roadside distance board, and motorway
safety reminders. The mounts use representative dimensions. The faces use artwork
drawn from the layout references and the fork’s Typoroute L1 and D-DIN fonts.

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

## Install and test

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

The ZIP contains only namespaced assets under `art/shapes/bne_fr_d301_signs/`.
The reference coordinates are places to test the props. If you teleport or
drive there, you’ll see the fork’s streamed signs. To compare with the preview,
place `bne_fr_d301_signs_d941_exit` and look at the front of the cantilever.
The face has a yellow D941 route tab, a green BÉTHUNE panel, and white
destination panels below it.

Place the three *corridor de sécurité* boards in order along the same approach
for an in-game test. For a later automatic rollout, the boards are intended as
occasional roadside sequences on suitable French motorway stretches. The
130/110 reminder belongs on stretches with a verified 130 km/h dry limit.

## Build and verify

From the repository root, run `python tools/package_french_road_signs.py`
with Pillow, NumPy, and the fork’s bundled `earthfast` extension. The builder
checks virtual paths and material identifiers against the fork and packs the
sign faces as mipmapped BC7 sRGB DDS textures. [BeamNG texture cooker documentation](https://documentation.beamng.com/modding/materials/texture_cooker/)

Base revision checked against the add-on was
[`8852909`](https://github.com/exencendre/BeamNG.Earth/commit/885290949b7fc910ada19b9f0e93a758cc058a16).
Typoroute L1 is by Gwenaël Jouvin and licensed under the SIL Open Font License.
See the fork’s [font source and notice](../../tools/fonts/town/Typoroute-SOURCE.md).
D-DIN is distributed under the SIL Open Font License as documented in the
[font notices](../../tools/fonts/town/NOTICE.md).

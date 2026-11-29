# French road signs for BeamNG.Earth

This optional scenery pack contains four assemblies modeled on the Rocade
Minière reference photos. It adds placeable props to the French infrastructure
set. Mount dimensions are estimates, and the face artwork was drawn from the
references using the fork’s Typoroute L1 lettering.

| Search for in the Asset Browser | Sign |
| --- | --- |
| `bne_fr_d301_signs_d57_exit` | D57 cantilever exit for Bruay and Houdain |
| `bne_fr_d301_signs_d941_exit` | D941 cantilever exit for Béthune, Ruitz, Haillicourt and Z.I. de Ruitz |
| `bne_fr_d301_signs_d301_median` | D301 median through sign for A26, Lens, Liévin and Barlin |
| `bne_fr_d301_signs_d301_roadside` | D301 roadside confirmation sign for Bruay, Berck, Le Touquet, Amiens, Houdain, Divion and Saint-Pol-sur-Ternoise |

## Install and test

1. Download [beamng-earth-french-road-signs.zip](beamng-earth-french-road-signs.zip).
   Leave it zipped and put it in your BeamNG.drive user folder’s `mods` directory.
   The launcher’s **Manage User Folder** menu can locate that folder.
2. Launch BeamNG.drive and load the BeamNG.Earth level or a stock Free Roam map.
   Leave your existing BeamNG.Earth mod enabled to test both together.
3. Press **F11**, open **Window → Asset Browser**, and search for
   `bne_fr_d301_signs`. Drag the four meshes into the scene. Their pivots are
   at the base of the supports and the faces point along local −Y. Rotate the
   placed objects to face approaching traffic.
4. Drive past the signs to check legibility and placement. On the Earth level,
   test near your current location during the same session because the streamed
   map moves its origin as you travel. For persistent scenery, place the assets
   on a regular map.

The ZIP contains only namespaced assets under `art/shapes/bne_fr_d301_signs/`.
The four props appear through manual placement. BeamNG.Earth continues to
generate its existing signs, including in France.

## Build and verify

From the repository root, run `python tools/package_french_road_signs.py`
with Pillow and NumPy installed. The builder checks virtual paths and
material identifiers against the fork, then writes the installable ZIP above.

Base revision checked against the add-on was
[`8852909`](https://github.com/exencendre/BeamNG.Earth/commit/885290949b7fc910ada19b9f0e93a758cc058a16).
Typoroute L1 is by Gwenaël Jouvin and licensed under the SIL Open Font License.
See the fork’s [font source and notice](../../tools/fonts/town/Typoroute-SOURCE.md).

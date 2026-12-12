# BeamNG.Earth French Scenery tester coordinates

Use **latitude, longitude** in the BeamNG.Earth map search. Spawn on a driving lane a short distance before the pin and face the heading shown. Many pins mark a sign face, bridge, crossing, or building. Use free camera for those. Allow the road, buildings and signs to finish loading before comparing a site. The French tester uses the stock vehicle plate font, which you can check on a freshly spawned stock vehicle anywhere.

**Rendered** means the position came from a server tile replay. **Mapped** and **reviewed** identify a source feature or a photo-based placement. **Approach** and **sample** are practical starting points. Inferred positions depend on the generated pavement, terrain and available clearance and can move slightly with map data updates.

## A75 ramp markings, entry gantry and crop lighting

Install the extracted tester with BeamNG closed, then restart the game and server. Keep the existing cache. The French tester enables both French and European road details.

| Stop | Latitude, longitude | What to check |
| --- | --- | --- |
| Saint-Germain, A75 exit 45 | `44.13675, 3.02418` | Look southeast for the fork. Drive northwest on the entrance ramp and inspect the divider, chevrons and both ramp edges. Continue across the A75 and back along the loop, then repeat with the tiles warm. |
| Rendered entrance gantry | `44.13632, 3.02470` | Check for a single blue board assembly about 27 m before the split. Look for **Montpellier / péage** on the left and **Clermont-Ferrand, Cahors, Mende, Rodez** on the right. |
| Soulobres, A75 | `44.09745, 3.02087` | Drive both ways over the crossing. Inspect the shoulder stripes, lane divisions and merge paint from road level. Check the road below separately for misplaced paint. There is no verified entrance gantry here. |
| Soulobres fields | `44.09745, 3.02087` | Save a low-sun camera angle across the rows. Compare **Vegetation overhaul** off, on and off again after server restarts. Keep date, sun, weather, shadows and camera identical. Check both sides of the rows and watch for brightness jumps as the models change detail. |

For a missing entry board set `BNE_FR_ENTRY_DEBUG=1` and `BNE_REVISIT_SKIP=signs` before starting the tester. Search the server log for `French entry gantry` and `476392354` to see the placement decision. Remove both overrides after the diagnostic run.

## French terrain and service-area checks

Use the same camera, time of year, weather, traffic, resolution and shadow quality for each comparison. Wait for loading to finish. Drive once from a fresh start, then repeat on a warm cache and record the two runs separately. Keep existing caches when switching profiles.

Dynamic cliffs are available by default. Respect any saved detail selections. For the coastal comparison select Extreme and bundled textures. Use `BNE_CLIFFS=off` for a control run. Toggle **Vegetation overhaul** under experimental graphics and restart the server. The startup override `BNE_VEG_OVERHAUL=on` takes priority over saved preferences. Remove it before testing the saved switch.

| Stop | Latitude, longitude | What to check |
| --- | --- | --- |
| Saint-Chély-du-Tarn, Route de Meyrueis | `44.34120, 3.39880` (approximate) | Inspect the downhill fill from the opposite side. Check the shoulder, uphill wall and neighboring road levels. |
| Sotteville-sur-Mer | `49.88766, 0.83012` | Move parallel to the coast and back. Check the rock crest and toe after loading, then at the change to distant terrain. |
| Saint-Aubin-sur-Mer | `49.88401, 0.84812` | Compare verges and woodland with the vegetation overhaul off and on. Check nearby fields for furrows, relief and stray shrubs in both modes. |
| D68 and Rue Jean Antheaume | `49.88158, 0.82959` | Drive both approaches. Check shared signposts, destinations, opposing arrows and sightlines. |
| A89, Lintillac | `45.18055, 1.47484` | Head northeast through the lane drop at `45.18130, 1.47536`. Check both median stripes, edges, lane widths and ramp paint. |
| Aire du Pays de Brive | `45.16088, 1.44215` | Drive through the Shell forecourt and test refueling on either side. Check the shop at `45.16075, 1.44032` and picnic area. |
| A10, Orléans Saran and Gidy | `47.98005, 1.85896` | Follow the A10 south to `47.97692, 1.85912`. Drive a truck under the gallery on both carriageways. Check the building as it changes detail, then enter each forecourt via the corresponding exit. |

For performance comparisons record average and 1% low FPS, frame-time spikes, GPU memory, server CPU and RAM, and the duration of visible tile loading. Keep the car speed and route fixed. The cliff debug overlay is for coverage diagnosis only. Turn it off for timing runs.

## A40 from the A404 fork to Sylans

For the viaduct, drive east out of Chamoise and then back west toward the tunnel. Speed heads show a fixed value from the local limit or the reviewed reference. Digital message boards show their recorded text or a fixed French safety advisory.

| What to check | Latitude, longitude | How to approach |
| --- | --- | --- |
| A40 distance board for Annecy and Oyonnax | `46.07429, 5.31111` | Approach east-southeast at about 112°. |
| A404 / Exit 8 advance gantry | `46.1285557, 5.5557187` | Rendered. Drive west at about 284° for the Paris, Strasbourg, Lyon and Bourg-en-Bresse stack and the Oyonnax / Hauteville-L. stack. |
| A404 / Exit 8 decision gantry | `46.1325783, 5.5449496` | Rendered. Continue west-northwest toward the fork. |
| Milan, Genève and Annecy distance board | `46.1282601, 5.5555974` | Rendered on the eastbound shoulder. The opposite carriageway carries the Exit 8 guides. |
| First straight digital gantry | `46.1289258, 5.5529866` | Rendered. Drive east toward Chamoise. Find the two overhead lane heads. |
| Dinoplagne **empreintes** board | `46.1275845, 5.5595069` | Rendered on the right of the eastbound A40 shortly before the Route de Brénod D31 overpass. |
| Striped **4,4 m** clearance bar | `46.1273341, 5.5630847` | Rendered east of the overpass. Head about 091°. The sign follows the mapped clearance. |
| Second straight digital gantry | `46.1276821, 5.5675727` | Rendered. Head about 083° for the paired lane heads and right-hand message cabinet. |
| Tunnel de Chamoise to Viaduc de Nantua–Neyrolles seam | `46.1412300, 5.6132992` | Eastbound approach. Check the grade at the portal, the low curb and the double steel rail. The grey **Viaduc de Nantua Neyrolles / Long: 1900m** panel is on the eastbound right parapet at `46.1413267, 5.6138159`. |
| Curved viaduct gantry over the D1084 | `46.1423830, 5.6181276` | Head east at about 083° for the two **110** heads under the upper message board. |
| Curved gantry with two **110** faces | `46.1414669, 5.6257062` | Rendered. Drive east across the viaduct. |
| A40 PR 118 and SOS phones | `46.1420692, 5.6284304` / `46.1415376, 5.6252448` / `46.1429874, 5.6297255` | Rendered. First is the small red-and-white kilometre marker on the eastbound inner parapet. The other two are deck-mounted SOS phones. |
| **LES VIES DE NOS AGENTS SONT ENTRE VOS MAINS** | `46.1438080, 5.6311046` | Rendered roadside digital board. Approach eastbound around the leftward curve at about 036°. |
| Westbound viaduct digital approach | `46.1416631, 5.6266438` and `46.1423038, 5.6165308` | Head west toward Chamoise for the lit overhead speed heads. |
| Westbound Chamoise portal cabinet | `46.14195, 5.61493` | Approach westbound for the message cabinet and speed heads on the curved frame. |
| Nantua viaduct deck lighting | `46.14248, 5.62064` | Use free camera to check the lamp bases on both decks and the lower roads beneath them. |
| Les Neyrolles curved message gantry | `46.1451395, 5.6321152` | Look for the amber **PAR VENT FORT / REDUISEZ / VOTRE VITESSE** advisory. |
| Sylans Exit 9, 500 m eastbound | `46.1504845, 5.6406471` | Rendered. Head northeast for **Saint-Germain-de-Joux / Aire du Lac**. |
| Sylans Exit 9, 150 m westbound | `46.1599572, 5.6513040` | Head southwest for the **110** heads under the **Nantua / Aire des Neyrolles** guide. |
| Sylans Exit 9, westbound decision gantry | `46.1589203, 5.6506136` | Rendered. Continue southwest. Compare the through and exit stacks. |
| Sylans Exit 9 underpass, east mouth | `46.1596357, 5.6516129` | From the lower D1084 ramps, head west through the concrete portal to the rest-area connector. |
| Sylans Exit 9 underpass, west mouth | `46.1596608, 5.6507217` | Head east on the lower rest-area connector. Check the smooth grade into the tunnel and the split towards the D1084 at the far end. |
| Nantua split-grade median and through guide | `46.1494116, 5.6392307` | Drive east toward Geneva. Look for a guide supported from the right shoulder and a steel rail alongside each of the two road levels. |
| La Nitrière A40 and D31 bridges | `46.12795, 5.55986` | Check the exposed edges of both short decks for the custom French steel rails. The ground-level median rails follow their respective carriageways. |
| La Nitrière bends-ahead sign | `46.1273841, 5.5592827` | Follow the D31 for the double-bend triangle. The bottom of the panel sits about 1.45 m above the verge. |
| A40 PR 133 | `46.1114281, 5.4650249` | Rendered sample of a plain motorway PR plate. |

[Chamoise and the viaduct on the map](https://www.openstreetmap.org/?mlat=46.14123&mlon=5.61330#map=16/46.14123/5.61330)

## D31 at Jalinard and railroad crossings in Ain

| What to check | Latitude, longitude | How to approach |
| --- | --- | --- |
| Jalinard D31 southeastbound, reported view | `46.05703, 5.65827` | Drive southeast. This pin is between the AB2 and the first forest-road junction. Look for open verges on the main road. |
| D31 AB2 advance warning | `46.0574278, 5.6573156` | Rendered. Head southeast to see the front. The placement is inferred 150 m before the first junction from mapped side-road yields. |
| Jalinard west forest-road yield | `46.0566171, 5.6589598` | Rendered just south of the D31 junction. Approach north on the side road to see **CÉDEZ LE PASSAGE** and the dashed white yield markings. |
| Jalinard east forest-road yield | `46.0563973, 5.6593967` | Rendered west of the D31 junction. Approach east on the side road. |
| D31f Route du Plâne yield | `46.0562015, 5.6600741` | Rendered. Approach southwest toward the D31. |
| Steep shoulder south of Jalinard | `46.0535585, 5.6661732` | Sample. Look for a short barrier on the drop side and the open shoulder opposite. Where fieldstone is disabled, the fallback uses steel. |
| Ruffieu speed-sensitive traffic signal, D31 | `45.99340, 5.66375` | Approach north, heading 354°. Find **VITESSE RESPECTÉE = FEU VERT**, then approach the signal at `45.99400, 5.66364` at or below 30 km/h. |
| Les Neyrolles PN49, Rue de la Devy | `46.1405830, 5.6330718` | Mapped crossing. Look for four raised half-barriers and a French advance triangle with **SIGNAL AUTOMATIQUE** on the southeast approach, about 45 m back. |
| Les Neyrolles PN50, Route du Poizat | `46.1414145, 5.6347299` | Mapped crossing. Look for two raised half-barriers and the advance triangle about 25 m back on the west approach. |
| Saint-Martin-du-Mont PN36 | `46.105153, 5.296204` | Start at heading 098° for the gated-crossing triangle and three-, two-, and one-stripe countdown markers. At the two-track crossing, check the black text of **UN TRAIN PEUT EN CACHER UN AUTRE**. |
| Pargny-la-Dhuys PN17, D202 | `48.958333, 3.552918` | Start at heading 185° for the locomotive triangle and countdown boards, then check the ungated crossing and crossbuck. |

[The reported D31 approach on the map](https://www.openstreetmap.org/?mlat=46.05703&mlon=5.65827#map=17/46.05703/5.65827) · [West mapped yield](https://www.openstreetmap.org/node/12858526424) · [East mapped yield](https://www.openstreetmap.org/node/12858526425) · [D31f mapped yield](https://www.openstreetmap.org/node/12858526423)

## A6 north of Lyon and other bridge details

| What to check | Latitude, longitude | How to approach |
| --- | --- | --- |
| A6 Exit 29 green and white destination panels | `46.10885, 4.75911` | Approach northbound near Taponas. Check all three registers and the 20 km header. |
| Black **l’Ardières** board | `46.1113361, 4.7609179` | Rendered photo-based board on the northbound right shoulder **before** the river. |
| Blue **PI / 411.1 / ARDIERE** plaque | `46.1116537, 4.7610767` | Rendered photo-based plate on the right-hand parapet, northbound. Use free camera for the small lettering. |
| **A6 411** marker and **FM 107.7 APRR** sign | `46.1125780, 4.7615905` and `46.1125753, 4.7616011` | Rendered northbound signs just past the bridge. The first coordinate is the PR marker. |
| Southbound **l’Ardières** board and blue **PONT** plate | `46.1129146, 4.7613230` and `46.1118981, 4.7608051` | Rendered inferred scenery. Return southbound, starting north of the crossing. |
| A6 Azergues bridge | `45.9116764, 4.7275203` and `45.9116884, 4.7270604` | Rendered plain **PONT** plates on the two decks. |
| A6 PR 379 | `46.3835354, 4.8493538` | Drive toward Paris for the FM 107.7 board with an APRR plaque and PR details. |
| A6 PR 247 | `47.3637233, 4.4173231` | Rendered sample of a plain motorway PR sign. |
| D1084, L’Ain near Chazey-sur-Ain | `45.9071975, 5.2361497` and `45.9070931, 5.2348429` | Rendered. The first point is the black river board and the second is a blue parapet plaque. |
| A42, L’Ain near Chazey-sur-Ain | `45.9062687, 5.2356671` and `45.9056997, 5.2346352` | Rendered motorway example of the same river board and plain blue parapet plaque. |
| A10, La Loire at Tours | `47.4037439, 0.7132853` and `47.4024199, 0.7122489` | Rendered river board, then a sample blue **PONT** plaque near the crossing. |
| A89 near PR 98 | `45.10913, 0.50483` | Route sample for an FM 107.7 board with the VINCI Autoroutes plaque. |
| A63 across the Atlandes / VINCI boundary | `43.7455419, -1.2246355` and `43.6792414, -1.3056528` | Generated ATLANDES and VINCI AUTOROUTES plaques on the Bordeaux-bound carriageway. |
| A40 across the ATMB / APRR boundary | `46.1356786, 5.7975335` and `46.0950319, 5.4201039` | Generated ATMB and APRR plaques on the Mâcon-bound carriageway. |

[A6 l’Ardière bridge on the map](https://www.openstreetmap.org/?mlat=46.11165&mlon=4.76108#map=17/46.11165/4.76108) · [IGN road reference points](https://www.data.gouv.fr/datasets/point-de-repere-des-routes-departementales-nationales-et-autoroutes)

## Lyon in two short drives

| What to check | Latitude, longitude | How to approach |
| --- | --- | --- |
| Basilique Notre-Dame de Fourvière | `45.76239, 4.82180` | Approach from the esplanade. In free camera, circle the four towers and city-facing rounded apse. The model footprint is centred near `45.7622766, 4.8226808`. Check that the forecourt is clear of the small building. |
| Hôpital de Fourvière and Cafétéria Horizon | `45.76279, 4.81752` and `45.76320, 4.82229` | Check the hospital wing’s extra windows and the civilian university building facade. Nearby, try ECAM Bonnetain at `45.76546, 4.82450`. |
| Roman theatre garden | `45.75953, 4.82159` | Face northwest from Rue de l’Antiquaille. Verify the two tall white blocks are gone from the garden paths. |
| Quai de Bondy upright signal | `45.76620, 4.82868` | The upper traffic head and low repeater should show the same active phase. |
| Quai Romain Rolland curved signal | `45.76476, 4.82923` | Check that both heads on the curved mast cycle together. |
| Rue François Vernay pedestrian entrance (B54) and exit (B55) | `45.76487, 4.82905` | Follow the quay south about 10 m. Turn west for the B54 and bollards, then head back toward the Saône for the crossed-out B55. |
| Rue Juiverie delivery access | `45.76585, 4.82725` | Turn south off Montée Saint-Barthélémy to check the signed delivery access. |
| Quai de Bondy **BUS** pavement marking | `45.76516, 4.82910` | Look down at the designated bus lane by the Saône. |
| Parking meter, accessible sign and paid garage | `45.76485, 4.82900` / `45.76440, 4.82897` / `45.75790, 4.83061` | In order, the green-and-blue meter, blue wheelchair sign, and Bellecour paid-parking sign. |
| Lycée La Martinière Diderot | `45.7683484, 4.8318699` | Approach southwest at about 219° for the yellow **PRUDENCE ENFANTS / RALENTISSEZ** sign. |
| Pont Alphonse Juin and Cordeliers balconies | `45.76332, 4.82955` and `45.76470, 4.83540` | Check both Saône bridge approaches and the façades around Cordeliers. |

[Fourvière on the map](https://www.openstreetmap.org/?mlat=45.76239&mlon=4.82180#map=17/45.76239/4.82180) · [Rue François Vernay on the map](https://www.openstreetmap.org/?mlat=45.76487&mlon=4.82905#map=17/45.76487/4.82905)

## Other motorway, truck and direction-sign runs

| What to check | Latitude, longitude | How to approach |
| --- | --- | --- |
| A25 toward Lille | `50.71062, 2.77671` | Route sample for the two overhead **130** faces placed from documented motorway reference points. |
| A22 toward Lille | `50.75752, 3.15118` | Approach southwest for the dual **110** gantry. Other installations are farther along the corridor. |
| A63 south of Bordeaux | `44.74773, -0.69920` and `44.74005, -0.71168` | Drive toward Bayonne for a two-lane gantry with lit speed heads, followed by a roadside **RESTEZ VIGILANTS** board. |
| Bordeaux A630 / A62 and A10 north of Bordeaux | `44.77847, -0.56769` and `44.8952852, -0.4972150` | Pole-mounted digital boards at the motorway branch and on the A10. At Exit 19, try the roundabout approach at `44.7779915, -0.5682499`, heading 143°. |
| A20 Montauban, Exit 62 **S4** | `44.0017004, 1.3751049` | Rendered 500 m advance. Drive east along the A20 toward Exit 62. The opposite approach carries **S5**. |
| A4 Champigny-sur-Marne, Exit 5 **S4** | `48.8290964, 2.4815493` | Rendered at the branch for Nogent-sur-Marne and Champigny–La Fourchette. Approach from Paris. |
| Local **S1 / S3** guides near Nogent-sur-Marne | `48.8354475, 2.4937054` and `48.8356719, 2.4937868` | Rendered. The first board points right and the second points straight ahead on its own approach. |
| A36 near Belfort, Exit 11b **S6** | `47.5851194, 6.8559770` | Rendered 500 m advance. Drive north toward the N19 branch. |
| Calais A16 / A26 split | `50.9349, 1.8965` | Drive east toward Dunkerque for split gantries. From `50.9362988, 1.9120693`, check the speed and 3.5 t plates on the westbound approach to Exit 47. |
| Calais A216 and ferry terminal | `50.9455024, 1.9047803` and `50.96386, 1.90436` | First pin is the southbound shared gantry toward A16. Second pin is northbound toward the ferry terminal for the diagram and sound walls. |
| Marck A16 destination fallback | `50.9346909, 1.9852743` | Head 279°. Nearby at `50.9472062, 1.9669221`, head south-southeast for the 80 km/h and no-overtaking stack. |
| A26 Thérouanne double guide and SOS | `50.678528, 2.244020` and `50.6691201, 2.2528845` | First check the southeastbound Exit 4 gantry. At the second pin head 331° toward the phone and advance sign. |
| A26 Setques and Exit 4 ramp toll | `50.71905, 2.17249` and `50.66824, 2.25616` | Check the mainline toll canopy, then the smaller Thérouanne ramp booth. The A26 distance board for Arras and Lille is near `50.66817, 2.25338`, facing southeast. |
| A26 Exit 13 and stopping bay | `49.61057, 3.65141` and `50.1846267, 3.1021414` | First is the Reims direction guide, southeastbound. Second is the stopping-bay sign, southbound. |
| A10 Saint-Arnoult and D205 Mer tolls | `48.5510581, 1.9232001` and `47.7292681, 1.5076823` | A10 northeast toward Paris for countdowns and canopy. D205 at 143° for the local-road **PÉAGE** approach. |
| A10 Exit 16 Chambord tourist signs | `47.7344760, 1.5141095` | Head 237° toward the Mer–Chambord exit. |
| A7 Lançon-de-Provence toll | `43.5947870, 5.1699259` and `43.5928579, 5.1782286` | Approach the canopy from each direction. The eastbound 600 m Télépéage board is near `43.5959601, 5.1656391`. |
| A7 Tournon Exit 13 | `45.0776396, 4.8700281` | Rendered 1,000 m overhead advance, heading 209°. Continue south to `45.0733217, 4.8684166` for the 500 m board and `45.0692762, 4.8697487` for the decision gantry. |
| A7 Vienne safety corridor and camera gantry | `45.4500, 4.8290` and `45.4098569, 4.8221648` | Sample both on the southbound carriageway toward Valence. |
| A9 Nîmes, A54 / Exit 25 | `43.7964794, 4.3069822` | Northeastbound toward Orange and Lyon for the 3,000 m notice, diagram and gantry. The green split marker is at `43.8092935, 4.3428531`. |
| A47 Saint-Chamond, Gier and Givors | `45.4871530, 4.5047807` / `45.4895522, 4.5105217` / `45.5032472, 4.5655954` | One eastbound run. Start at 051° for **110 RAPPEL**, then look for the service-area countdown, variable-message board and distance board. |
| A43 L’Isle-d’Abeau | `45.6040116, 5.2332258` / `45.6082764, 5.2323917` / `45.6166090, 5.1929708` | Northbound ramp toll, westbound service-area countdown, and east-southeastbound paired **130 RAPPEL** respectively. |
| A89 Tunnel de Violay | `45.8642208, 4.3782243` | Head 246° westbound for an inferred speed gantry and C111 entrance. Drive through to the C112 exit. |
| A5 distance board and A11 rain reminder | `48.22920, 4.17964` and `48.5116, 1.7640` | A5 eastbound toward Langres. A11 westbound toward Chartres for the 130/110 km/h rain reminder. |
| N165 Quimper / N118 Saclay / D751 Port-Saint-Père | `48.19493, -4.04484` / `48.7227358, 2.1679996` / `47.1302072, -1.7466757` | South on the N165 for Quimper 25 km, north on the N118 toward Paris, west on the D751 toward Exit D758. |
| Dirinon communal **C10** | `48.4166235, -4.2962593` | Mapped sign location. Check the white route cartouche with dark lettering. |
| Dijon A31 southbound through gantry | `47.3559301, 5.1622881` | Rendered. Head 180° for Lyon, Besançon, Dole and Dijon-Sud on the same guide. |
| Dijon D700 and N274 | `47.3445220, 5.1521456` and `47.3369, 5.1217` | Begin the D700 at 283° for Varois-et-Chaignot / Couternon, and repeat the opposing approach. The bypass has a surveyed 110 km/h board. |
| D942 Monteux expressway | `44.0444579, 4.9823855` and `44.0462958, 4.9940418` | Rendered 1,000 m white guide at 065°, then head east for the gantry. Check Loriol-du-Comtat, Monteux-Est and BIS Lyon. |
| D301 Houdain and D941 junctions | `50.4520839, 2.5469751` / `50.4538535, 2.5435712` / `50.452833, 2.563944` | Head 296° to the westbound Houdain-Centre diagram. The opposite D301 approach has a 100 m diagram at heading 160°. The third pin is eastbound toward the Béthune exit. |
| D301 Houdain bend and D57 turn restriction | `50.4592680, 2.5387613` and `50.4634775, 2.5355995` | Check the bend warning and blue chevrons northeastbound, then the no-left-turn sign on the northwestbound approach. |

## Streets, rural details and weather signs

For the night reflection check, use the same car and viewing angle with the headlights off and on. A night pass at the Marck speed stack, the A404 guide, and the D154 Arques town sign covers three sign families.

| What to check | Latitude, longitude | How to approach |
| --- | --- | --- |
| Varois-et-Chaignot, primary school | `47.3511554, 5.1303260` | Drive southwest at about 239° past Groupe scolaire Henri-Vincenot. Look for the triangle with **ÉCOLE** plaque and pavement stencil. Check both approaches. |
| Paris Quai de la Rapée and Rue de l’Amiral Roussin | `48.83897, 2.37622` / `48.83888, 2.37590` / `48.84465, 2.29936` | Signal examples at headings 232° for the curved mast and 032° for the upright repeater. The third pin is a mapped paid-parking meter by the curb. |
| Knutange alternate parking | `49.33599, 6.04640` | Head 300° on Rue des Alliés for the numbered alternating-parking disc. |
| Saint-Étienne tow-away and Villennes end of speed limit | `45.42310, 4.39109` and `48.93464, 2.00002` | Head 347° for the no-stopping disc and tow-away plate, or 320° for the crossed-out speed limit. |
| Route du Val-Fleury **80 RAPPEL** | `45.5228189, 4.4992638` | Start at 246°, heading west through the bend. |
| Isques D901 and D13 Route d’Allègre | `50.6723714, 1.6572788` and `45.2743230, 3.7246147` | At Isques head 318° for AB6. At Allègre head 023° for AB7. Isques also has a no-stopping sign near `50.6732003, 1.6556907`, heading 304°. |
| N85 Puymonbeau and N94 La Roche-de-Rame | `44.5869070, 6.0813835` and `44.7570493, 6.5738761` | Head 355° toward the D944 priority warning. Drive N94 south toward Camping Le Verger and turn toward D38 for the rural destination boards. |
| Hénoville road and village furniture | `50.5235535, 1.9622180` / `50.5232521, 1.9607339` / `50.52336, 1.96013` | Start westbound at the roundabout and check the splitter, give-way paint and sidewalk. The other pins are the D108 crosswalk and D129 bus stop with a green bottle bank. |
| Calais Rue du Nord | `50.9651136, 1.8742820` | Head 020° and check the roundabout sidewalk and splitter clearance. The nearby cycleway entrance sign is at `50.9559350, 1.8760608`, facing southbound. |
| Montée de la Croix Blanche, Saint-Alban-de-Roche | `45.60067, 5.22753` and `45.60077, 5.22766` | First pin is the mapped paved driveway. Look across the road at the second to check the short inferred fence is gone. A retaining wall is farther along at `45.6015849, 5.2284865`. |
| Fieldstone near Trémouille, Gavrelle and Les Sept Laux | `45.4050024, 2.6814711` / `50.3286460, 2.8861118` / `45.2674414, 5.9543443` | D22 roundabout, D33 village road, and the Route de La Planta downhill parapet, respectively. |
| Construction warnings in Aubervilliers and Paris | `48.9144705, 2.3810574` and `48.8837264, 2.3527847` | Head 019° for the Métro works or 083° for the Hôpital Lariboisière works. These are map-dependent examples. |
| Moulin d’Épuyer, D236 winter chain sign | `46.23015, 6.53233` | Head 152° and follow the bend. The right-shoulder sign is near `46.22993, 6.53248`. Check that the house clears the road. |
| Col de Bussang, N66 | `47.8724859, 6.8351238` and `47.8815681, 6.9497785` | Drive east for the blue chain sign and **Verglas fréquent**, then the crossed-out chain sign. |
| D250 Route des 7 Laux winter zone | `45.2704227, 5.9515182` / `45.2701939, 5.9569565` / `45.2705471, 5.9511422` | Eastbound entry and **RAPPEL**, then westbound **FIN DE ZONE**. |
| Col de la Ramaz south approach | `46.15661, 6.58032` | Head north-northeast for the frequent-ice warning. |

## Buildings, town props, farms and loading fixes

| What to check | Latitude, longitude | How to approach |
| --- | --- | --- |
| Arques-la-Bataille D154 town cartouche | `49.89107, 1.11795` | Check the town name and route number from both sides, including where the posts end. |
| Arques church and château | `49.8821801, 1.1281984` and `49.8774776, 1.1268073` | Use free camera. Compare the slate nave, taller chancel and bell tower with the castle’s walls, open courts and grade. |
| Dijon church and gate circuit | `47.32329, 5.03473` / `47.32149, 5.03442` / `47.32266, 5.04157` | Porte Guillaume, Saint-Bénigne’s spire and Notre-Dame. Compare with Saint-Jean at `47.32033, 5.03619` and Saint-Michel at `47.32104, 5.04526`. |
| Dijon squares | `47.32264, 5.04107` / `47.31900, 5.04038` / `47.32209, 5.04224` | Drive Place Notre-Dame to check wheel contact, then use free camera for the managed furniture at Cordeliers and the existing furniture at Place des Ducs. |
| Grenoble historic gates | `45.19360, 5.71943` and `45.19795, 5.73177` | See the Porte de France memorial recess and the open passage at Porte Saint-Laurent. |
| Paris Avenue de Ségur and Invalides | `48.85028, 2.30851` and `48.855024, 2.312644` | Listen for the cobbled surface on Ségur. Use free camera at Invalides to inspect the dome and lantern on their base. |
| Eiffel Tower at night | `48.8582685, 2.2945138` | Mapped footprint centre. Compare the tower lighting in daylight and after dark. |
| Paris façades and offices | `48.85699, 2.35002` and `48.89250, 2.23700` | Hôtel de Ville for historic façades and dense street fronts, then La Défense for office frontage styles. |
| Paris Pitié-Salpêtrière hospital | `48.83680, 2.36442` | Inspect the civilian facade on the Antonin Gosset building. |
| Cimetière Saint-Léon, Bayonne | `43.48522, -1.48400` | Enter from Rue de Baltet or use free camera. Check rows of uninscribed slabs, upright stones and vaults, with clear aisles along mapped paths. A generic monument marks the mapped military memorial at `43.4859602, -1.4831656`. [OpenStreetMap cemetery boundary](https://www.openstreetmap.org/way/45457108) · [Bayonne cemetery register](https://cimetiere.gescime.com/Cimetiere/bayonne-cimetiere-64101/CimetiereSaintLeon). |
| Calais concrete water tower, bakery and café | `50.9571147, 1.8761574` / `50.9578848, 1.8495759` / `50.95158, 1.85380` | Check the water tower surface, bakery display and terrace seating. |
| Regional industry and retail frontages | `50.72514, 2.16942` / `50.95278, 1.91576` / `45.60001, 5.23453` | Wisques workshops, Calais industrial sheds and L’Isle-d’Abeau retail halls. |
| Norges-la-Ville farmland | `47.40866, 5.07665` / `47.40653, 5.07927` / `47.40692, 5.08173` | Check the village edge, then hover above Rue des Sources. At the last pin, drive slowly across the plowed rows to feel up to 16 cm of relief from crest to trough in Detail or Terrain mode. |
| Leulinghem and Calais fields | `50.7171765, 2.1869934` and `50.95742, 1.92249` | Check permanent round bales from the adjoining roads. The mapped Leulinghem pasture sample is at `50.7102091, 2.1861788`. |
| Vienne farms | `45.4748620, 4.8118781` | Check covered firewood beside the farm buildings. Compare with the Town, farm and construction props setting off and on. |
| Chamonix lifts | `45.94177, 6.88528` and `45.92404, 6.86319` | Start at the Flégère or Planpraz valley station. Follow the cables in free camera to `45.96034, 6.88704` or `45.93585, 6.85259`, respectively. |
| Combloux and Setques churches | `45.89609, 6.64192` and `50.71266, 2.16229` | Compare the Alpine roof and regional details with the northern stone and window treatment. |
| La Tour-du-Pin A43 and repeat-drive routes | `45.56163, 5.42990` / `50.709805, 2.144298` / `48.855938, 2.325584` | Check that all road and building tiles finish at La Tour-du-Pin. Compare repeat-drive frame times in rural Setques or dense Paris. |

For a report, include the pin, driving heading, screenshot, and whether this was the first visit or a repeat drive. The tester includes setup instructions in `docs/FRANCE_TEST_CHECKLIST.md` and additional routes in `addons/french-road-signs/README.md`.

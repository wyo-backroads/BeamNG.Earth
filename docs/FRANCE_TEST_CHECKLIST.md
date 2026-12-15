# French Scenery test checklist

This development build runs on BeamNG.Earth **1.11.2-beta**. It includes the changes made since the public French Scenery 1.0.2 release.

Use the [test-drive coordinate guide](FRANCE_TEST_COORDINATES.md) for map pins and approach directions.

## Launch on Windows

1. Close BeamNG.drive and any BeamNG.Earth launcher or server.
2. Extract the tester ZIP into a folder and open it. On a fresh setup, install Python 3.10 or later and add it to PATH if the launcher prompts for it.
3. Run `BeamNG.Earth-French-Tester.exe` and follow the prompts. Select your active BeamNG.drive user folder if asked. The launcher starts the French world server and opens BeamNG.drive once the server is ready.
4. Choose **Freeroam → BeamNG.Earth** and leave the launcher window open while you play. To start the server and game manually, use `tester_france.bat` and then open BeamNG.drive.

## Launch on Linux

1. Start BeamNG.drive once from Steam to create its user folder, then close it and any BeamNG.Earth server.
2. Extract the tester ZIP into a writable folder. The bundled server targets x86-64 Linux with glibc 2.34 or later and needs Python 3.10+ with `venv` support. On Debian or Ubuntu, the `python3-venv` package supplies it.
3. In the extracted folder run `bash ./tester_france.sh`. On the first run, the installer creates a Python environment, installs the server dependencies, and asks which game user folder to use if it finds more than one.
4. Leave the terminal open. Start BeamNG.drive from Steam and choose **Freeroam → BeamNG.Earth**. The same Linux server works with the native game and with the Windows game under Proton. Use the user folder for the build you actually launch.

For a custom user folder or to choose between native and Proton explicitly, copy the path from BeamNG’s **Options → Other → User folder** and run `bash ./tester_france.sh --user-dir "/absolute/path/to/current"`. The launcher uses that path during the first install too. On a Steam Deck, run it from a terminal in Desktop Mode, then start the game from Steam.

## Mod setup

The tester replaces the installed BeamNG.Earth mod in the selected user folder. The official TecnaGamer launcher switches that installation back to its official build when it runs against the same user folder. Run your platform’s tester launcher again to return to the French test build. If you previously installed the standalone Business Signs mod, turn it off in Mods Manager for these tests.

The tester uses BeamNG’s stock plate fallback. An update removes the old map-specific plate template from its own mod folder. To check the font, restart the game after the update and spawn a fresh stock vehicle.

## Buildings and architecture

- **14 office styles.** The original precast courtyard and ribbon-window business-park offices are joined by timber pavilions, terraced offices, brick conversions, glazed towers, limestone mansard conversions, Art Deco, postwar concrete, and 1960s–70s administration blocks.
- **11 apartment styles.** Look for estate slabs, point towers, interwar brick, reconstruction blocks, staggered blocks, terraces, loggias, timber and zinc, and brick infill. Confirmed street fronts can get real balcony slabs and rails, including tall blocks whose storefronts have no generated door.
- **12 industrial and retail frontages.** Look for warehouses, cold storage, brick depots, parcel buildings, workshop and trade units, garden centres, laboratories, joineries, builders' merchants, and municipal depots. The new models leave loading areas clear of static vehicles.
- **Fit and mapped finishes.** Models reuse mapped footprints, heights, floors, roofs and use. Office styles can follow façade and roof material and colour tags. A mapped construction year helps choose an office or apartment era. More specific massing follows the supplied geometry.
- **Regional homes and historic centres.** Check adapted Paris stone façades and mansards, regional brick and render, shutters, sill and lintel profiles, fitted windows, chimneys, gutters and local roof textures. Alsace half-hip chimneys now sit into the sloped roof.
- **Churches and landmarks.** Check Level 4 masonry, arches, window surrounds and bell details on regional churches. Large mapped landmarks use the existing cathedral, keep, château and manor families.
- **Basilique Notre-Dame de Fourvière.** From the esplanade, check the four towers and the clear approach to the arched entrance. Fly around to the city side to see the rounded apse and check where the base meets the hillside.
- **Civic and industrial façades.** Look for denser rows of windows on hospital façades and a civilian facade at university buildings. Factory and warehouse façades follow mapped building use.
- **Church construction eras.** The regional church profiles use mapped architecture first, then construction dates from OpenStreetMap or IGN where available. Look for Romanesque round arches and Gothic needle, pinnacle, twin-spire and crossing-spire designs. Dijon’s Saint-Bénigne has the documented 93 m central spire and two lower west towers. Notre-Dame has its own lower roofline and central belfry.
- **Historic gates.** Look for the vaulted memorial recess and slate roof at Grenoble's Porte de France and the open passages at Porte Saint-Laurent and Dijon’s Porte Guillaume. Verify that each appears once on its mapped footprint. At Porte de France, follow the road beside the memorial.
- **Close-range detail.** The current level of detail gives older city façades shallow stone balcony projections on eligible frontage. Open-work Paris balcony and extra landmark concept renders are design studies. The new apartment balconies are part of the running build.

## Streets, shopfronts and rural scenery

- **Paris and town centres.** Look for small stock BeamNG trees, awnings, black sidewalk bollards, corner rails, cobbled squares, still-water fountains and café seating. Mapped pedestrian squares can also get a bench and litter bin where the furniture is missing and there is a clear walking aisle. Existing mapped furniture takes priority.
- **Shopfronts.** Check fitted awnings, café tables and chairs, produce and baguette displays. This tester removes generated storefront signs and their streaming work.
- **Paris fixes.** Listen and look for cobbles on Avenue de Ségur. Check that the dome at Hôtel des Invalides is seated on its base and that the Eiffel Tower lighting comes on at night.
- **Town, farm and construction props.** This switch is on by default under BeamNG.Earth’s **World** settings. In towns, look for more wheelie bins, skips and shop displays. Near farm buildings, look for tractors, hay trailers, stacked square bales, covered firewood and milk churns. Toggle the switch at a loaded site and check that permanent signs, walls, bollards and round field bales stay visible.
- **Farmland.** Try the plowed fields in Detail or Terrain mode. Look for 3D furrows up to 16 cm from trough to crest that fade across the headland and at roads. On a cold visit, check that the relief arrives after the field data loads.
- **Tolls and water towers.** Check fitted huts and clearance at toll plazas, roof seams and edges, lighting and payment details. On concrete water towers, look for panel seams, louvres and access details.
- **Alpine gondolas.** Follow the cables from the valley to the upper station in free camera. Look for fixed cabins and pylons aligned to the mapped route. Existing station buildings stay in place, with separate cable entrances where there is room beside them.

## Roads, signs and loading

- **Dijon D700 guides.** Drive both approaches at the Varois-et-Chaignot and Couternon exits. Approach-specific signs now use directional destination fallbacks for the affected connections.
- **Nationwide destination fallback.** Where evidence is available, check motorway and ordinary road route numbers, directional arrows, place names, motorway panels, service destinations and names. Start at the Marck A16 approach and then try a similar route elsewhere in France.
- **Substitute routes and route numbers.** Look for yellow-on-black S numbers on mapped approaches, including A20 Exit 62 at Montauban, A4 Exit 5 east of Paris and A36 Exit 11b near Belfort. The panels use the mapped direction. Check white communal C cartouches and cyan metropolitan M cartouches. French route numbers keep suffixes such as **BIS** and **TER** on motorway and local guides.
- **French rural and motorway details.** Look for campsites, service and toll approaches, route panels, priority signs, emergency phones and shoulder lay-bys, tunnel entrance and exit signs, and local attractions. Their placement depends on available map data.
- **Inferred roadside details.** Mapped and reviewed equipment takes priority over inferred candidates on the same approach. Long motorway tunnels and documented speed-control corridors can receive overhead gantries where the road geometry leaves room. Inferred displays use a documented normal speed when it agrees with the road data. Other displays are dark. Eligible motorway approaches to named river crossings can get a river-name board where the verge has room.
- **Digital message boards.** Look for overhead and pole-mounted boards along French motorways and eligible divided trunk roads, including tunnel and motorway junction approaches. Mapped and documented equipment takes priority. Some inferred boards show a fixed safety message and others are dark.
- **FM 107.7 and bridge details.** Check the plaque changes across motorway concessions. APRR, AREA, ADELAC, ALIAÉ, A’LIÉNOR, ATMB and SFTRF use their local identities. VINCI Autoroutes, Sanef, Atlandes and Normandie Trafic also have their own plaques. The generator matches published reference points to the road manager and adds the brand where 107.7 coverage is documented. Supplement artwork is stylized where roadside photos are unavailable. Mapped signs keep their recorded frequency and captions. Eligible parapets can carry blue bridge plates, and clear approaches to named river crossings can carry black river-name signs. [National motorway management data](https://www.data.gouv.fr/datasets/gestionnaires-du-reseau-routier-national) · [Autoroute Info coverage](https://voyage.aprr.fr/autoroute-info/frequence-1077) · [VINCI Autoroutes coverage](https://radio.vinci-autoroutes.com/page/autoroutes-couvertes) · [Sanef 107.7](https://www.autoroutes.sanef.com/index.php/fr/mon-voyage/radio-sanef-1077) · [Normandie Trafic on the A88](https://a88-alicorne.fr/securite/) · [Radio Atlandes on the A63](https://www.legifrance.gouv.fr/jorf/id/JORFSCTA000046489169)
- **Bend and intersection warnings.** Compare both left and right warning signs. The painted single and double bends use the same pictograms on mapped and generated triangles. Check room around the cross and priority symbols inside the red border.
- **Yield and STOP signs.** Check the French faces at junctions with mapped controls. At Jalinard, look for yield signs and short white blocks on the side-road approaches and an AB2 priority warning on the D31 approach.
- **Rural guardrails.** Check that ordinary open verges are clear. Mapped barriers, bridge rails and eligible steep roadside drops still get protection.
- **Town signs with route plates.** When a cartouche appears above a French town name, check both faces for clear route lettering and look for the main posts to end behind the nameplate.
- **French viaducts.** Check the two horizontal steel rails, regularly spaced braces and low concrete curb on eligible long bridges. At Nantua, drive the westbound deck back toward Chamoise to check the transitions and the middle of the span.
- **Speed reminders.** Check for more frequent **RAPPEL** plates below confirmed speed limits on motorways and selected rural roads. Surveyed positions are used where they match one unique carriageway and its current mapped limit. Drive the posted direction to see the front of the board.
- **Destination distances.** Look for more frequent blue kilometre boards on connected motorways and divided trunk roads. Locations with known destinations are sampled every 20 km, with route distances estimated from the directed road network. Photographed and mapped distance boards take priority.
- **Winter signs.** Look for the blue chain requirement and its crossed-out end sign on the same route. Winter-equipment zones have separate entry and exit boards, with **RAPPEL** along longer approaches. Check the roadside tree clearance around the entry board on the D250. Selected passes get a slippery-road triangle with a **Verglas fréquent** plate. A manual report or drive profile records whether the tile’s sign mesh loaded.
- **Stone walls.** Look for rounded fieldstone on mapped low walls around European villages and on selected cliff-side backroads. Mapped retaining walls can now appear when their material is unspecified. Check room at gates, driveways, bends and junctions.
- **Construction signs.** Look for yellow temporary warnings, folding stands and cones on the approach to mapped worksites. Where the map tags indicate a specific temporary restriction, check the corresponding sign. Toggle the props setting to compare.
- **Rail crossings.** Look for French raised striped barriers, round signal heads, and train-warning plaques at crossings with those devices mapped. SNCF protection records fill equipment gaps where they match a mapped crossing at road level. Rural approaches with room for advance warning can have a triangle followed by three-, two-, and one-stripe markers. Mapped ungated crossings have a locomotive warning and a French crossbuck.
- **School zones and bus lanes.** Look for a children warning triangle with an **ÉCOLE** plaque on local streets and a yellow **PRUDENCE ENFANTS / RALENTISSEZ** panel on faster approaches. Look for the white triangle and **ÉCOLE** pavement marking where the lane has room. **BUS** is painted in designated lanes and on mapped busways.
- **Pedestrian streets.** Look for blue B54 signs and low bollards when entering from a motor road, and crossed-out blue B55 signs when leaving. Check clearance for pedestrians and bicycles, and look for an open entrance where delivery access is mapped.
- **Parking.** Check blue parking signs for accessible, reserved, visitor, disk and paid parking, depending on the restrictions in the map. Look for green-and-blue meters at mapped ticket machines, and for numbered alternating-parking signs and tow-away plates where surveyed.
- **Traffic lights.** Look for curved mast arms on suitable mapped approaches and upright poles with low repeaters on narrower streets. Inferred French signals use uprights with low repeaters too. At Ruffieu, approach the standalone signal at or below 30 km/h and look for it to turn green.
- **Headlight reflection.** At night, approach a speed-limit sign, a town-entry board, and a motorway direction sign. Compare the faces with the headlights off and on.
- **Roundabout approaches.** Check smoother entry and exit pavement, give-way paint, splitter islands, and curved sidewalk returns. Raised curbs and gravel should stay out of the driving lanes at splits.
- **Tile recovery.** Optional detail can fall back while the main geometry loads; background retries are bounded. Revisit the A43 at La Tour-du-Pin where the earlier report showed 40 of 42 road and building tiles loaded. Pay attention to the bridge deck, road surface and whether the count completes.
- **Performance.** Use the same RAM and graphics settings as your earlier runs. Drive a route once to generate tiles, then press `Ctrl+Shift+Y` on a second pass to record 30 seconds of frame times. With **Ground shadows** enabled, compare repeat drives with **Graphics → Smooth ground swaps** off and on. Compare the count of frames over 50 ms. Keep the RAM limit fixed during that comparison, then test **Use available RAM** separately.
- **Scenery fixes.** Check the huts at La Tour-du-Pin, smaller structures around industrial sites, warehouse walls without stock billboards, and the previously overlapping roofs in Paris. Look for warm or neutral lit windows at night and fountains with still water. Office, apartment and industrial façades can follow irregular mapped footprints.

## Places to inspect

Coordinates point to the feature or an approach area. Choose a nearby driving lane for the spawn point.

| Area | Latitude, longitude | What to look for |
| --- | --- | --- |
| Paris Hôtel de Ville | `48.85699, 2.35002` | Historic street walls, a courtyard office and an apartment treatment |
| La Défense | `48.89250, 2.23700` | Ribbon-window offices with pale cladding, stone and bronze, or brick |
| Lyon Cordeliers | `45.76470, 4.83540` | Apartment balcony details in dense city blocks |
| Lyon Pont Alphonse Juin | `45.76332, 4.82955` | Saône water coverage, the quay and both bridge approaches |
| Norges-la-Ville | `47.40866, 5.07665` | Fields and terrain detail should stop at the village; compare the road view and free camera |
| Norges-la-Ville, Rue des Sources | `47.40653, 5.07927` | Use free camera above the road to inspect the crop edge and row ends |
| Norges-la-Ville, east of Rue des Sources | `47.40692, 5.08173` | Drive slowly across the plowed rows to check the 16 cm relief |
| Paris Avenue de Ségur | `48.85028, 2.30851` | Cobbled road surface and tire audio |
| Wisques industrial area | `50.72514, 2.16942` | Workshop and municipal industrial frontages |
| L’Isle-d’Abeau | `45.60001, 5.23453` | Retail halls and commercial frontages |
| Calais industrial area | `50.95278, 1.91576` | Small industrial structures should read as utility buildings. Check warehouse walls for stock billboards. |
| Setques church and A26 toll | `50.71266, 2.16229` / `50.71905, 2.17249` | Stone and window detail, then the toll canopy and booths |
| Combloux | `45.89609, 6.64192` | Alpine church, roof and regional building details |
| Flégère gondola, Les Praz | `45.94177, 6.88528` / `45.96034, 6.88704` | Valley station and upper station. Follow the lift uphill in free camera to load the intervening tiles. |
| Planpraz gondola, Chamonix | `45.92404, 6.86319` / `45.93585, 6.85259` | Valley station and upper station with a steeper climb and shorter pylon intervals |
| Grenoble Porte de France and Porte Saint-Laurent | `45.19360, 5.71943` / `45.19795, 5.73177` | Gate openings, roof shapes and adjacent roads |
| Dijon Porte Guillaume and Notre-Dame | `47.32329, 5.03473` / `47.32266, 5.04157` | Triumphal arch and Gothic church silhouette |
| Dijon Saint-Bénigne | `47.32149, 5.03442` | Central spire and lower west towers |
| Dijon Place Notre-Dame | `47.32264, 5.04107` | Wheel contact on the paved square. If tires appear to sink, a manual `Ctrl+Shift+E` report records the ground and collision heights. |
| Dijon former Église Saint-Jean and Saint-Michel | `47.32033, 5.03619` / `47.32104, 5.04526` | Compare Saint-Jean’s Gothic needle and Saint-Michel’s Renaissance treatment with Notre-Dame. |
| Calais water tower and bakery | `50.9571147, 1.8761574` / `50.9578848, 1.8495759` | Tower surface detail and storefront display |
| Calais café | `50.95158, 1.85380` | Outdoor seating where the frontage has room |
| Vienne countryside | `45.4748620, 4.8118781` | Check for covered firewood beside the farm buildings and toggle the decor setting |
| Leulinghem field | `50.7171765, 2.1869934` | Look east from Rue de Wisques for round bales |
| Calais eastern fields | `50.95742, 1.92249` | Check the newly selected field from a nearby road for year-round round bales |
| Dijon D700 | `47.3445220, 5.1521456` | Start on heading 283°, then drive the opposing approach |
| Dijon N274 | `47.3369, 5.1217` | Check the surveyed 110 km/h sign on the bypass |
| Saint-Martin-du-Mont, Ain, PN36 | `46.105153, 5.296204` | Drive east at about 098° for the gated-crossing triangle, **SIGNAL AUTOMATIQUE** plaque and countdown boards, then check the two-track crossing |
| Les Neyrolles, Rue de la Devy, PN49 | `46.14058, 5.63307` | Check four raised half-barriers and the A7 **SIGNAL AUTOMATIQUE** warning 45 m before the crossing on the southeast approach |
| Les Neyrolles, Route du Poizat, PN50 | `46.14141, 5.63473` | Check two raised half-barriers and the A7 **SIGNAL AUTOMATIQUE** warning 25 m before the crossing on the west approach |
| Pargny-la-Dhuys, D202, PN17 | `48.958333, 3.552918` | Drive south at about 185° for the locomotive triangle and countdown boards, then check the ungated crossing |
| Varois-et-Chaignot, Rue des Écoles | `47.3511554, 5.1303260` | Head southwest at about 239° past Groupe scolaire Henri-Vincenot, then check the opposite approach |
| Lyon, Lycée La Martinière Diderot | `45.7683484, 4.8318699` | Look for the yellow **PRUDENCE ENFANTS / RALENTISSEZ** board when heading southwest at about 219° |
| Lyon, Quai de Bondy | `45.76516, 4.82910` | Check the white **BUS** lettering in the designated lane by the Saône |
| Lyon, Quai de Bondy traffic light | `45.76620, 4.82868` | Check that the upright signal and its low repeater cycle together |
| Lyon, Rue François Vernay | `45.76487, 4.82905` | Follow Quai de Bondy south for about 10 m. Check the B54 when turning west into the street and the B55 when leaving toward the river. |
| Lyon, Quai Romain Rolland traffic light | `45.76476, 4.82923` | Check that both heads on the curved mast cycle together |
| Lyon, Rue Juiverie | `45.76585, 4.82725` | Turn south off Montée Saint-Barthélémy. Check the signed entrance with delivery access. |
| Lyon, Quai Romain Rolland meter | `45.76485, 4.82900` | Look for the green-and-blue meter by the entrance to Rue François Vernay |
| Lyon, Quai Romain Rolland accessible parking | `45.76440, 4.82897` | Check the blue wheelchair parking sign |
| Lyon, Bellecour garage | `45.75790, 4.83061` | Check the blue paid-parking sign at the entrance |
| Paris, Rue de l’Amiral Roussin | `48.84465, 2.29936` | Check the meter by the mapped paid curb bays |
| Paris, Quai de la Rapée | `48.83897, 2.37622` | Head 232° for a curved mast. Head 032° from `48.83888, 2.37590` for an upright with a low repeater. |
| Knutange, Rue des Alliés | `49.33599, 6.04640` | Head 300° for the alternating-parking disc |
| Saint-Étienne, tow-away sign | `45.42310, 4.39109` | Head 347° for the no-stopping disc with a tow-away plate |
| Villennes-sur-Seine, Rue de Poissy | `48.93464, 2.00002` | Head 320° for the crossed-out speed limit |
| Ruffieu, D31 Grande Rue | `45.99340, 5.66375` | Drive north at about 354°. Look for **VITESSE RESPECTÉE = FEU VERT**, then check the signal by `45.99400, 5.66364` at 30 km/h. |
| Marck A16 | `50.9346909, 1.9852743` | Heading 279° for destination fallback boards |
| La Roche-de-Rame N94 | `44.7570493, 6.5738761` | Rural directions, campsite signs and local destinations |
| A47 eastbound | `45.4871530, 4.5047807` | Start at heading 051° and drive about 180 m to the 110 km/h **RAPPEL** board |
| A26 toward Arras | `50.66817, 2.25338` | Head southeast at about 151° for the distance board headed by Arras and Lille |
| N165 toward Quimper | `48.19493, -4.04484` | Head south at about 185° for the Quimper 25 km board |
| A40 toward Nantua | `46.07429, 5.31111` | Head east-southeast at about 112° for the Annecy and Oyonnax distance board |
| A40 toward A404 and exit 8 | `46.12855, 5.55572` | Head west at about 284° for the Paris, Strasbourg and Lyon advance gantry. Eastbound, check the 8 km Sylans advance and the Milan, Genève and Annecy distance board. |
| A40, Route de Brénod D31 | `46.12768, 5.55953` | Drive east for the Dinoplagne **empreintes** board before the overpass and the striped **4,4 m** clearance gantry after it |
| A40, west approach to Chamoise | `46.12892, 5.55299` | Drive east for straight two-lane digital gantries. The second has a dark message panel to the right of the lane heads. |
| A40 Chamoise–Nantua viaduct | `46.14123, 5.61330` | Drive east out of the tunnel for the two steel rails along each deck edge, then return west to check the grade through the middle of the span |
| A40 Nantua viaduct speed gantry | `46.14147, 5.62571` | Drive east for the curved portal with two illuminated **110** faces. The lane displays show a fixed reference state. |
| A40 westbound Chamoise approach | `46.14166, 5.62664` | Head west across the viaduct for dark curved gantries on the approach to the tunnel |
| A40 westbound Chamoise portal | `46.14195, 5.61493` | Look for a dark message cabinet sharing the curved lane-control frame |
| A630 toward the A62, Bordeaux | `44.77847, -0.56769` | Look for a pole-mounted digital board on the approach to the motorway branch |
| A63 near Cestas | `44.74005, -0.71168` | Look for the roadside digital board reading **RESTEZ VIGILANTS** |
| A89 near PR 98 | `45.10913, 0.50483` | Look for FM 107.7 with the VINCI Autoroutes plaque on the shoulder |
| A6 northbound near Taponas | `46.10885, 4.75911` | Look for the three-register exit 29 guide, with green and white destination panels below the 20 km header |
| A6 northbound at l’Ardière | `46.11134, 4.76092` | Look for the black river-name sign before the crossing, the blue PI 411.1 plaque on the bridge, then the FM 107.7 and A6 411 boards near `46.11258, 4.76160` |
| A6 toward Paris, PR 379 | `46.38354, 4.84935` | Look for an inferred FM 107.7 board with a white APRR plaque on the right shoulder |
| A63 southbound toward Bayonne | `44.74773, -0.69920` | Look for a dark two-lane gantry on the regulated stretch south of Bordeaux |
| A22 toward Lille | `50.75752, 3.15118` | Head southwest for the first of four gantries placed from the documented motorway reference points. Look for two **110** faces at this station. |
| A25 toward Lille | `50.71062, 2.77671` | Look for two **130** faces above the Lille-bound lanes, with the supports outside the pavement |
| A10, La Loire at Tours | `47.40374, 0.71329` | Look for the black river-name board on the approach to the crossing |
| D1084, L’Ain near Chazey-sur-Ain | `45.90720, 5.23615` | Look for the black river-name board and for a blue **PONT** plaque near `45.90709, 5.23484` |
| A40 Sylans exit 9 eastbound | `46.15042, 5.64052` | Head northeast for the 500 m Saint-Germain-de-Joux and Aire du Lac guide |
| A40 Sylans exit 9 westbound | `46.15986, 5.65123` | Head southwest for the 150 m Nantua and Aire des Neyrolles guide, then the decision gantry |
| Route du Val-Fleury westbound | `45.5228189, 4.4992638` | Start at heading 246° and follow the bend to the 80 km/h **RAPPEL** board |
| D31 at Jalinard | `46.05703, 5.65827` | Drive southeast past the side-road junctions at `46.05669, 5.65894` and `46.05642, 5.65947`. Check the yield signs, dashed lines and open D31 verges. |
| Steep shoulder south of Jalinard | `46.05356, 5.66617` | Check the short barrier on the drop side and the open shoulder opposite. The fallback uses steel if fieldstone is disabled. |
| Trémouille D22, Route de l’Artense | `45.4050024, 2.6814711` | Four short fieldstone walls beside the roundabout |
| Gavrelle D33, Rue de Rœux | `50.3286460, 2.8861118` | Low fieldstone walls along the village road |
| Bourgoin-Jallieu, Montée de la Croix Blanche | `45.6015849, 5.2284865` | Retaining wall alongside the road, with the pavement clear |
| Saint-Alban-de-Roche, Montée de la Croix Blanche | `45.60077, 5.22766` | The short inferred fence panel is gone |
| Saint-Alban-de-Roche, mapped driveway | `45.60067, 5.22753` | Look for the paved entrance on the opposite side of the road, southwest of the old panel |
| Aubervilliers, Square du Docteur Pesqué | `48.9144705, 2.3810574` | Approach north-northeast on heading 019° for the Métro construction warning |
| Paris, Hôpital Lariboisière | `48.8837264, 2.3527847` | Approach east on heading 083° for the hospital worksite warning |
| Route de La Planta, Les Sept Laux | `45.2674414, 5.9543443` | Drive southwest to a new colliding fieldstone parapet on the downhill shoulder |
| Moulin d’Épuyer, D236 | `46.23015, 6.53233` | Start heading 152° and follow the bend southeast. The blue chain sign faces this approach from the right shoulder near `46.22993, 6.53248`. Check that the house beside the bend clears the road. |
| Col de Bussang, N66 | `47.8724859, 6.8351238` / `47.8815681, 6.9497785` | Eastbound chain start with **Verglas fréquent**, then the crossed-out chain sign at the end of the section |
| D250, Route des 7 Laux | `45.2704227, 5.9515182` / `45.2701939, 5.9569565` / `45.2705471, 5.9511422` | Drive east for the winter-zone entry and **RAPPEL**. Return west for **FIN DE ZONE**. |
| Col de la Ramaz south approach | `46.15661, 6.58032` | Frequent-ice warning when driving north-northeast |
| Calais Rue du N | `50.9651136, 1.8742820` | Heading 020° for sidewalk sweep and splitter clearance |
| Hénoville roundabout | `50.5235535, 1.9622180` | Westbound approach, walkway ends, paint and gravel clearance |
| La Tour-du-Pin A43 | `45.56163, 5.42990` | Reload the reported 99% tile area and inspect the crossing |
| Countryside west of Setques | `50.709805, 2.144298` | Repeat the earlier rural stutter run |
| Paris streaming test | `48.855938, 2.325584` | Repeat the earlier dense-city stutter run |
| Lyon, Notre-Dame de Fourvière | `45.76239, 4.82180` | Face east from the esplanade, then circle the basilica in free camera |
| Lyon, Hôpital de Fourvière | `45.76279, 4.81752` | Check for more windows along the hospital wing |
| Lyon, Cafétéria Horizon | `45.76320, 4.82229` | Check the university cafeteria above Montée Nicolas de Lange |
| Lyon, ECAM Bonnetain building | `45.76546, 4.82450` | Check the classroom building’s façade |
| Lyon, Roman theatre | `45.75953, 4.82159` | Face northwest. Check that the two tall white blocks are gone from the garden by the paths. |
| Arques-la-Bataille, D154 | `49.89107, 1.11795` | Check the route cartouche from both sides and the tips of both support posts |
| Arques-la-Bataille, Notre-Dame-de-l’Assomption | `49.88218, 1.12820` | Look for the low slate nave, taller chancel and detailed bell tower |
| Arques-la-Bataille, château | `49.87748, 1.12681` | Circle the castle in free camera to check the curtain walls, open courts and hillside grade |
| Paris, Pitié-Salpêtrière | `48.83680, 2.36442` | Check the Antonin Gosset hospital building for a civilian façade |
| Dijon, Place des Cordeliers | `47.31900, 5.04038` | Look for a bench and litter bin near the edge of the pedestrian square |
| Dijon, Place des Ducs de Bourgogne | `47.32209, 5.04224` | Check that the mapped bench and litter bin have no generated duplicates |
| A89 Violay | `45.8642208, 4.3782243` | Head 246° for the inferred dark approach gantry and tunnel signs |
| A26 Thérouanne | `50.6691201, 2.2528845` | Heading 331° for the roadside SOS installation |

For a bug report, note coordinates, heading, whether the area was already cached, and what happened when driving the opposite approach or revisiting the tile. A screenshot and the matching server-log timestamp help identify the affected tile. Saved performance reports are in `beamngEarth/reports/` inside the active BeamNG user folder.

## Cliffs and riverbanks

Start with Natural Cliffs and Road Cuts on, Normal detail, bundled textures and water enabled. Wait for the terrain, walls, rock and collision to finish streaming. Drive along a cut at road height, cross the tile edge, then return from the other direction. Repeat in full light and shade. Compare from above after a restart. Record the coordinates, heading, load state, options and build with any failure.

- Check for sharp rectangular banks, grid teeth, seams across a rock face and holes above walls. Existing shelves, drainage gaps and grass on fill should survive. Inspect both sides of divided highways. Test the lane, shoulder and wall below a supported toe for invisible collision.
- Follow a bend on a sloping river past a bridge or island. Inspect both banks and check that the water remains within the channel. Verify the dry bank can be driven where appropriate. Check nearby vegetation, fields, signs, barriers, lane paint and toll equipment.
- Repeat with only one cliff option at a time and then both off. Restart the world server after changing options. A riverbank correction can remain with cliffs off. No full cache purge is needed.

## Infrastructure and scenery V4

Follow the [V4 checks](FRANCE_V4.md). Start the server in the extracted tester folder using `tester_france.bat`. Keep the cliff defaults and let the new plans rebuild. Drive both directions before and after a reload. Note the position, heading, sign role and any collision at a rail end, underpass, narrow bridge or toll island. Check the result after travelling away and returning. Compare fields with each vegetation setting and test the abandoned railway switch with a world server restart.

# French Scenery test checklist

This development build runs on BeamNG.Earth **1.10.1-beta**. It includes the changes made since the public French Scenery 1.0.2 release.

## Launch on Windows

1. Close BeamNG.drive and any BeamNG.Earth launcher or server.
2. Extract the test branch ZIP into a new folder. Open the folder containing `tester_france.bat`. On a fresh setup, install Python 3.10 or later and add it to PATH if the launcher prompts for it.
3. Run `tester_france.bat` and follow the prompts. Select your active BeamNG.drive user folder if asked.
4. Leave the server window open. Start BeamNG.drive and choose **Freeroam → BeamNG.Earth**.

The tester replaces the installed BeamNG.Earth mod in the selected user folder. The official TecnaGamer launcher switches that installation back to its official build when it runs against the same user folder. Run `tester_france.bat` again to return to the French test build. Disable the standalone Business Signs mod in Mods Manager if you have it installed, since this build includes the French edition.

## Buildings and architecture

- **14 office styles.** The original precast courtyard and ribbon-window business-park offices are joined by timber pavilions, terraced offices, brick conversions, glazed towers, limestone mansard conversions, Art Deco, postwar concrete, and 1960s–70s administration blocks.
- **11 apartment styles.** Look for estate slabs, point towers, interwar brick, reconstruction blocks, staggered blocks, terraces, loggias, timber and zinc, and brick infill. Confirmed street fronts can get real balcony slabs and rails, including tall blocks whose storefronts have no generated door.
- **12 industrial and retail frontages.** Look for warehouses, cold storage, brick depots, parcel buildings, workshop and trade units, garden centres, laboratories, joineries, builders' merchants, and municipal depots. The new models leave loading areas clear of static vehicles.
- **Fit and mapped finishes.** Models reuse mapped footprints, heights, floors, roofs and use. Office styles can follow façade and roof material and colour tags. A mapped construction year helps choose an office or apartment era. More specific massing follows the supplied geometry.
- **Regional homes and historic centres.** Check adapted Paris stone façades and mansards, regional brick and render, shutters, sill and lintel profiles, fitted windows, chimneys, gutters and local roof textures. Alsace half-hip chimneys now sit into the sloped roof.
- **Churches and landmarks.** Check Level 4 masonry, arches, window surrounds and bell details on regional churches. Large mapped landmarks use the existing cathedral, keep, château and manor families.
- **Church construction eras.** The regional church profiles use mapped architecture first, then construction dates from OpenStreetMap or IGN where available. Look for Romanesque round arches and Gothic needle, pinnacle and twin-spire designs on compatible footprints. Where the date is unclear, use the regional style as the comparison.
- **Historic gates.** Look for the vaulted memorial recess and slate roof at Grenoble's Porte de France and the open passages at Porte Saint-Laurent and Dijon’s Porte Guillaume. Verify that each appears once on its mapped footprint. At Porte de France, follow the road beside the memorial.
- **Close-range detail.** The current level of detail gives older city façades shallow stone balcony projections on eligible frontage. Open-work Paris balcony and extra landmark concept renders are design studies. The new apartment balconies are part of the running build.

## Streets, storefronts and rural scenery

- **Paris and town centres.** Look for small stock BeamNG trees, awnings, black sidewalk bollards, corner rails, cobbled squares, fountain variants, cafés and animated green pharmacy crosses. Furniture needs a suitable mapped location and clear space away from road lanes and ramps.
- **Shopfronts and business signs.** Check fitted awnings, café tables and chairs where there is room, produce and baguette displays, readable signs and optional town names. Turn on **French storefront signs** under **BeamNG.Earth Settings → World** to test business lettering, sign-mounted awnings and pharmacy crosses. The setting defaults to off for performance testing.
- **Rural props and details.** Look for tractors and trailers near barns, firewood, milk churns, dumpsters, bottle banks, C6 bus-stop signs, cycle racks, and round bales that remain in selected fields year-round. The Level 4 pass adds finish and wear detail to these assets.
- **Tolls and water towers.** Check fitted huts and clearance at toll plazas, roof seams and edges, lighting and payment details. On concrete water towers, look for panel seams, louvres and access details.

## Roads, signs and loading

- **Dijon D700 guides.** Drive both approaches at the Varois-et-Chaignot and Couternon exits. Approach-specific signs now use directional destination fallbacks for the affected connections.
- **Nationwide destination fallback.** Where evidence is available, check motorway and ordinary road route numbers, directional arrows, place names, motorway panels, service destinations and names. Start at the Marck A16 approach and then try a similar route elsewhere in France.
- **French rural and motorway details.** Look for campsites, service and toll approaches, route panels, priority signs, emergency phones and shoulder lay-bys, tunnel entrance and exit signs, and local attractions. Their placement depends on available map data.
- **Roundabout approaches.** Check smoother entry and exit pavement, give-way paint, splitter islands, and curved sidewalk returns. Raised curbs and gravel should stay out of the driving lanes at splits.
- **Tile recovery.** Optional detail can fall back while the main geometry loads; background retries are bounded. Revisit the A43 at La Tour-du-Pin where the earlier report showed 40 of 42 road and building tiles loaded. Pay attention to the bridge deck, road surface and whether the count completes.
- **Performance.** This build reduces repeated work in distant tiles, vegetation, road sign data, parking and terrain photos. Use the same RAM limit as your earlier runs and leave **Closed 3D models** and **French storefront signs** off for the first comparison. Drive the route once to generate tiles, then press `Ctrl+Shift+Y` on a second pass to record 30 seconds of frame times, terrain loading, regrading and photo updates. For a separate comparison, repeat the same stretch with storefront signs enabled. Test **Use available RAM** under **Max RAM for BeamNG.Earth** on its own pass so the RAM setting is the only change.
- **Scenery fixes.** Check the huts at La Tour-du-Pin, smaller structures around industrial sites, warehouse walls without stock billboards, and the previously overlapping roofs in Paris. Look for warm or neutral lit windows at night and fountains with still water. Office, apartment and industrial façades can follow irregular mapped footprints.

## Places to inspect

Coordinates point to the feature or an approach area. Choose a nearby driving lane for the spawn point.

| Area | Latitude, longitude | What to look for |
| --- | --- | --- |
| Paris Hôtel de Ville | `48.85699, 2.35002` | Historic street walls, a courtyard office and an apartment treatment |
| La Défense | `48.89250, 2.23700` | Ribbon-window offices with pale cladding, stone and bronze, or brick |
| Lyon Cordeliers | `45.76470, 4.83540` | Apartment balcony details in dense city blocks |
| Wisques industrial area | `50.72514, 2.16942` | Workshop and municipal industrial frontages |
| L’Isle-d’Abeau | `45.60001, 5.23453` | Retail halls and commercial frontages |
| Calais industrial area | `50.95278, 1.91576` | Small industrial structures should read as utility buildings. Check warehouse walls for stock billboards. |
| Setques church and A26 toll | `50.71266, 2.16229` / `50.71905, 2.17249` | Stone and window detail, then the toll canopy and booths |
| Combloux | `45.89609, 6.64192` | Alpine church, roof and regional building details |
| Grenoble Porte de France and Porte Saint-Laurent | `45.19360, 5.71943` / `45.19795, 5.73177` | Gate openings, roof shapes and adjacent roads |
| Dijon Porte Guillaume and Notre-Dame | `47.32329, 5.03473` / `47.32266, 5.04157` | Triumphal arch and Gothic church silhouette |
| Dijon former Église Saint-Jean and Saint-Michel | `47.32033, 5.03619` / `47.32104, 5.04526` | Compare Saint-Jean’s Gothic needle and Saint-Michel’s Renaissance treatment with Notre-Dame. |
| Calais water tower and bakery | `50.9571147, 1.8761574` / `50.9578848, 1.8495759` | Tower surface detail and storefront display |
| Calais café | `50.95158, 1.85380` | Outdoor seating where the frontage has room. Enable French storefront signs to check the lettering. |
| Leulinghem field | `50.7171765, 2.1869934` | Look east from Rue de Wisques for round bales |
| Dijon D700 | `47.3445220, 5.1521456` | Start on heading 283°, then drive the opposing approach |
| Marck A16 | `50.9346909, 1.9852743` | Heading 279° for destination fallback boards |
| La Roche-de-Rame N94 | `44.7570493, 6.5738761` | Rural directions, campsite signs and local destinations |
| Calais Rue du N | `50.9651136, 1.8742820` | Heading 020° for sidewalk sweep and splitter clearance |
| Hénoville roundabout | `50.5235535, 1.9622180` | Westbound approach, walkway ends, paint and gravel clearance |
| La Tour-du-Pin A43 | `45.56163, 5.42990` | Reload the reported 99% tile area and inspect the crossing |
| Countryside west of Setques | `50.709805, 2.144298` | Repeat the earlier rural stutter run |
| Paris streaming test | `48.855938, 2.325584` | Repeat the earlier dense-city stutter run |
| A89 Violay | `45.8642208, 4.3782243` | Heading 246° for tunnel signs |
| A26 Thérouanne | `50.6691201, 2.2528845` | Heading 331° for the roadside SOS installation |

For a bug report, note coordinates, heading, whether the area was already cached, and what happened when driving the opposite approach or revisiting the tile. A screenshot and the matching server-log timestamp help identify the affected tile. Saved performance reports are in `beamngEarth/reports/` inside the active BeamNG user folder.

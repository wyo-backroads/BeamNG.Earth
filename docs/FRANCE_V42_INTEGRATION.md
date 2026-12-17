# France V4.2 on BeamNG.Earth 1.11.4-beta

This is the pre-driving integration record for `integration/france-v42-1.11.4-beta`. The release ZIP identifies its exact revision in `server/france_revision.txt`. In a checkout use `git rev-parse HEAD`. Match the first 12 characters with the France console line before comparing runs.

## Start a drive

1. Close BeamNG.drive, BeamMP and older world servers. Keep the old tester folder. Extract the **complete French tester artifact** to a fresh folder. The GitHub source download lacks the matching French native build. Use 64-bit Python 3.12 on Windows. The server supports Python 3.10 and later.
2. Run **`tester_france.bat`**. Grant the installer access to the intended BeamNG.drive tester user folder. It creates a local virtual environment, installs or updates dependencies and refreshes the unpacked `beamng_earth` mod there. A first installation can take several minutes. Close any older standalone French sign mod and move any packed duplicate of BeamNG.Earth outside the mods folder. After a game update, enable mods in BeamNG's Mod Manager if the game disabled them.
3. Keep this window open. Check for V4.2, upstream `d23d73bdd880`, native 702, quality, revamped 1.11.4-beta (surface) roads, signs, barriers, houses, Dense, High cliffs, 1 m detail ground and horizon. The console reports the actual worker and memory choices. The game starts automatically after the server is ready, using Vulkan. Select **Freeroam → BeamNG.Earth**. Let the first neighborhood finish streaming before moving.
4. Check the Graphics page and the France session lines in `beamng.log` after connection. The server records its resolved settings in `%LOCALAPPDATA%\beamng-earth\logs\server.log`, including cache formats, CPU sets, experimental features, manual controls and override names. A server hello establishes the request to the client. Only the game can verify the final scene and GPU state.

The profile is per session. It does not edit the player's saved quality preset, consent or global graphics preferences. The unpacked mod in the chosen game user folder **is replaced**. A dedicated tester user folder keeps a separate everyday installation intact. To switch back, close both processes and run the previous matching tester from its original folder to reinstall that copy. Do not mix the two servers or copy DLLs between them.

## Provenance and recovery

| Source | Revision |
|---|---|
| Original local tester | `010e999228c4cf45d6d3f3c4bf03a2d24344aba3` |
| Latest French tester with Dense launcher repair, first parent | `22c742b82bb25d6c20ffae3e32f2e1f51a683ea8` |
| Previous common base, 1.11.2-beta | `cb22915ef237ed6ceb5f94e47cea4b3830f0347e` |
| Intermediate 1.11.3-beta | `56840f1e450025c9fa4d47f47aeba1168cdde2ca` |
| [Official 1.11.4-beta](https://github.com/TecnaGamer/BeamNG.Earth/releases/tag/v1.11.4-beta), second parent | `d23d73bdd88000233db866382c1bde7c55e2e3c4` |

The initial inspection found zero staged, unstaged or untracked development files. The local virtual environment and build caches remained in place. The remote included a newer Dense default. Both histories remain reachable. Local checkpoint branches are `checkpoint/france-v42-local-010e9992` and `checkpoint/france-v42-22c742b8`. The independent source archive was integrity tested. To recover an independent source checkout, use `git worktree add --detach ../france-before 22c742b82bb25d6c20ffae3e32f2e1f51a683ea8` and follow that revision's native build procedure. The original tester branch is unaffected by the integration branch.

The upstream tag, release version and GitHub commit were checked against the official remote. The history from the common base covers 817 upstream commits including merges across both releases. The audit compared 452 changed upstream paths with 1,394 French paths, including 133 common paths and 70 Git conflicts. The comparison includes automatic merges, configuration, generated tables, material indices, cache formats and the native interface. No geographic exception was introduced to satisfy a regression fixture.

## Integration decisions

| System | Previous France implementation | Upstream change | Final implementation | Reason | Test status |
|---|---|---|---|---|---|
| Road topology and paint | Lane inference, motorway widths, auxiliary lanes, ramp lines and French markings | Junction cuts, partial-cell recovery, width and taper invalidation, preview ramp merge | French enrichment runs on the recovered road layer. The revamped pipeline owns final deck and lane meshes | Avoid stale or simultaneous owners | 45 road builds compared, 29 generic driving sites |
| Revamped roads | Fitted French approaches and protective barriers | Surface rewrite, mapped footprints, cross sections and new deck ownership | Full upstream road preview enabled by default. Adapt French paint and rail placement to the new surfaces | Use the requested road rewrite and retain the French protection and navigation systems | Original pipeline remains available with `--classic-roads` |
| Tunnels, bridges and paths | Curved tunnels, portals, clearance, pillars, engineered abutments and smoothed approaches | Deck-aware portal heights, missing-neighbor recovery, short footbridges | Use corrected deck inputs and road-only elevation solve. Keep French fitted paths and structural exclusions | Avoid asymmetric heights or lost supports | Grading, tunnel, path, approach and deck tests |
| Terrain and cliffs | V4.2 cuts, river edges, rock skin, contact meshes, far cliffs, French farm textures | Origin-shift replacement, failed imports, near detail regeneration and imagery recovery | Keep the French meshes and bank rules in the repaired lifecycle. Release retired assets and retain the last valid ground during swaps | Prevent missing strips and stale handles | Cliff tests and offline Lua swaps. GPU checks pending |
| Regional terrain | Crop, wet and lavender layers 20–22 | NZ bush originally at 20 | NZ bush uses 23 with consistent server and client indices. Previous layer prefixes remain valid | Avoid two meanings for index 20 | Layer, mask and geography fixtures |
| Vegetation | Dense, regional, mapped and planted trees, shrubs, distant forests, crop rows and grass | Revised regional catalog, young-tree collision, width-aware cache and faster updates | Resolve groups by name, preserve French palettes and keep NZ species local. Clear surplus forest handles on shorter and empty resends | Preserve output across changed indices and reloads | 24 sites in 13 regions, 104 tiles, 42 foreign controls |
| Gardens and buildings | Mapped boundaries, gates, property yards, houses, churches, industrial skins, water towers and landmark exclusions | Regional roof and wall materials, earlier model scan, NZ building form | Retain French regional and special building dispatch in the shared scan. NZ one-storey and industrial rules remain geographically gated | One owner per footprint | 400 mesh cases, 84-building sample, four Margny groups |
| Service sites | Toll stations, fuel stations, EV, truck stops, plazas, parking and picnic props | Retry incomplete source cells for amenities | Share reads and completion flags with French site ownership and special-building suppressions | Avoid missing or double structures | 53 toll windows, six N1029 variants and service fixtures |
| French guidance | Destinations, control cities, exits, diagrams, final and advance boards, distance confirmation, gantries and supports | Shared sign context and speed recovery near decks and tunnels | Keep French placement, spacing and inference. Supply recovered widths and node tags to those generators and suppress generic French duplicates | Preserve meaning, sight lines and counts | 180 guidance windows and 13 motorway approaches |
| Regulation and navigation | Regulatory plates, prohibitions, roundabouts, service, toll, rail, roadside and SOS systems | Width context, French road service validation and new atlas handling | Bounded temporary and clean context caches, versioned road access, existing French sign assets and single pole ownership | Late cells must not cause permanent omissions | Recovery tests, mixed-country candidates and atlas pixel checks |
| Barriers | Median, shoulder, mountain, ramp and bridge profiles, terminals, transitions and J11 fallback | Changed road surfaces, deck edges and late rebuilds | Feed authoritative draped lines, width and corrected decks into the existing layout. Hold complete live geometry during provisional retries | Avoid measuring against stale or missing decks | 83 comparison windows, including 50 independent samples |
| Lighting | Geographic lamp placement and French models | Live brightness, glow and beam controls | Shared lamp pool and per-session controls on existing placements | Bound dense junction cost and preserve dark rural roads | Stubbed light tests, visual check pending |
| Scheduling and memory | France streaming queues and RAM controls | CPU lending, decoded map retention, low-memory queueing, distant sorting, pool accounting and cache trimming | Combine worker budgets, immutable map generations, memory watchdog and upstream client scheduling | Protect foreground simulation while catching up | Startup, cache and scheduler checks |
| Launcher | Python bootstrap, comparison wrappers and Dense default | Localized launcher, updated install lifecycle and download checks | Local Python source, locked session settings, server-first game start and matching user path. Disable automatic replacement in this tester | A saved setting or old process must not load a different build | Windows command stubs, Python tests and live local server handshake |

The earlier reusable joined-map cache now uses the upstream generation-aware join lifecycle. Placeholders expire and complete geometry is retained until its replacement is ready. The former global French slope default, retaining-face concentration test and parking-aisle tunnel rule are restricted to French use. The original generic road fixture and the French slope fixture have separate assertions. The German font atlas is checked by reconstructing its original packing and comparing original glyphs alongside the added French font.

## Quality profile

| Control | Effective target and scope |
|---|---|
| Launch and diagnostics | Local `.venv`, local game mod, European pole profile, server first, Vulkan. World-server and standalone update offers disabled. No BeamMP, development overlay, job trace or profiling requested. |
| Ground | Generated ground, 1 m grid, detail rendering, 2048 px imagery, high terrain detail at 1.3×, shadows, horizon, smooth terrain swaps and limited texture uploads. Mesh mode remains available for comparison. |
| Cliffs | Dynamic natural faces, cliff walls, road cuts, riverbank integration and High detail. Bundled textures avoid extra 4K allocations. The installer can use eligible stock game assets locally. |
| French roads | French road and EU detail flags, full markings, mapped lane priority, local fallback widths, bridge and tunnel handling, rail visibility, geographic poles, toll, SOS and barriers. Global drop rails are off. French mountain protection remains on. |
| Signage | Road, highway and direction signs on. French guidance, regulation, navigation, rail crossings, service and supplementary signs come from the integrated generator. Generic town boards are disabled. No separate legacy sign pack is required. |
| Buildings and amenities | French houses and inference, 3DMR, landmark ownership, commercial sites, fuel, town, farm, construction, industrial details, airports and sea enabled. Buildings and object distance/detail at 1.5×. |
| Vegetation | V4.2 overhaul, Dense, mapped trees and rows, near and far trees, high density, gardens, boundaries, crop and roadside scenery. Dense permits 9,000 singles, keeping normal tree and prop distance. High ground cover with grass and small rocks. |
| Lights | Normal 128-light pool, 85% brightness, 75% glow and 100% beam width. Optional distant traffic light effects off to contain night cost. |
| Worker policy | Automatic core count and class, low server priority, borrowing enabled when falling behind, automatic memory budget. The log reports actual allocations and any hand controls. |
| Other choices | Unrelated choices including traffic, weather and consent remain under the user's settings. Existing version migrations still apply. |
| Revamped roads enabled | Merged ramp geometry, road sheets, cross sections, mapped areas, speed tapers, fast deck ends, deck speed curves and ground matching, fast-road gaps, graded slopes, tunnel overpasses, foot clearances, rail lifecycle, rail fit, natural seams and raceway grading and props. French dynamic cut talus takes precedence over the second slope boulder pass. Soil skirts remain. |
| Experiments withheld | Surface overlay and second sidewalks are excluded to avoid overlapping owners. Extra flares, priority stops, alternate grade guard and follow, bumps, rough dirt and wear strips, alternate tunnel lids, subsea and AI tunnel changes lack combined French clearance or placement evidence. Stale generation reuse is off. |

The graphics settings start from Ultra, with bounded draw distances and uploads for an 8 GB card. A simulated single-class CPU with 16 cores and 32 threads assigns four physical cores to the world server initially. The 64 GiB budget calculation produces a 24 GiB automatic ceiling, up to 512 decoded DEM tiles and a 384 MiB map cache per eligible process, subject to dynamic limits. These are sizing calculations. The launcher uses the actual OS topology and available RAM. No RTX or Ryzen model check changes the general application. The engine's resolution and global graphics settings remain untouched.

### Comparisons

The default and `--preview-roads` both run the new roads. Use `tester_france.bat --classic-roads` for a V4.2 road comparison, `--saved` to omit the quality overlay while retaining the French launcher and `--server-only` for a manual game start. Use one mode at a time. The seven vegetation comparison wrappers remain available. `BNGE_FRANCE_GFX=dx11` selects the alternate renderer for a session. The profile takes precedence over stale saved generation values. A comparison wrapper takes precedence over old vegetation environment values in the developer overlay. Live graphics changes remain testable. Restart to compare fixed generation settings. See [V4.2 controls](FRANCE_V42.md).

### Cache migration

Keep the download cache. The first drive may rebuild road plans, grades, signs, vegetation, building and barrier meshes, terrain materials and structure-dependent products. Plans 117, facts 36, the regional slope suffix, block reader 3, vegetation cell version 36 and source-specific identities prevent incompatible reuse. The ordinary and preview plans have separate identities. Cached map layers, imagery and DEM downloads stay available subject to their normal validity rules.

Transportation archive c2 distinguishes V4.2 pedestrian-access data. A compatible existing c1 or roads.10 file can still supply geometry. With missing grants the online reader refreshes affected French pedestrian cells. In explicit offline mode, missing access information marks the dependent sign output provisional and does not repeatedly regrade a usable road. The official compact input pack `4bfd5eeae3886d66` lacks France's land.2 data. It is rejected in favor of normal sources pending a compatible external rebuild.

## What the road preview does

The word *preview* is the upstream release label. This is a live road generator. It changes how pavement is built through merges and junctions, how quickly the width changes at speed, which part of a structure counts as a deck and how approaches meet sloping terrain. It also changes the footprint used to place posts. It is enabled on every normal launch. One owner supplies each span of top surface. If a replacement top clips away completely, the underlying road remains.

French lane counts, destination inference, guide layout, exit logic, gantries and sign support grouping still run. French paint now follows the new surface triangles. The original median and shoulder systems use the adjusted axis, width and available reserve. The fitted railing on French bridge strips samples clearance at intervals up to 1 m, including inside long edges. Rail openings can therefore end between the sparse new vertices. An obstructed edge still has to stay clear. Low mapped underpasses can use a concrete box if the arch would intrude, subject to the original height and crossing checks. The new client keeps the exact deck through swaps and prevents the distant copy from showing through.

### Barrier replay

These are generator measurements. The source set contains 83 windows, including 50 independent samples. Three tile IDs repeat. The table counts each tile once. The middle column isolates the effects of activating the rewrite before adapting the French generators.

| 80 distinct tiles | Previous V4.2 | Initial preview | Combined |
|---|---:|---:|---:|
| Physical modules | 18,806 | 18,800 | 18,854 |
| Mapped modules | 422 | 422 | 422 |
| Inferred median modules | 5,074 | 5,063 | 5,117 |
| Outer modules | 13,310 | 13,315 | 13,315 |
| J11 rows | 30 | 30 | 30 |
| Parapet runs | 58 | 57 | 58 |
| Parapet length in m | 2,011.957 | 1,824.608 | 1,921.958 |
| Tunnel floor chunks | 2 | 0 | 2 |
| Median protection in directed m | 24,615.647 | 24,726.045 | 24,903.043 |
| Unresolved median intervals in directed m | 6,345.445 | 6,225.406 | 6,053.299 |
| Unresolved nominal outer intervals in directed m | 11,823.077 | 12,179.779 | 12,165.087 |
| Projected joins over 5 mm | 71 | 72 | 72 |
| Duplicate pivots at millimetre precision | 0 | 0 | 0 |
| Nonterminal outer steel pivots over 15 cm from ground | 0 | 0 | 0 |
| Marking chunks | 7,668 | 7,796 | 7,956 |

Opposing approaches can share the same barrier. Directed metres count those approaches separately and include intentional openings. A nominal probe can miss a real rail moved outward by the taper. At ten suspect windows the same probe measured from the new pavement edge showed 2,509.811 → 2,541.396 m unresolved. There is a **31.585 m increase** on that subset. The A8/A52 nominal loss of 141.159 m disappeared under that measurement. Real residuals remain at A620/A624 and A10 Le Petit Étang. Parapets end sooner where mapped spans are shorter. The implementation leaves space for ground-road crossings instead of projecting rails over them. Noailles K34 recovered to 161.1 m of deck rails from an initial 145.6 m, previously 155.1 m. At A39/A391 the adaptive median fit recovered 140 median modules compared with 86 on the raw preview and 112 before.

### Driving surface risks

The ordinary upstream 29-site road suite passed, including order and thread checks. Its default settings differ from the French profile. A separate replay summed wheel-track metres where the absolute second height difference exceeded 10 cm at 1 m sample spacing. This is a warning metric across multiple tracks. A metre flagged here need not be an actual collision step.

| Site | Previous V4.2 | Revamped roads |
|---|---:|---:|
| Paris, Porte Maillot | 683 | 1,253 |
| Paris, rue du Général Anselin over Voie AX | 284 | 319 |
| Compiègne roundabout | 78 | 79 |

At Porte Maillot the mapped-range rule can identify a lower tunnel where the older proximity rule extended an upper deck. Disabling the road-system component alone gave 681 m. Reinstating grade inference in isolation gave 990 m but worsened the composite score from 355 to 412. Extending skew crossings gave 826 m with uncertain ownership across cells. Neither experiment is enabled. Keep this as a high-priority driving comparison. The full preview uses one topology for surface, grade, walls and supports.

### Scenery and lifecycle checks

- All 37 held-out cliff and control tiles matched the prior exported shape hashes. Both builds produced 2,709,464 face triangles and 674 collision files, with zero export mismatches, collision mismatches or budget omissions. Three road counts, one wall count and one terrain substrate hash changed in the inputs. This exercises the grader, cliff builder and export path. Riverbank unit and material tests are separate. Live river and water seams still need inspection.
- Dense vegetation was compared at 24 sites across all 13 metropolitan regions including Corsica. Each source and serialized output matched after translating the seven inserted NZ catalogue indices by species. The 104 tiles retained 34,965 items inside the survey windows. A sample of 7,827 centres found no overlaps with 13,960 road triangles. This checks positions, not canopy clearance.
- The four Margny groups retained 251 gardens, 203 mapped trees and 2,885 masonry sections. The new surface exposes two extra service drives in G1 and one in G2. G1 lost one inferred frontage panel, shortening it by 1.049 m. G3 still has a pre-existing order-sensitive panel and a projected sidewalk overlap. No Margny override is installed.
- Building checks covered 400 mesh cases and an 84-building batch. The first 23 terrain palette bindings were retained and NZ bush was added using the existing forest-floor assets. The level asset comparison matched eight generated JSON documents and 22 decoded images. All 24 material slots match their ground models.
- The stubbed streaming test balanced creation and retirement of 92 static objects and 1,394 Forest entries across 120 jumps, nine reconnects and six filtering changes. Empty replacements release old tree handles. Failed registration of a streamed gantry gets one bounded retry. Counts reflect live shapes. These checks cannot measure renderer resource lifetime.
- Native tests reported 709 passes, one ignored and zero failures. Targeted road and restraint tests passed 432 cases plus 31 explicit quality checks. The 169 focused ground restraint tests passed in both road modes. Focused totals overlap. Launcher tests cover old and fresh settings, inactive and conflicting environment values, a busy port, game-first suppression and comparisons. The local server handshake confirmed the road mode, French tags, Dense and 1 m detail terrain with both clean and stale preferences.
- The pre-existing Python deterministic-maths source check is red on the French branch. The baseline and integrated source scans identified the same 372 platform-dependent operations across 63 files. This leaves cross-platform numerical parity unproven. The test is still enabled. The separate delivery evidence records additional full-suite results and reruns.

### CPU and memory

One-thread paired replays used the same prepared input at 22 sites, synchronizing each pair and repeating it three times. The first run includes generator initialization on cached inputs. Subsequent runs reuse decoded data. Every repeated barrier and J11 digest matched within its build. The CPU limit on this Linux host was four cores. The results do not measure Windows frame time, network download latency or VRAM.

| Process CPU for roads and restraints | V4.2 median | New median | V4.2 p95 | New p95 |
|---|---:|---:|---:|---:|
| All 66 pairs | 197.33 ms | 244.34 ms | 572.41 ms | 897.60 ms |
| First generation, 22 pairs | 288.67 ms | 419.98 ms | 741.87 ms | 1,220.19 ms |
| Repeated generation, 44 pairs | 160.37 ms | 208.50 ms | 534.03 ms | 698.35 ms |
| Road phase | 119.46 ms | 148.82 ms | 443.83 ms | 779.23 ms |
| Restraints and markers | 64.52 ms | 73.18 ms | 168.02 ms | 159.27 ms |

The median of paired changes was **+22.14%**. Total CPU rose **38.67%**. The largest cost increase was in the new road phase. The 84-building warm batch median was 339.44 → 312.28 ms over seven runs on a shared host. The tester keeps the requested scenery and uses the upstream queues, decoded map caching, late rebuilds, priority and reserve policies. No general reduction in sign or barrier density was used.

### Windows, client and streaming verification

The offline client sweep covered 188 Lua modules. The traffic-visuals module exceeded its first 120 s limit during concurrent testing, then passed all 6,781 assertions in a separate run. Fourteen JavaScript checks and the localization checks passed. The Linux launcher used a local socket and isolated test preferences. The Windows checks under Wine used CPython 3.12, paths with spaces and a stubbed handoff. An artificial nested batch exit of 7 came back as 1 under Wine. Normal driving and mod installation require a real game.

On the warmed desktop-profile Mt Whitney protocol replay the server returned all 700 distant tiles, then added 56 tiles in 14 groups after a 600 m move and returned the new terrain. Cold runs saw timeouts, missing cached elevation and an out-of-order first completion. A longer simulated 16.97 km drive also recorded late terrain under load. A test helper constructing millions of individual grid tuples exceeded host memory. The new test helper checks the equivalent rectangles at every tile and query boundary. The comparison test covers 1,300 cases. This changes the test's memory requirements only. Treat streaming timing and cold-start ordering as open issues.

### Prioritized driving checklist

Start with the standard launcher. Make the first pass from at least 1 km before the junction. Drive through, turn around and repeat from the opposite approach. Return after a distant teleport. Keep speed, view direction, traffic and weather similar for the comparison run.

1. **A13 near Beuzeville and La Gohaigne** (49.33756, 0.36510). Check advance, intermediate and final signs at the A29 connections. Confirm the right exit and through destinations are legible at speed, each support is on solid ground and newly split or shared panels give one unambiguous instruction. Look for signs missing on the first pass and appearing on return.
2. **A20 Noailles** (45.09877, 1.51877) and **Rue du Midi** (45.09919, 1.52116). Check the C28 three-to-two warning, the 100 m plaque and the actual taper. Drive the local junction and roundabout in each direction. Compare Toulouse and local arrows with the lane they serve. Inspect the underpass barriers.
3. **A29 toward N1029** (49.38368, 0.24724), the Pont de Normandie plaza and **Route Industrielle** (49.48723, 0.21570). Check gantry continuity, toll equipment, payment signs, camera clearance, lane openings, median transitions and SOS stations.
4. **Paris Porte Maillot**, Avenue de Neuilly above the Périphérique, then rue du Général Anselin over Voie AX. Drive both elevations at low speed first. Check grade changes, visible steps, collisions and barrier ends. Compare with the classic launcher option.
5. **A620/A624** (43.60592, 1.40473), **A10 Le Petit Étang** (47.95003, 1.84935), A33/A330 and A19/A10. Check both edges of short decks and the transition to shoulder rails and J11s. At **A62** (43.81643, 1.35420) verify the low underpass roof and road continuity.
6. **Compiègne and Margny-lès-Compiègne**. Check the railway over the roundabout, residential fronts, gate openings, sidewalk clearance and gardens. Compare rural and urban vegetation after the return trip.
7. **Le Truel, Millau and a Corsican mountain route**. Inspect the rock skin, waterline, distant terrain, roadside protection and foliage through low sun and a long teleport. Watch for an old deck or trees lingering after the terrain changes.
8. **Strasbourg–Kehl**. Check national signing rules on both sides, including speed transitions. Repeat a high-density site at night for streetlight intensity and beam shape.

Capture the first 12 revision characters, road mode, renderer, direction of travel, coordinates, speed, screenshot and whether the issue survived a revisit. Preserve the session log and game log before restarting. Use the separate controls for terrain, cliffs and vegetation when isolating a streaming issue. For 0.41 checks, with the car spawned on the Earth level and game MCP temporarily enabled, run `.venv\Scripts\python.exe tools\compat_check.py` from the extracted tester directory, then turn game MCP back off. The compatibility probe here could not reach a running game. No BeamNG.drive rendering, physical contact, frame time, VRAM or DX12 hang result is claimed.

### Protected junction and gantry checks

The pre-integration baseline used the original French generator with its own native module. Source IDs, approach directions, stages, destination panels, pole positions and plate values are compared within each recorded window. These collections overlap geographically. Their numbers should not be added to estimate the number of real signs.

| Offline collection | Before | Integration findings |
|---|---:|---|
| 55 junction windows including 26 roundabouts and 24 T-junctions | 600 emitted | First new-road replay retained 402 local direction, 94 exit direction, 89 roundabout advance and 15 other advance signs. One additional roundabout advance in Corsica. |
| 180 motorway and national reference windows | 284 guides, 527 regulatory or mapped records | Original harness retained the records and gained one gantry. An extra pass supplying the new welded pavement revealed seven omissions or support changes hidden by that comparison. See the final item-by-item replay in the delivery evidence. |
| 13 motorway and 10 other graded approaches | 28 motorway boards including 11 finals, 43 boards across both groups | Check actual rendered approaches at Beuzeville, La Gohaigne, Noailles, Route Industrielle and the other reference junctions. An incomplete DEM initially prevented whole A13 approaches from generating. |
| 53 toll windows and six N1029 variants | 54 station modules, 147 lanes and 67 pads in the 53-window baseline | Retained site ownership and lane/equipment placement in the toll replay. |
| 15 separate 256 m tile builds with three passes | 35 sign records per pass | After adapting C28 there were 36 records. The two overlapping Noailles windows now both see the warning. Thirteen windows retained byte-identical sign exports. |

The stricter check uses the actual outlines of the welded junction surface as clearance obstacles. These do not vote for lane counts or destinations. The bounded fallback searches for a supported installation, including a shared overhead structure where a cantilever would be too long. A route may move between a stacked decision and a shared gantry. At the 19.1 decision this preserved Malemort and Saint-Germain-les-Vergnes alongside the through directions. At the M7/A7 split Lyon and Z.I. Les Lônes can appear on a separate board. Plaques can change with available placement distance. Incomplete reads do not populate the clean surface cache, which holds at most 24 local boxes. If an optional fast-road landing reaches missing elevation outside the main profile, the measured road remains usable and the solve is marked for retry.

The new speed blend at the A20 test increased from 15 m to 66.02 m. Counting the longer blend against the required full-width run had hidden a valid three-to-two C28. The same measured lane change now qualifies by its width transition, while the physical positions follow the actual longer taper. The 100 m advance moved from station 67.31 to 16.29 m, with the taper starting at 116.29 m. Branch and auxiliary-lane exclusions, the sustained count check, the pole-search allowance and clearances still apply nationally. The new regression uses synthetic lines with different dimensions.

For follow-up comparisons use the same road settings, data and camera. A matching source ID proves an emitted record only. It cannot prove legibility, successful loading of every client object or unobstructed sight at driving speed.

### Post-integration sign results

The final 180-window welded-pavement replay found **all 284 previous guide records and all 527 mapped or regulatory records**, plus one additional guide. The 284 → 285 breakdown is 119 → 121 gantries, 74 → 74 diagrams and 91 → 90 roadside installations. One roadside final became part of a shared overhead with the same source and exit label. Four advance boards updated their distance. There were zero reported reading conflicts and zero coincident centres. The sign mesh count grew from 409,888 to 412,040 triangles in this sample. Of 600 earlier local signs in the separate 55-window comparison, all 600 remained and one was added. Three local positions changed by more than 1 cm.

A separate graded A20 replay found that the new road extended to 9.19 m at a diagram station where the original half-width was 4.64 m. The 150 m D42 for Paris and Noailles / Collonges-la-Rouge failed support clearance there. The correction rechecks one 10 m step farther upstream after ordinary placement attempts, on the same open approach, respecting the sightline, stage and spacing checks. The A20 approach again produced all three boards, with the D42 at 160 m. Two other A20 approaches without routing evidence already lacked boards in the baseline. No unsupported destination was invented to increase the count.

The five intentionally elevation-limited A13/A29 approaches retained 13/13 signs. The matching-client road reset, cached sign refresh, French decisions and revamped clearance tests passed all 35 cases with both normal and France quality settings. For the broader Python sweep, 895 of 897 original modules had successful results after retries, including split execution of the server tests. The remaining exceptions were the inherited deterministic maths guard and the long simulated drive with late terrain and timing failures. The delivery report documents the test environment and follow-up checks.

### Final feeder spacing and load checks

The graded pass also compares diagram positions across *different* incoming ramps. At La Gohaigne the former 150 m and 170 m diagrams both moved to 170 m in an intermediate build. They still had separate IDs, different headings and clear posts, but their centres were only 2.93 m apart. A single merged pavement outline let the first diagram reach across the other ramp. The extra verge offsets now stop when the cross section contains another approaching road, even when the two source ribbons overlap. Ordinary positions and the bounded retries remain available. In the corrected replay both feeder diagrams remain, at 140 m and 170 m, about 27 m apart, with the shared final at 60 m. Check both approaches to the A13/A29 split near 49.3181, 0.3129 at driver height. A synthetic two-ramp test failed before this change and passed afterward, bringing the targeted sign checks to 36 in each road mode.

The completed streaming stress run covered 66.68 km over four modes under CPU contention. All four missed timing or warning limits, with 35 late terrain events. The 32-cell run found no holes in 34,825 near-player checks within 512 m, but 5,940 of 7,940 broader checks detected uncovered points. Some runs outdrove the collision block. None of 13,905 imports failed and no files disappeared in 6,338,029 checks. These long runs loaded the earlier mesh validator. Separate file checks and the six focused follow and settle tests with less CPU contention passed. Repeat cold starts and long teleports in game before judging stability.

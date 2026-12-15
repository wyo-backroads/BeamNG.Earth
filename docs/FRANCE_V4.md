# French infrastructure and scenery

## What runs in a normal session

Use the French tester script, with European pole placement, the French roads and houses profiles and the European road details enabled. Leave the incompatible town sign override off. Keep the natural cliffs, road cuts and riverbank treatment from the previous tester. The new rules use road, land and structure evidence in the streaming workers. They do not load the audit CSVs. The French policy covers metropolitan France and Corsica where the bundled country and local inputs allow it. Overseas departments and collectivities are outside this policy and survey. Global fixes to geometry or mapped open courses can apply in other countries.

| Work | Ownership and checks |
| --- | --- |
| Medians and outside rails | French shoulder and median rules use the paired carriageways, their widths, the draped road and usable reserve. Use the centred French anchor models at eligible ends. Count J11 separately from physical protection. Check both sides of a divergence, other levels and real openings. |
| Curves and lane paint | Merge overlapping section records before assigning lanes. Check centre, passing and edge roles through tapers. Follow the fitted geometry into navigation and the final paint mesh. A continuous plan alone cannot exclude clipping at the surface. |
| Decisions | Trace each entry to the exits it serves. Diagram stations and exclusions use speed, available approach length and ring geometry. Keep independent lower roads out of the island and upper decisions. Inspect the visible sign stream as well as the road tile. |
| Guidance | Check roundabout and curve warnings, island devices, the approach side, distance, text, arrows, occlusion and the lane commitment point. The visibility calculation samples projected geometry. Real legibility depends on the installed client and camera. |
| Tolls and buildings | Physical canopies, operation and each piece of hardware have different evidence. Verify every lane under a named canopy. Retain proper buildings, towers and free-flow equipment. A mapped toll point alone does not prove a safe island fit. |
| Shared passages and bridges | Test the entire pier against lower carriageways, including open negative levels. Do not infer priority from the road width alone. A B15 and C18 pair requires evidence, opposing traffic, a short sighted restriction and no conflicting control. |
| Freight | Require freight evidence and a dry, supported footprint. Check oriented boxes, clearance, buildings, railways and access. The ISO shapes, their lower detail levels and collision use the yard generator. |
| Agriculture | Test both ground modes and vegetation settings. A leisure pitch tagged as a flight site or motor course retains an exclusion but has no flat playing surface. Specific managed uses take precedence over coarse farming outlines. Regional orchards require local canopy support. Planted trees use a world grid across cuts. Preserve actual arable plots and surveyed pitches. |
| Railways | See [rail visibility](FRANCE_RAILWAYS.md). Use Settings → World → Show abandoned railways, then restart the world server. Check a retired-only spur and a shared line in both modes. |

## Native and cache contract

This revision needs a new kernel. Follow the repository version policy and rebuild both platforms. The French startup check verifies the new exports by name because version 699 also exists on older testers.

- New exports are `fr_rail_profile`, `pier_prisms_clear`, `diagram_stations`, `ring_exclusions`, `guide_sight`, `curve_runs`, `ground_probes`, `freight_slots`, `orchard_candidates` and `rail_abandoned_mask`. Existing cliff exports and signatures remain required.
- Plans format 115 and road facts format 35 invalidate older geometry. The French profile is `fr-roads-signs-v11-infrastructure`. The crop cell key is `-fr-crops9`. The visibility policy has its own identity. Keep downloaded source caches.
- Build a release with `python tools/build_native.py` and run `python tools/package.py` only in a clean packaging tree with matching modules. Never distribute the development build. Install in a fresh folder. Do not copy an old server or hand-edit the installed Lua.

## Reproduction

Use the [motorway replay](FRANCE_MOTORWAY_AUDIT.md) for full corridors and the connected decisions. A seed or a diagnostic pin selects audit inputs only. Choose independent approaches, keep whole facilities in the same split and record any unavailable input. Use immutable extracts and repeat the exact directions and extents on the accepted and candidate builds. Keep cold runs, warm repeats, opposite tile order and return visits separate.

| Audit | Tool |
| --- | --- |
| Restraint opportunities and geometry | `tools/audit_fr_restraints.py`, `tools/fr_corridor_checks.py` |
| Road curves, paint and supports | `tools/audit_fr_highway_geometry.py` |
| Route choices and sign opportunities | `tools/audit_fr_decisions.py`, `tools/audit_fr_guide_sites.py` |
| Structure ownership and freight | `tools/audit_fr_structures.py`, `tools/audit_fr_toll_yards.py` |
| Field masks and material conflicts | `tools/audit_fr_fields.py` |
| Track lifecycle and effective exports | `tools/audit_fr_railways.py` |

For example, run the field replay twice using a registered CSV with one source cell per row and a cover directory of matching WorldCover windows. A 4 m grid measures the common mapped area and the intersection with observed cover. Missing cover is reported as zero covered area. The test isolates land ownership, independently of road grading and crop mesh fitting.

```sh
python tools/audit_fr_fields.py --sites sites.csv --cache CACHE --cover COVER --release 2026-11-18.0 --split dev --out dev.csv
python tools/run_tests.py test_fr_parcel_ownership test_fr_rail_profile test_fr_corridors test_fr_guide_visibility test_fr_toll_ground test_fr_freight_storage test_railvisibility test_bake_formats
python tools/run_lua_tests.py
node --test mod/tests/test_railvisibility.mjs
```

Use the dated sign sources in CREDITS.md and the current Cerema [consolidated IISR](https://equipementsdelaroute.cerema.fr/versions-consolidees-de-2025-des-9-parties-de-l-a528.html). The 2025 liaison table gives itinerary evidence. A route reference alone does not prove direction or a local decision. Keep uncertain cross-border names, distances, sight lines and priority unresolved when adequate evidence is missing. This scenery is for simulation.

## Streaming checks and comparison point

The prior tester is commit `a9cf19c5d1b7214e6e36f56155c9457115194935`. Use separate installations for driver or graphics diagnostics. Keep the same renderer, vehicle, route, lighting, terrain detail, cache state and view distance. Let one scene settle, drive into a dense junction, return, then repeat with distant teleports. Record the number of live shapes, submitted batches, GPU memory, longest frame, anchor changes and any device loss before changing settings.

The anchors and freight containers reuse six existing materials. Their four models each have two render distances and a simple collision hull. The existing Forest queue controls creation and retirement. Each owning tile accepts at most 64 freight containers and can sample ground for at most 128 otherwise eligible bays. Terminal candidates use the same stable order for every revisit. Signs still use the shared mesh writer and its 60,000 vertex limit per regional mesh. No extra texture generator or material reload pass is required. Check grouped submissions as well as vertex totals, especially around numerous small warnings.

Run the offline stream lifecycle test with the Lua suite. It exercises object ownership and queued work on repeated jumps. Engine GPU resources, DirectX 12 fences and device loss require a client trace. The optional dynamic direction face registry is an additional variable on a long route with many unique legends. Do not globally flush materials during live tile retirement.

Keep the default natural cliff and road cut settings for the reference pass. For a separate investigation, restart with only one of the two changed at a time. Keep the texture choice and detail unchanged while doing so. Capture server and client logs, the precise commit, the last reachable location and the teleport sequence. Preserve both installations and source caches.

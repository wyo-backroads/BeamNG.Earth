# Source-backed cliff coverage

Use the existing French tester launcher. The settings for natural cliffs, road cuts, detail and textures still apply on restart. No new network provider, live survey, asset pack, collision queue or user tuning is required.

## Selection

* First run the large-face detector with the road envelope and the available foundation, deck, wall and drive setbacks. Footprint clearance includes the detection-cell half diagonal and a three-metre margin. Independent structures without measured top and bottom elevations exclude the entire occupied column. Only ground road parts may authorize cuts.
* For the compact tier, use a direct fine DEM with nominal pitch at most 2.5 m. The worker checks backing tiles since an upsampled ancestor also reports Mapterhorn. Source grid and original midpoint samples are separate from render tessellation. Reject missing data, mismatched grading, inadequate rise in either half of a transverse section and unbounded planes. Require shoulders on both sides within 16 m. Use a stronger core and longer tangent run for canopy or settlement edges. A directed mapped crest can support the downhill side when the optional natural land layer is in use and cached. No line alone seeds geometry.
* A folded rib can instead use connected support above 50 degrees and a 62-degree core, bounded by local profile evidence. The reduced settlement guard applies only with building context. Actual built-up cells remain outside both new tiers. The separate short-cut path checks source grade, directed bench, rise, run and local crest. Minor urban roads also require bare cover.
* Follow only supported folds. Compact, aligned steep segments consume 65 percent of the normal reach budget. The two-ended and one-ended limits remain distinct. A locally flat inland water patch supplies a relative toe cutoff for nearby shore-labelled cells. Where a narrow accepted strip has both rims in the contour filter, only fully covered vertices with a sustained interior spine get extra weight.
* Distant terrain uses coherent shared-edge support and a stricter forest break test. Only texture classification and chart boundaries change. The existing near terrain, cliff mesh writer, exact collider partition, LOD locks and scene limits remain in force.

## Supported gaps and roadside toes

On French tiles, check all four bilinear elevation taps for direct source coverage, including across tile boundaries. The second continuity pass checks the local width of a break between measured anchors. A long narrow opening may qualify in sections up to 24 m wide. A separate descent follows a confirmed steep core for up to 16 m. Neither pass seeds another walk. Reject unsuitable cover, grade disagreement, shelves and reversed aspects. The existing 64 m² and 12 m enclosed-hole limits are unchanged. Oblique contour support helps thin diagonal and curved crests survive rim fitting.

On main roads a paved land-cover label can interrupt an excavated face. Continue an existing cutting at most 80 m farther through original relief where a downhill probe reaches a ground carriageway. The separate toe walk requires a measured profile near the road, structure context and a confirmed parent. Preserve the parent's natural or cut chart. Fit the toe against the same ground as the rest of the face. Keep the original pavement test in the coarse profile search. Testing headroom on full four-metre cells there can disconnect a valid face farther up the slope. Check the refined surface and final triangles against the road width plus a three-metre verge, two metres below the surface and 5.5 metres above it. Generated retaining walls have measured solids, including their skirt and back top. Independent masonry, buildings, decks and drives retain full exclusions. The road solve and wall generator are unchanged.

The resulting mesh uses the existing displacement, strata, colour, normal and tangent pipeline. Clip to the owner tile after fitting. The same detailed triangles supply collision. Store regular contact patches and nearby wall spans with the geotile. Reproject both to the active terrain grid after an anchor change. Test the lifted contact triangles against the transformed wall solids and fade new rim vertices using the existing erosion lookup.

## Soil and water

The French path no longer schedules a separate `cliffBank` surface. The old path selected a 1 or 2 m terrain triangle grid and offset it 35 mm with a separate cut chart, exposing dark polygon edges. It could run on a tile without a detailed face. The gate now precedes both direct export and deferred projection. Other countries keep their existing path.

With French roads and Road Cuts on, compare the local slope with the surrounding eight-metre terrain profile. A short shoulder on built, cultivated, grassy or scrub cover may keep its underlying soil or vegetation material. Dunes, water, snow, bare rock and sustained steep faces keep the standard classification. No bank shape or collision is needed. Where road grading alone produced steep relief, the visible bank may remain earthen. Repeated ribs immediately above some retaining walls are still possible.

Water carving runs independently of the cliff controls. The dry fringe of a mapped stream can ease back to the source elevation over the existing four-metre apron. See [dry riverbanks](FR_SHORELINES.md) for the geometry, limitations and receiver checks.

## Build and inspection

Build the release module with `python tools/build_native.py` on each target. Keep the existing module number. In French mode `franceroads.require_native()` checks the previous cliff and road functions, `cliff_supported_face`, `cliff_road_toes`, and trailing arguments on `cliff_cut_select`, `cliff_transition_surface`, `landcover_classify` and `sea_cell_lookup`. The tracked binaries predate these capabilities. Both packaged modules must come from the current build.

With Road Cuts enabled the cache identity is `dynamic-cliffs-v33` with capability flags and the receiver pitch. Natural-only builds keep `dynamic-cliffs-v32`. The off path contributes no cliff key parts. The bank material changes the painted block identity separately from terrain heights. French water builds mark the line-bank revision on ground-dependent outputs. Source imagery, elevation, map cells and water rasters remain reusable. Do not purge the entire cache.

Follow [source sampling](FR_CLIFF_SAMPLING.md) and the [matched audit](FR_CLIFF_AUDIT.md) to measure change on independent scenes. Neither script runs in the player. Include `test_cliff_recovery`, `test_cliff_road_toes`, `test_line_banks`, `test_ground_rules`, `test_blockcache` and `test_fr_cliff_audit` with the tests below.

Run tools/run_tests.py with test_cliff_banks, test_cliff_scarps, test_cliff_shortcuts, test_farcliff_support and the existing cliff and motorway modules. Use the native test invocation in CONTRIBUTING.md with a cliff filter. Set BNE_CLIFFS_DEBUG=on before launch for existing coverage overlays and additional debugCliffMesh counts. Before-rim, after-rim and clearance triangle counters include the sampling apron. The final clip count is tile-local. selectedWithoutMesh flags a selected tile that serialized no face triangles.

Offline callers can pass an empty dictionary as audit to cliffrocks.build and farcliffs.classify. Coarse masks share the original vertex axes xs and ys. scarp_reason codes 1 through 8 represent clearance, land cover, town, source disagreement, grade or aspect, profile, inadequate tangent run and accepted tangent run. The ribs mask records separate area-based admission. The fine axes accompany refined, fitted and contour fields. Do not retain these arrays during normal streaming. No audit or debug mode is required for geometry.

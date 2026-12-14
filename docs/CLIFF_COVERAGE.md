# Source-backed cliff coverage

Use the existing French tester launcher. The settings for natural cliffs, road cuts, detail and textures still apply on restart. No new network provider, live survey, asset pack, collision queue or user tuning is required.

## Selection

* First run the large-face detector with the road envelope and the available foundation, deck, wall and drive setbacks. Footprint clearance includes the detection-cell half diagonal and a three-metre margin. It excludes every elevation of an occupied column. Only ground road parts may authorize cuts.
* For the compact tier, use a direct fine DEM with nominal pitch at most 2.5 m. The worker checks backing tiles since an upsampled ancestor also reports Mapterhorn. Source grid and original midpoint samples are separate from render tessellation. Reject missing data, mismatched grading, inadequate rise in either half of a transverse section and unbounded planes. Require shoulders on both sides within 16 m. Use a stronger core and longer tangent run for canopy or settlement edges. A directed mapped crest can support the downhill side when the optional natural land layer is in use and cached. No line alone seeds geometry.
* A folded rib can instead use connected support above 50 degrees and a 62-degree core, bounded by local profile evidence. The reduced settlement guard applies only with building context. Actual built-up cells remain outside both new tiers. The separate short-cut path checks source grade, directed bench, rise, run and local crest. Minor urban roads also require bare cover.
* Follow only supported folds. Compact, aligned steep segments consume 65 percent of the normal reach budget. The two-ended and one-ended limits remain distinct. A locally flat inland water patch supplies a relative toe cutoff for nearby shore-labelled cells. Where a narrow accepted strip has both rims in the contour filter, only fully covered vertices with a sustained interior spine get extra weight.
* Distant terrain uses coherent shared-edge support and a stricter forest break test. Only texture classification and chart boundaries change. The existing near terrain, cliff mesh writer, exact collider partition, LOD locks and scene limits remain in force.

## Build and inspection

Use the repository's native release builder on each target. The existing module number is retained. The four new exports are cliff_scarps, cliff_crest_support, cliff_foundations and cliff_bank_levels. cliff_cut_select takes optional trailing source and minor arguments. The checked-in binaries predate even cliff_continuity. Rebuild for measurements and distribution. Enabled cache identity is dynamic-cliffs-v30 with capability flags. The off path contributes no cliff key parts.

Run tools/run_tests.py with test_cliff_scarps, test_cliff_shortcuts, test_farcliff_support and the existing cliff and motorway modules. Use the native test invocation in CONTRIBUTING.md with a cliff filter. Set BNE_CLIFFS_DEBUG=on before launch for existing coverage overlays and additional debugCliffMesh counts. Before-rim, after-rim and clearance triangle counters include the sampling apron. The final clip count is tile-local. selectedWithoutMesh flags a selected tile that serialized no face triangles.

Offline callers can pass an empty dictionary as audit to cliffrocks.build and farcliffs.classify. Coarse masks share the original vertex axes xs and ys. scarp_reason codes 1 through 8 represent clearance, land cover, town, source disagreement, grade or aspect, profile, inadequate tangent run and accepted tangent run. The ribs mask records separate area-based admission. The fine axes accompany refined, fitted and contour fields. Do not retain these arrays during normal streaming. No audit or debug mode is required for geometry.

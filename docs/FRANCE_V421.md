# France V4.2.1 — Optimized

**Based on BeamNG.Earth 1.11.2 with selected compatible upstream improvements**

This is a Windows driving candidate. Offline comparisons found matching scenery in the sampled outputs. The five crashes share a native fault site. A fix for the native crash itself has not been proven. Start with the attached [driving checklist](FRANCE_V421_DRIVE.md) and [crash investigation](FRANCE_V421_CRASH.md).

## Provenance and recovery

- Development branch optimization/france-v4.2.1, created directly at original France 22c742b82bb25d6c20ffae3e32f2e1f51a683ea8. The original, previous integration 0b83365c2ab5b54b9eb6c71fc82d3a932697bd92, existing checkpoints and main tester history were retained. No 1.11.4 merge or rebase.
- Upstream references examined were v1.11.2-beta cb22915e, v1.11.3-beta 56840f1e and v1.11.4-beta d23d73bd. VERSION stays 1.11.2-beta for compatibility. FRANCE_BUILD.json records the precise Git commit in the tester. SHA256SUMS.txt covers the shipped payload except the checksum list.
- The Git baseline's prebuilt modules had the same version number but lacked required French functions. Both came from the verified original 22c742b8 tester artifact, SHA-256 6805826ca6c3dafd8fd540de63b42639b21621888ea7445c6feb5f8cc4e52fcf. Native 699 Windows SHA-256 e1fab385ff32c8446096c81ce12106535a46d9050aa6f237cfb662e82aa7c4ea, Linux cd1683c21b56118d16895d359e36a81f4f0c46e8b6cb210e8f3679c21f33c8ac. No Rust source changes. Both comparison sides use these matching modules.
- The portable package uses the development layout and private x64 CPython 3.12.10, NumPy 1.26.4, Pillow 13.0.0, DuckDB 1.5.6, fsspec 2026.9.0, certifi 2026.11.20 and truststore 0.10.5. Distribution licenses travel with the packages. To rebuild, supply the original Python embeddable ZIP and the six wheels listed in tools/france421-inputs.json to tools/package_france421.py as its input directory, followed by an output ZIP path. The build verifies the checkout, payload blobs, runtime hashes and pyd. Normal world data remains on demand.
- Launch tester_france.bat manually. A first visit may rebuild generated blocks as the code and switch identities changed. Road, sign and other output caches keep their existing invalidation mechanism. B uses a keyed BNE switch. No wholesale cache clearing. V1 and old published texture paths are retained. During recovery, stop both programs and refresh the installed mod with the original ZIP. Do not run two servers against one profile.

## Decisions

The failed integration column records prior user observations or prior figures, not a third fresh replay.

| Subsystem | Original V4.2 | Failed integration | Optimized V4.2.1 | Improvement | Regression status |
|---|---|---|---|---|---|
| Roads, grading, lanes | French 1.11.2 | Trench and interrupted approaches reported | Original solver, curves, junctions, mesh, lane rules and collision. Batched gore searches | Reuse a single ramp sample and bounded projection batches | Same road arrays, compiled shapes and sign tile records in sampled windows |
| Bridges and tunnels | Original structures, piers, portals and clearance | Le Torpt bridge absent in game | Same generators | Keep validated crossing | Two A13 decks, collision grid passed. Tunnel tests run separately |
| Barriers | Original median, shoulder, bridge, terminals and J11 | Missing in game despite high counts | Original generator and Forest placement | No new offset rules | Per-record comparisons and serialized hashes pass. Game visibility pending |
| Navigation | Original approach, gantry, destination and deduplication logic | Expensive provisional outline requests reported | Original pavement and inference logic | No dependency on integrated surface lookups | 527 guide records and 45 deferred tile cases match |
| Vegetation and props | Dense V4.2 with French distance bands | No controlled reference | Same density, distance and selection, less Lua work | Less temporary storage | 24 site hashes, 4 garden captures and item order match |
| Buildings and services | French regional buildings, tolls, fuel, SOS, railway and agricultural scenery | No controlled reference | Same generators, stricter survey page checks | Avoid false empty survey cells | Garden and infrastructure fixture coverage, manual appearance pending |
| Dynamic cliffs and banks | Private v1 images, individual file replacements | No relevant comparison | Same geometry, validated v2 texture sets | Stable references and fewer re-registrations | Replayed shapes and sampled anchors match. Native crash unresolved |
| Distant terrain | Failed add could be counted live | Streaming concerns reported | Keep healthy replacement cover and request missing tile | Avoid losing cover to failed adds | Lua failure, retry, rebase and swap tests |
| CPU and lighting | Existing catch-up, custom lighting placement | Default borrowing, restricted controls reported | Optional borrowing, live lamp sliders at 100%, existing French placement | Explicit overrides retained | Parser, core allocation, settings and lamp tests |
| Launcher | Manual Dense session | Automatic game start and locked settings reported | Manual, optional local diagnostics and comparison batches | Bundled dependencies | Wine branch dispatch and server CLI checked |

## Sources of changes and exclusions

| Source | Files and dependencies | Decision and evidence |
|---|---|---|
| b8fe1574, 125555f7, f4c6af99, frame harness from upstream | trees.lua, townsigns.lua and mod/tests/test_trees_frame.lua | Kept France's existing band sums, effective caps and cliff support. Reused pass storage, skipped unnecessary stopwatches, and used numeric hider cells. Retained budget timing for spare Forest decisions. Recorded the original French trace before the port. |
| ef69b0f7 and selected f56bdde2 behavior | farfield.lua and test_farfield.lua | Count pending main imports at mutations, including local pooled slots, prefetch promotions and anchor switches. Use the existing missing-request path and stand-ins. Do not treat a failed new import as visible ground. |
| e5dc6cfe, 95080b46 | roadz.py, bdtopo.py and tests | Validate IGN FeatureCollection envelopes, page totals, counts, exceptions and completion. Existing retry paths handle faults. Genuine empty collections remain valid. No new elevations or bridge rules. |
| 3300005a, f7329abd | cpupin.py, earthargs.py, earthd.py, srvrestart.py, settings.lua and Earth settings UI | Retain automatic borrowing when eligible and a user switch. Explicit load boost and lending values win. Existing priority restrictions still apply. |
| 6e3c51dd | nightlights.lua, settings.lua and Earth settings UI | Control brightness, glow and beam width using existing pooled lights. Preserve original lamp profiles, French placement, landmarks and defaults. |
| France-specific work | markings.py, frpaths.py, revisit.py | The existing native libm vector interface batches up to 16,384 point/segment pairs per slice where line length permits. Same segment ordering, clamping and first ties. Reuse projected points and reject ineligible candidates early. Failed French path I/O is suppressed for at most 0.5 s in the current build scope, bounded by the planner cell cap. Every affected build stays incomplete. A new build immediately retries. |
| France-specific work | cliffstock.py, cliffcontact.lua, cliffmaterials.lua, clifftalus.lua, cliffstrips.py, earthd.py | Pin immutable validated private maps, guard re-registration, validate copies and select diagnostics. See the separate crash report. |
| France-specific work | tester_france.bat, start.py, frperf.py, blockworker.py, cdae.py, core.lua | Local optional snapshots and bounded event history. No telemetry consent change or renderer override. |

**Kept outside this branch.** Revamped roads, bridge and tunnel replacements, elevation solver changes, regional architecture changes, New Zealand vegetation, young tree collision changes, railway and fuel placement changes and new ground materials risk different outputs. No lossy texture change, smaller scenery radius, extra collision delay, engine patch, UI translation framework or general add-on API rewrite was introduced.

The original decoded layer LRU, layer flights and demand priority, bounded stand-ins, disk mirror, shared decision files, worker pools, abandon checks and tile ownership already handle much of the candidate list. The newer retention and join series (9d628c62, abf6333e, 14b77afb, fab3d5ee) relies on additional generation state for tag joins, memory validity and downstream road facts. The newer pruner and background imagery retry series (including e1e7e525 and 2d414c81) also spans changing cache identities and refresh behavior. These were not transplanted. No change to image quality, map release, disk cap or eviction reserve. One test fixture now explicitly supplies healthy free space to measure cap pacing separately from emergency eviction. No production cache policy changed. Further work includes retention profiling at sustained scale, imagery retry latency, near/far scheduling under AI and measuring duplicate GPU residency.

## CPU measurements

Offline Linux harness, four CPU quotas, 16 GiB cgroup and one thread for each native math pool. These timings do not predict the 9950X3D2 or 3070 Ti. The road comparison uses 22 clipped infrastructure captures, three generations per process, two processes per version in original, optimized, optimized, original order. Repeated runs use the same in-memory source. First generation is cold for the site, with downloaded inputs on disk. No Internet latency or real game draw times are included.

| Metric in ms unless noted | V4.2 | V4.2.1 | Goal | Assessment |
|---|---:|---:|---:|---|
| Roads and restraints CPU median | 168.64 | 168.03 | 160 | Missed |
| Roads and restraints CPU p95 | 471.48 | 417.27 | 500 | Met |
| First generation CPU median | 211.71 | 215.94 | 240 | Met, slower |
| Repeated generation CPU median | 141.32 | 139.60 | 130 | Missed |
| Road wall median / p95 | 169.69 / 510.33 | 168.70 / 423.60 | — | Offline only |
| Guide CPU median / p95, 180 windows | 59.72 / 274.71 | 59.61 / 274.27 | 55 / 250 | Both missed |
| Local deferred sign CPU median / p95, 45 cases | 37.35 / 61.53 | 32.28 / 64.23 | 155 median | Narrower test than prior sign planning. Higher p95 |
| Full local tile CPU median / p95 | 303.31 / 568.28 | 278.74 / 602.72 | — | Higher p95 |
| Local file write median / p95 | 1.47 / 6.94 | 2.07 / 7.50 | — | Slower |
| Process peak RSS, local tile series, MiB | 403.1 | 402.9 | — | Essentially unchanged |

The first unpaired pass ran at 151.17 / 349.71 versus 158.15 / 364.37 ms median / p95 with other server tests overlapping the latter. It is included for transparency. Summed CPU over the separate ordered comparison fell from 27.045 to 26.317 seconds, about 2.7%. The 15–25% broad objective was not reached. Profiling one first pass found 14,797 individual nearest-segment calls before, then 707 individual and 55 batches. Cumulative gore construction fell from 435 to 98 ms. Total profiled calls fell from 10,422,279 to 10,035,141. Remaining work includes DEM decode and sampling, coordinate transforms, binned grading, build_tile and lane/guardrail planning. Altering their geometric resolution would change the result.

In the original pipeline frdecisions uses exitsigns._outlines and signroads' cached outlines. The integrated frsignsurface module that could perform additional provisional work is absent. The Noailles local replay produced the same seven records on each run and used 551/63/73 versus 431/62/65 ms in the deferred sign stage. This is a different replay from the historical three-sign case. The 229 s observation was not reproduced. The path-failure fixture simulated 15 identical missing reads in one build, made one I/O attempt, and proved retry after the scope changed. That path is distinct from sign generation. No permanent negative entry is kept.

| Concurrent processes | Wall seconds for 44 generations | Generations per second | Sum of process peak RSS MiB |
|---:|---:|---:|---:|
| 1 | 12.545 | 3.507 | 211.57 |
| 2 | 7.817 | 5.629 | 427.94 |
| 3 | 7.194 | 6.116 | 614.75 |
| 4 | 5.232 | 8.410 | 814.18 |

The same capture set was partitioned across fresh processes. All output digests matched. Sums of peaks include shared pages and do not measure simultaneous residency. Four workers led this throughput-only test. It had no BeamNG physics, traffic or Windows scheduling. Leave the normal three far-worker starting point, automatic RAM tier and affinity choices adjustable. Do not infer a fixed 24 GiB budget or four-worker recommendation from this host.

## Lua resources and streaming

| Simulated speed | Frames | Lua ms/frame before → after | Allocation KB/frame before → after | Slowest ms before → after | Ordered event count |
|---|---:|---|---|---|---:|
| 130 km/h | 4,200 | 1.692 → 0.726 | 25.3 → 20.7 | 71.28 → 115.72 | 196,158 |
| 180 km/h | 4,200 | 1.193 → 0.824 | 28.0 → 24.4 | 76.41 → 88.53 | 243,465 |
| 250 km/h | 4,200 | 1.662 → 1.514 | 31.8 → 27.9 | 264.34 → 136.71 | 289,564 |

These are LuaJIT tree and prop traces using a simulated step clock and stub Forest API. The original and optimized trace hashes, item counts and Forest movement hashes matched at each speed. The 40 m/s reference trace retained 133,717 events. Idle allocation across 300 frames fell from 20.0 to 8.7 KB with six rechecks and zero engine changes. Slower outliers occurred at 130 and 180. No claims about game FPS or terrain arrival at these speeds follow from this test. Collision schedules and coverage distances were not shortened.

The player can enable --performance-report to capture stage wall times, cache counters in the server process, borrowing, queue and scenery counts, measured game VRAM samples if exposed, far materials, resource creation/removal counters, largest and total serialized CDAE bytes, frame windows, warnings and known errors. Samples are periodic, recent history is capped at 120 records, and up to 64 worker snapshots are retained. Workers publish when stages run. Short-lived processes can miss their last partial interval. Shared GPU usage, actual uploads and frees, full texture counts, precise device allocation peaks, per-wheel collision and driver timings need Windows tools. Solid-around is a game-side readiness indicator. Mesh bytes include collision and cannot be converted directly to VRAM. Retired immutable generations are left on disk to preserve evidence. Monitor them after upgrades or repeated corruption. No automatic live purge.

## Validation record

- The initial 252-module suite exercised 2,864 cases. Two modules required regional input data and passed all 11 tests when supplied the cached French data and tester switches. A second 21-module group exercised 351 cases including an overlapping movement module and more recovery, abandonment, cache, standby and ownership tests. Its one failing disk fixture passed all 47 module tests after free space isolation. The binary movement test passed with pyosmium. Native Windows cmd.exe was unavailable to the Linux-only packaging check. Separate Wine dispatch tests covered normal, reporting, A/B/C/D, invalid input and cover modes. The 342-case local server, restart, scheduling and settings run passed, including synthetic terrain and imagery failures. These groups overlap and are not a full repository-wide test count.
- All 180 Lua test scripts exited successfully after running test_sky from its expected test directory. Key tests were repeated after resource guard changes. The Linux and Windows native modules loaded. The Windows smoke test used Wine 8 with the unsupported WMI service unavailable and a Wine 10 command interpreter for batch parsing. Wine's propsys implementation otherwise raises an unimplemented VariantToString error. The final game and operating system remain untested.
- The 19 named windows, including all nine mandatory points, matched in ordered road/elevation data, deck and support records, barrier poses, marking counts and file hashes. All 49 compiled shapes matched byte for byte. The windows include 2,588 barrier rows and 998 marking chunks. A zero in a clipped window is not evidence that infrastructure is absent or present outside it. Standalone tunnel tests were used because the local sign series exported no tunnel triangles.
- At Le Torpt the cropped single input initially yielded no deck on the original build. Restoring per-cell road ownership, neighbors and the original grade separation hooks recovered two motorway decks. Both versions exported 1,124 deck triangles, three Collision-1 files, 133 outer and 70 inferred median rows and 134 marking chunks. At quarter-meter steps along three lines per deck all 462 samples hit the visible and collision surfaces, with maximum height deviations of 24 and 8.3 mm respectively by carriageway. This shows the importance of complete inputs. It does not diagnose the previous integrated trench.
- All per-trial barrier/J11 digests matched. Across 180 guide windows all 527 recorded signs matched, including position, orientation and associated panel data, with the same 119 gantry entries. All 45 local tile comparisons matched after removing timing and RSS fields, including 105 deferred records. Hashes compare serialized outputs before engine import.
- Dense replay matched source and delivered payload digests for 34,965 rows in 104 tiles at 24 sites across 13 metropolitan regions including Corsica. All revisits matched. Four Margny blocks matched in source, buildings, gardens, edge and block data, totaling 520 buildings and 251 gardens. A–B–A anchor replays at the crash area and a nearby cliff matched the original faces, contacts, banks and collision. No coordinates were introduced in generation code.
- Still required on Windows are a real drive across Le Torpt, long sessions and repeated teleports, collision verification at speed, actual engine unload and renderer lifetimes, AI contention, graphics transitions, Vulkan and alternate renderer comparisons and symbolication of the common native crash. This work cannot certify crash prevention, sustained memory stability, visual equivalence or a frame-rate improvement.

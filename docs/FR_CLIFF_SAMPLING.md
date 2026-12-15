# French cliff and shoreline source survey

## Production extent

Streaming asks for the tiles around the current view. No code in the server imports
the survey, its search frames or its cached inputs. The road worker in
`server/blockworker.py` passes the source elevation sampler, original tile
provenance, WorldCover classes, buildings, roads, walls and any available crest
lines into `cliffrocks.tile_mesh`. A second call projects contact strips against
the current terrain receiver. `cliffscene` owns export and the scene references.
The optional mapped crest layer can corroborate a face. It is not a prerequisite.

* French detail uses the metropolitan extent including Corsica. The geographic
  guard in `cliffrocks._french_cliff_tile` uses the country boundary, with a
  land check for coastal tiles whose centres fall just outside the polygon.
  The material gate uses `frsurfaces.in_france`. The core extent is
  41.2–51.2° N, 5.6° W–10° E. The local bank carve checks the bundled
  departmental polygons at affected points. Boundary simplification or a
  missing index can leave a coastal fringe without local treatment.
* This scope does not include Guadeloupe, Martinique, French Guiana, Réunion,
  Mayotte, Saint-Pierre-et-Miquelon, Saint-Martin, Saint-Barthélemy, French
  Polynesia, New Caledonia, Wallis and Futuna, the French Southern and Antarctic
  Lands or Clipperton. Availability of global terrain there is separate from
  these French gates.
* The DEM reader can use bound Mapterhorn archives, the live endpoint, a
  coarser ancestor or AWS. Bilinear resampling changes spacing without adding
  observations. Compact profile support needs a direct fine source with
  nominal pitch at most 2.5 m. `cliffrocks.direct_samples` checks the backing
  tiles. Missing land cover, unconfirmed elevation and absent structure
  context can prevent fitting. The earlier large-face path has separate criteria.
* No regional extraction list was needed for this change. Terrain and vector
  sources already resolve global map cells. River masks still depend on the
  mapped line or polygon, sample resolution and the local water surface.

## Reproduce the source selection

Use the test environment in [CONTRIBUTING.md](../CONTRIBUTING.md), including SciPy
and a matching release kernel. The scripts are offline diagnostics unless
`--fetch` is present. Put the sample in a **new** folder outside the checkout.
Allow about 1 GB for this bounded snapshot, plus space for both replay outputs.
Keep the same immutable sample for both versions. Do not run a fresh fetch
between measurements.

From the repository root, set `CACHE` to the regional data cache containing
`country_bands.bin` or to `INPUT` on a first online run. Set `INDEX` to the
reference pack's `INDEX.md`. Supply the latitude and longitude of reference 08
as `LAT08` and `LON08` for the separate known-case replay.

```sh
py=.venv/bin/python
export OPENBLAS_NUM_THREADS=1 BNE_TELEMETRY=off
"$py" tools/fr_cliff_sample.py "$INPUT" --index "$INDEX" --regional "$CACHE" --fetch
"$py" tools/fr_cliff_sample_water.py "$INPUT" --known "$LAT08" "$LON08" --fetch
"$py" tools/fr_cliff_sample_inventory.py "$INPUT" --regional "$CACHE" --fetch \
    --walls --inventory --resolution "$INPUT-resolution"
(cd "$INPUT" && sha256sum --check --quiet samples.sha256)
```

The optional `--survey` on the first command prefetches only screening windows.
The first command records failed loads and exclusions separately. A failed
context or data read is never an exclusion. Retry with the same inputs if a
source is temporarily unavailable. The water command fetches a neighbour
apron for all shoreline and control frames. `--only-known` limits it to 08.
The last command adds a separate wall layer for overlap checks, records the
catalogue and input digests, and prepares coarser replays. Remove `--resolution`
and its argument to skip the optional replays. Compare `input_context.csv` and
`sources.json` between snapshots. The live DEM endpoint can change. A new
snapshot with different hashes is a separate experiment.

## Selection and split

The population comprises 204 fixed search windows distributed across the 13
metropolitan regions. The frames deliberately span coastal, mountain,
settlement, road and river environments. This is a purposive sample. Its
fractions cannot estimate national defect prevalence. Each window is one z14
Web Mercator cell. The coordinates in `tools/fr_cliff_sample_frames.py` locate
search windows. The selector chooses a location inside each using only
upstream data, without consulting emitted geometry or audit results.

The frame file SHA-256 at registration was
`4e428ee0d955be6430f1214dad408ca3975e4080a33e4c429e5f80d52d528cbe`.
The seed is `FR-CL-R2-7d7ca02f`. Bretagne, Corse, Grand Est and
Provence-Alpes-Côte d'Azur form the unseen split across all four groups.
The same geographic split applies to neighbouring features and all approaches
within the region. Keep those results out of development until production code
is frozen. A held-out result used for tuning must become a regression before a
new independent test.

1. Screen the 512 × 512 z14 elevation lattice. Compute gradient magnitude and
   local relief over 11 × 11 pixels. Sample the original WorldCover raster
   and approximate source-line distances on this lattice.
2. Natural candidates require dry compatible cover away from roads and
   buildings. Prefer local relief, slope and sparse cover. For cuts and banks
   use dry points within 32 m of roads or buildings, preferring steep roadside
   profiles. For shores require a mapped river or stream polygon edge or line
   within 10 m. Prefer polygon support, relief and nearby infrastructure.
   The controls seek crops, gentle woods, platforms, beach or rough edges,
   fills, masonry and forced coarse data. These are search goals. Check actual
   mapped context before drawing conclusions about a particular material.
3. Start 195 m inside the map cell. The first survey yielded 49 shoreline
   candidates. A supplemental search used the same windows with no interior
   river candidate and a 130 m margin, leaving 10 m beyond the 120 m replay.
   It added four upstream candidates. The `apron_m` column flags these.
   Among scores within 0.01 of the maximum, use a SHA-256 draw over the seed
   and frame identifier in row-major order.
4. Check the selected point against the national border and assign the
   département when present. At the coastal fringe, retain the frame region
   when the country is France and the finer departmental lookup misses.
   Reject split crossings. Verify unique cells, at least 5 km between centres
   and at least 25 km to every supplied reference. The reference file yielded
   18 distinct pins. Shared views add no samples. Minimum observed distances
   were 6.22 km between sites, 32.76 km between splits and 27.25 km to the
   nearest original reference, using a spherical radius of 6,371 km.
5. Extract the same direct elevation tiles and WorldCover within ±830 m.
   Keep complete map features as far as the bounded vector input permits
   around ±410 m. Deduplicate roads and structures by feature identifier,
   retaining clipped polygon fragments. The hydrographic replay gets a
   3 × 3 water neighbourhood and 4 × 4 z15 terrain tiles. The diagnostic
   distance sentinel 10000 means no matching geometry in the frame.

| Source group | Windows | Excluded | Development | Unseen | Regions selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Natural faces | 64 | 4 | 44 | 16 | 13 |
| Cuts and banks | 61 | 3 | 41 | 17 | 13 |
| Shorelines | 63 | 10 | 37 | 16 | 13 |
| Controls | 16 | 1 | 11 | 4 | 11 |

The recorded run had 17 frames without qualifying source pixels and one
outside the French polygon. All 186 selected inputs loaded. No scene was
dropped for producing zero triangles. The 184 direct z16 cases and two
intentionally coarse z12 controls use nominal on-ground pixel sizes. Six
natural development locations also run at z15 and z12, choosing maximum
screening relief in each of the first six eligible regions sorted by code.
Repeated resolutions do not count as independent sites.

## Coverage evidence and limitations

* `catalogue.csv` intersects a 0.04° lattice with all 96 metropolitan
  départements. The 40,301 in-polygon points lie in nine Mapterhorn z6
  parent cells advertising maximum z17 or z18 in release 0.0.13. These are
  **archive maxima**. Direct fine tiles were checked only within the survey.
  The live tile endpoint does not certify a release or underlying survey
  date. The cache records the bytes used for matched measurements.
* `source_regions.csv` counts input availability, controls and exclusions
  by region. `dev.csv`, `held.csv` and `exclusions.csv` explain the selection.
  `input_context.csv` records per-site file digests and mapped feature counts
  in each local context. Tags include paths and partial ranges. A nearby
  bridge or wall need not touch the final rendered face. The bounded map
  query can truncate long features and omits optional OSM enrichment.
  Among the 58 road and bank locations, three contexts include a motorway,
  27 a secondary road, 35 a bridge range, 13 a tunnel range, 17 mapped
  masonry and nine a mapped retaining wall. Categories overlap.
* The audit pins [Overture Maps](https://docs.overturemaps.org/attribution/)
  2026-11-18.0 PMTiles for roads and buildings at z14 and base water and walls
  at z13. Base tiles can omit small objects that the production parquet reader
  retains. Missing walls cannot prove clearance. WorldCover 2021 v200 is
  coarser than near geometry and cannot classify the geology of a cut.
* Attribution follows [SOURCES.md](../SOURCES.md) and
  [CREDITS.md](../CREDITS.md), including
  [Mapterhorn](https://mapterhorn.com/attribution), OpenStreetMap contributors
  and © ESA WorldCover project 2021, containing modified Copernicus Sentinel
  data processed by the WorldCover consortium (CC BY 4.0). Do not commit
  raw survey data, downloaded tiles or native modules.

Continue with [the paired cliff audit](FR_CLIFF_AUDIT.md) and
[the shoreline audit](FR_SHORELINES.md) for the production measurements,
eligibility, exports and remaining validation limits.

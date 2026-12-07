# Refresh French cathedral measurements

The French tester reads `server/fr_cathedral_measurements.json.gz` from the package. The offline refresh matches mapped cathedral footprints and documented measurements, then samples IGN elevation data within each footprint. Survey files and the cache belong on the machine that prepares the bundle.

## Capture and build

Install NumPy, SciPy and pyproj in the Python environment used for the refresh.

```sh
python -m pip install numpy scipy pyproj
mkdir -p build/fr_cathedral
python tools/fr_cathedral_sources.py build/fr_cathedral/candidates.json.gz \
  --raw-output build/fr_cathedral/osm.json.gz
python tools/build_fr_cathedral_measurements.py \
  --osm build/fr_cathedral/candidates.json.gz \
  --cache build/fr_cathedral/survey-cache \
  --survey-vintage 2026-12-07 \
  --review tools/fr_cathedral_review.json
```

Pass `--heritage PATH` to the source capture with a downloaded [Mérimée inventory](https://www.data.gouv.fr/datasets/immeubles-proteges-au-titre-des-monuments-historiques-2) to verify OpenStreetMap heritage references. Pass `--source build/fr_cathedral/osm.json.gz` in place of `--raw-output` to rebuild the same candidate snapshot from the saved response. The source CLI also accepts an Overpass snapshot date and an explicit request for mapped roof and tower parts.

Keep the candidate snapshot, the named survey vintage and the cache together. Choose the label for the IGN survey actually being collected. Changing it starts a new cache generation.

To replay the captured surveys, run the same builder command with `--offline`. A replay requires a completed cache entry for each footprint. Builds reuse completed measurements by footprint, survey vintage and measurement code.

## Evidence and coverage

- The build starts from actual cathedral outlines. OpenStreetMap object IDs are the primary link to the game. A Mérimée notice can describe several buildings, so classification requires supporting mapped identity or footprint evidence. [OpenStreetMap attribution](https://www.openstreetmap.org/copyright)
- Documented spire heights take precedence, followed by mapped building and tower heights. The bundled sources for individual documented measurements are recorded in `tools/fr_cathedral_survey_refs.json`.
- IGN supplies roof observations and supported tower positions inside the footprint. Survey tower heights are lower bounds because narrow spire tips can be missed. Strong survey evidence above a low tagged height marks it as a likely body measurement. [IGN LiDAR HD](https://geoservices.ign.fr/lidarhd)
- The bundle covers the cathedral footprints represented by the captured French map inventory, including overseas outlines. The IGN raster used here provides metropolitan coverage. The review report lists gaps in the footprint's survey coverage, uncertain layout or style, missing tip heights and disagreements between sources. Missing or conflicting observations use the renderer's fallback where needed.

Read `tools/fr_cathedral_review.json` after each refresh. Transport errors, duplicate outline identities, short source snapshots and substantial losses of prior matches block replacement of the bundle. Failed requests can be retried with the same cache. A successful refresh writes a new bundle atomically.

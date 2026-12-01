# French regional boundaries

`fr_region_borders.json.gz` uses the 2026 five-metre regional contours published by Etalab / data.gouv.fr, derived from IGN ADMIN EXPRESS. The source was published on 4 May 2026 under the Open Database License 1.0. [Dataset and license](https://www.data.gouv.fr/datasets/contours-administratifs) · [Source archive](https://etalab-datasets.geo.data.gouv.fr/contours-administratifs/2026/geojson/regions-5m.geojson.gz)

The archive retains the official codes and names of all 18 administrative regions. It includes edges shared by two regions. These form 23 adjacent pairs across mainland France. Each line is oriented so that the first region in its record lies on the left. The builder simplifies the shared lines by five metres and rounds coordinates to one millionth of a degree.

Rebuild from the source archive with `python tools/build_fr_region_borders.py regions-5m.geojson.gz`. The builder verifies the source checksum before writing the runtime archive.

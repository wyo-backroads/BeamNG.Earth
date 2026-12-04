`fr_plate_overseas.bin` contains Guadeloupe, Martinique, French Guiana, Réunion, and Mayotte from IGN ADMIN EXPRESS via [Etalab's administrative boundaries dataset](https://www.data.gouv.fr/datasets/contours-administratifs) (ODbL 1.0). The metropolitan departments, including Corsica, use the existing index shared with regional scenery.

Regenerate with `python tools/build_fr_license_plates.py --departments-geojson departements-100m.geojson.gz` and the [2026 100 m department boundaries](https://etalab-datasets.geo.data.gouv.fr/contours-administratifs/2026/geojson/departements-100m.geojson.gz).

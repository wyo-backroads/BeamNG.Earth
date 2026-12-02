# French storefront commune index

`fr_business_communes.bin` and `fr_business_communes.json` contain the
metropolitan commune boundaries, INSEE codes, and place names published by
[Etalab / data.gouv.fr](https://www.data.gouv.fr/datasets/contours-administratifs),
based on IGN ADMIN EXPRESS. The source and this derived dataset are distributed
under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).

The source is the [2026 commune contours, generalized to 100 m](https://etalab-datasets.geo.data.gouv.fr/contours-administratifs/2026/geojson/communes-100m.geojson.gz),
published May 4, 2026. SHA-256 of the compressed source is
`4530cbf87a3af387c2da95935376f74b93eabd0a7595eacc5b7e0ed94a0b3778`.

The index covers mainland France and Corsica. Paris, Lyon, and Marseille use
their municipal polygons. The builder keeps the source's multipart polygons
and holes, stores the contours in the native BNECB index, and normalizes names
to NFC. The source contours are suitable for approximate town labels. At an
ambiguous border, the lookup can leave a storefront unlabeled with a town name.

Rebuild from the compressed source with
`python tools/build_fr_business_communes.py communes-100m.geojson.gz`.

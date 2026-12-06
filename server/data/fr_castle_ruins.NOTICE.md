# French castle ruin evidence

`fr_castle_ruins.json.gz` contains a subset of the French Ministry of Culture's Base Mérimée protected buildings register dated December 3, 2026. The data is distributed under the Etalab Open Licence 2.0. The index supplies names, protected landmark references and approximate coordinates for surviving fortification ruins.

The map's building polygons supply geometry. The index corroborates a castle ruin when its outline shares the location and a name or reference. Mapped parts and explicitly intact sites take precedence.

- [Base Mérimée download](https://www.data.gouv.fr/datasets/immeubles-proteges-au-titre-des-monuments-historiques-2)
- [Etalab Open Licence 2.0](https://www.etalab.gouv.fr/wp-content/uploads/2017/04/ETALAB-Licence-Ouverte-v2.0.pdf)
- Build with `tools/build_fr_landmark_catalogue.py` and pass `--ruin-index server/data/fr_castle_ruins.json.gz`.

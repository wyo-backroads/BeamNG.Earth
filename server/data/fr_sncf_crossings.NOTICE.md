# SNCF Réseau level crossings

`fr_sncf_crossings.json.gz` is an editable derivative of SNCF Réseau's
**Liste des passages à niveau**, distributed under the Open Database License
1.0. © SNCF Réseau. [Dataset and class definitions](https://www.data.gouv.fr/datasets/liste-des-passages-a-niveau/)
· [SNCF data licence](https://data.sncf.com/pages/licence)
· [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/)

The snapshot keeps the SNCF `ID_IF` and WGS84 longitude and latitude for
public motor-vehicle crossings classified 17 or 18 (SAL2), 19 (SAL4), 20
(without gates or automatic lights), or 21 (SAL0 lights without gates).
Class 00 identifies additional railway lines of the same crossing. The compiler
also omits manually guarded, private, and pedestrian crossings. SNCF describes
the crossing equipment in the class attachment, and the EPSF guide describes
the SAL half-barrier arrangements. [SNCF class attachment](https://ressources.data.sncf.com/api/explore/v2.1/catalog/datasets/liste-des-passages-a-niveau/attachments/classe_des_pn_xlsx)
· [EPSF level crossing guide, page 8](https://www.sncf-reseau.com/medias-publics/2024-01/epsf_guide-methodeanalyserisquespn.pdf#page=8)

The labelled CSV had 16,878 rows and produced 13,745 crossing locations after
classification and deduplication. Coordinates are rounded to six decimal
places. Candidate IDs with multiple locations or differing protection types are omitted.
Coincident records with the same protection are combined and the lowest
source ID is retained. The inventory supplies crossing locations and protection
types. The road and rail geometry supplies approach and track information for
placement.

The packaged metadata records the CSV SHA-256 and both catalogue timestamps.
SNCF lists the catalogue modification as 24 March 2022 and data processing
as 24 November 2026. Rebuild using `tools/build_fr_sncf_crossings.py` with the
saved labelled CSV and matching SNCF catalogue JSON. [Labelled CSV](https://ressources.data.sncf.com/api/explore/v2.1/catalog/datasets/liste-des-passages-a-niveau/exports/csv?use_labels=true)
· [SNCF catalogue JSON](https://ressources.data.sncf.com/api/explore/v2.1/catalog/datasets/liste-des-passages-a-niveau)

# French surveyed speed signs

The Délégation à la sécurité routière of France's Ministry of the Interior publishes the source under the Etalab Open Licence 2.0. The November 2025 snapshot covers surveyed roads in 86 departments. [Official dataset, licence and methodology](https://www.data.gouv.fr/datasets/donnees-de-signalisation-routiere-determinant-la-vitesse-maximale-autorisee)

The packed file contains 225,613 candidate signs, including 54,601 with a `RAPPEL` plate. It keeps unconditional B14 signs and exact `M9z` `RAPPEL` supplements. Other supplements and rounded coordinates with conflicting sign descriptions are excluded. The published coordinates are estimates at four decimal places. A sign renders only where newer map data identifies a unique one-way carriageway, agrees on its posted limit, and supports a clear verge. The estimated location may shift to fit that verge.

Run `python tools/build_fr_speed_survey.py signalisation-vma-112025.zip` to rebuild the file. The input SHA-256 is `96f9e0648c10dcdaa390c518167f49b14a26fb1a44100f5d2003c82063da055d`. [Official source archive](https://static.data.gouv.fr/resources/donnees-de-signalisation-routiere-determinant-la-vitesse-maximale-autorisee/20260311-162358/signalisation-vma-112025.zip)

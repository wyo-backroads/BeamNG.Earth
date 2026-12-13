# French destination links and itinerary schemes

The existing green-pole inventory classifies names. For offline ranking, the separate liaison table records each official **directed journey** and its ordered roads. A candidate still needs a valid onward movement through the decision. The table supplies no lane assignment, sign colour, present toll status or observation of a physical sign.

## National scheme

The [arrêté of 16 April 2025, NOR ATDT2509061A](https://www.sdnsd.developpement-durable.gouv.fr/IMG/pdf/joe_20250503_0104_0020-2.pdf), published 3 May 2025, replaced the previous green destinations and green links in article 3. The Ministry published its [liaison table](https://www.sdnsd.developpement-durable.gouv.fr/tableau-des-liaisons-vertes-2025-a1496.html) on 25 July 2025. The input is the associated [102-page Annex 2](https://www.sdnsd.developpement-durable.gouv.fr/IMG/pdf/annexe2_liaisons_vertes_vf.pdf), SHA-256 `af358d813cc509e1823378f320343e794ab95e2b360c973d45928a0fb0f42089`. The source check on 13 December 2026 excluded the older map and GIS layers. Their age makes them unsuitable for current movement-level guidance.

Source attribution applies to the derived table and the local decisions below. Ministère chargé des transports, SDNSD and SDSDI, [Licence Ouverte 2.0](https://www.sdnsd.developpement-durable.gouv.fr/mentions-legales-a1489.html). This project extracts, normalizes and filters the data.

The format 1 inventory retains both printed endpoints, the class, the text of the itinerary and notes, and separate runs of consecutive route references. For example, `p019-14` means page 19 and the 14th class row on that page, counting from one. The table contains 4,982 class rows, 4,979 with itinerary text. Three incomplete rows remain visible in the inventory. A conservative 3,258 rows qualify for ranking. Truncated or derived links, restricted sections and unrecognized qualifications need additional location evidence. A route number inside a junction annotation cannot supply a leg.

## Applicability

Use `fr_liaisons.support(name, refs, origin=None)` in the offline builder after resolving connectivity and permitted turns. Supply the ordered references encountered on a proven path, with an independently established origin if known. The policy accepts a contiguous ordered match. It collapses repeated observations of one road and preserves later returns to that number. Unknown intervening streets break a run. D and M numbers repeat across areas and require an origin. The preferable record has the fewest remaining reference transitions, then stable page order. One annex can contribute at most one ranking signal per candidate.

- Caen to Le Havre uses A13, A29, N1029, A29, A131, N282 and D6015 in row `p019-14`. The return journey has its own row `p049-11`.
- Caen to Paris uses A13 in `p019-17`. The Paris to Caen row `p072-13` has an A12 junction qualification. It is retained and withheld from unrestricted ranking.
- A single A13 match can support both Caen and Paris as possible controls. The directed road graph and downstream evidence must distinguish the branches before ranking. Never select the branch from the bearing of the ramp. The record origin describes the ministry itinerary and can differ from the driver's location.

## Local route schemes and amendments

The [A13 decisions](https://www.sdnsd.developpement-durable.gouv.fr/decisions-a13-r264.html) and [A29 decisions](https://www.sdnsd.developpement-durable.gouv.fr/decisions-a29-r294.html) are geographically scoped. The document dates in the data come from the decisions themselves.

- [Pont-Audemer, NC 2020-18](https://www.sdnsd.developpement-durable.gouv.fr/IMG/pdf/200811__a13_pont-audemer_sdsdi_avis-igr_et_pj.pdf), 11 August 2020, approves changes for Pont-Audemer Est and Pont-Audemer Centre subject to retaining Brionne on A13 exit 26 in the Paris to Caen direction. The helper `scheme_support` requires the exact road, established exit, both directional controls and destination for that condition. The current A13 decision at that exit already carries Brionne. The approval provides no basis for transplanting these legends to exit 28.
- [Heudebouville, NCVL 2023-60-2](https://www.sdnsd.developpement-durable.gouv.fr/IMG/pdf/240224__a13_heudebouville_sdsdi_decision_approbation_igr_signefa.pdf), 22 February 2024, concerns its local half-interchange and a correction to PA de la Fringale. The letter supplies no applicable Beuzeville legend.
- The Ministry's [A13 sheets](https://www.sdnsd.developpement-durable.gouv.fr/fiches-itineraires-r265.html) for e23–e28, e28–e29 and e28.1 and the [A29 sheets](https://www.sdnsd.developpement-durable.gouv.fr/fiches-itineraires-r295.html) of 1994, 1997 and 2005 linked to expired Resana shares on the check date. This includes the [15 September 1994 A13 sheet](https://www.sdnsd.developpement-durable.gouv.fr/fi_a13_19940915_e28-e29-a689.html). The 2011 A13/A14/A131/A132 decision and 2014 A29/A150/A151 decision links also reported expiry. No historical legend from those files was accepted as a current instruction. The 2014 A29 e8–A151 listing is for a different section. A reviewed replacement sheet with current interchange scope would allow a more specific check.

## Reproduction

Use the pinned PDF saved locally. The offline importer used PyMuPDF 1.26.6. The game and ordinary motorway catalogue builds read only generated data and need no PDF tools or network requests.

```sh
python tools/build_fr_liaisons.py /path/to/annexe2_liaisons_vertes_vf.pdf
python tools/run_tests.py test_fr_liaisons --par 1
```

The builder rejects an unknown PDF before parsing it. On a new revision, review the printed cell boundaries, dates and local amendments, update the input pins and regression expectations, then regenerate the downstream motorway plans. It reads class anchors and individual glyph positions because long titles can otherwise swallow a road number from the next column. The two local decision summaries are attributed transcriptions in the builder. The script writes deterministic JSON in a gzip member with no timestamp or path. The index is loaded once per offline process. The sign plans carry the selected evidence, so this policy introduces no gameplay document lookups.

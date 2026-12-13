# Directed destination planning

## Rebuild and inspect

Use the normal trusted French national sign-builder passes for the same
extract. The optional movement supplement supplies the additional access
checks, changed tags and sign relations. A production rebuild should include
it. For a regional road index, load the combined priority network with its
boundary overlap. The build process resolves whole directed movements before
writing spatial cells. A tile edge never terminates a search.

```sh
python tools/build_fr_decisions.py \
    --ways "$WAYS" --nodes "$NODES" --country-bands "$COUNTRIES" \
    --snapshot "$EXTRACT_URL" --rules "$RULES" --schemes \
    --overture "$PROVIDER_INDEX" --network "$REGIONAL_INDEX" \
    --out "$CATALOGUE" --report "$REPORT"
python tools/run_tests.py test_direction_resolver --par 1
```

Omit `--overture` or `--network` to measure the corresponding contribution.
Missing regional coverage leaves that lookup unresolved. To expand regional
coverage, rebuild merged inputs before cataloguing. A route crossing the
actual edge of the extract can still run out of usable evidence.

Interpret the result at the level of an incoming way, travel direction,
junction node and outgoing way. Branches carry the displayed words, route,
source category, confidence and provenance. The provenance record points
to the source observation and revision. For inferred labels inspect the
path, original wording, intermediate movements, and official itinerary when
available. The short connector case uses the branch path and `onward_way`.
The independent row field `lane_confidence` governs lane-specific claims.
A source decision, a selected legend and a packed sign are distinct stages.
Consult [the navigation replay](FRENCH_NAVIGATION_REPLAY.md) for delivery checks.

## How France selects a destination

1. Establish legal movements using the directed sign graph and passenger-car
   permissions. The offline builder joins exact graph nodes, including forks
   within a way. It never infers a join from proximity or a ramp heading.
2. Prefer reviewed records, then scoped sign relations, mapped directional
   labels and matched provider rules. A relation needs a unique incoming way,
   junction and outgoing way. Keep wording order. Equivalent spellings use the
   existing French aliases. Use the latest revision of the same source record.
   Retain conflicting alternatives and mark disjoint same-priority observations
   unresolved. Preserve superseded destination tags from the movement supplement
   and overlapping provider records. Duplicate feeds get no extra votes.
3. Keep directly supported short connector wording with inferred confidence.
   For longer traces, commit to the selected branch first. Follow a single
   legal exit from each connector, then the unique major carriageway carrying
   the same route. Stop at missing geometry, a return path, an unresolved
   crossing, an ambiguous fork or a change of route. Search at most 55 km
   and 128 legs to the first sign. Use the same bounded horizon beyond that
   sign to test persistence independently of the upstream starting distance.
   These are work limits for reproducible offline indexing.
4. Use whole-carriageway legends for downstream transfer. Reject words sent
   to an earlier competing exit. Among French control destinations on the
   first usable sign, prefer agreement at intermediate forks, continued
   presence on successive different legends, an applicable directional
   liaison, then original order. A proven opposite control can identify the
   origin of a liaison. The official record ranks candidates after the
   movement has been established. Keep only a distinguishing control.
5. A regional fallback matches both edges by way at the same junction in
   the existing public road graph. Run edge-cost Dijkstra from each legal
   first movement to indexed city, town or village access nodes. Traverse
   connector lanes, circulating lanes and public through roads down to
   unclassified. Exclude another separated mainline journey, residential
   shortcuts, access barriers and turns rejected by that graph. Cap work
   at 4,096 settled edges and 15,000 weighted metres per arm for local exits.
   Ignore targets within 120 m and paths costing more than 2.25 times the
   direct distance with a 480 m allowance for nearby access loops. Direct
   distance only screens detours. Require the competing arm to cost more
   than 106% of the chosen path plus 120 m, consistent with the local
   planner's margin. Prefer towns and cities over villages, then lower cost.
6. Freeze the observed controls before applying any continuity additions.
   When an upstream mapped or reviewed town and a downstream signed movement
   agree, carry one control across blank through arms on that directed route.
   Limit candidates to French green destinations and regionally indexed
   towns and cities. Stop at conflicting or ineligible decisions. Prefer the
   shortest supported interval, then the earlier upstream label. Record both
   anchors and the exact continuation. For example, an airport exit can offer
   a shorter route to a town while the signed town exit is farther along the
   motorway. This rule keeps the airport wording and continues town guidance
   on the through road to the signed exit.
7. Audit the intermediate choices against the assembled catalogue. Inspect
   `continuity_gaps` for any absent, ineligible or differently labelled
   movement. These counts describe individual path checks. They do not
   guarantee delivery, visibility or continuity beyond the indexed route.

## Reuse in another country

`tools/direction_resolver.py` supplies evidence reconciliation, a directed
corridor walk and bounded access paths. An adapter supplies comparable
revision keys per record, local name normalization, turn and access policy,
road hierarchy, legal continuations, local goal types and ranking.
`tools/fr_corridor_resolver.py` is the French adapter. It integrates
`build_fr_decisions.Graph` and the regional
`build_fr_local_directions.Graph`. The French motorway catalogue has two
outgoing arms. Regional routing primitives accept multiple competing arms
and directed roundabout edges. Existing multi-arm and roundabout builders
retain their own discovery and placement behavior. Keep these searches in
data preparation. The game reads the resulting destination plans.

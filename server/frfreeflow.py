"""Directed payment information for active, documented French free-flow sections.

IISR 5 (04/09/2025), article 74-1 §2 and annex p.86 define the order and
registers. Distances below are working spacings, not statutory distances.
The bundled Geofabrik inventory is dated 12 December 2026. No wall clock,
network queries or inference of operator from nearby road names.
"""
from dataclasses import replace
from datetime import date

import numpy as np

import dnp
import euguardrails
import exitsigns
import frtolls
import frtollsource
import geotiles
import signplacement
import signroads


ERA = date(2026, 12, 12)
REACH = 420.
MARGIN = 135.


def operator(tags, era=ERA):
    """Only operators with verified badge, Nirio and online payment in this era."""
    if not frtollsource.public(tags) or any(tags.get(k) == 'yes' for k in ('disused', 'construction')):
        return None
    try:
        for key, opening in (('start_date', True), ('end_date', False)):
            if tags.get(key):
                boundary = date.fromisoformat(tags[key])
                if (era < boundary) == opening:
                    return None
    except (TypeError, ValueError):
        return None
    route = ''.join(str(tags.get('highway:ref', '')).upper().split())
    name = str(tags.get('operator', '')).strip().upper()
    # Sanef's temporary A14 exemption (vehicle, weekday and direction dependent)
    # cannot be resolved by a static board. Retain the neutral reader there.
    if name in ('SAPN', 'SANEF') and route in ('A13', 'A14'):
        if route == 'A14' and era >= date(2026, 11, 16):
            return None
        if date(2025, 9, 4) <= era <= ERA:
            return 'sanef.com'
    if name == 'ALIAE' and route == 'A79' and date(2025, 9, 4) <= era <= ERA:
        return 'paiement.aliae.com'
    return None


def deadline(tags):
    # Existing unnumbered SAPN readers may retain their unbranded deadline.
    # Never project these records along a road as if the route were verified.
    # Sanef also confirms a 72 h deadline on A4. Its local payment method
    # is a terminal, so the Nirio profile is not appropriate on that route.
    route = ''.join(str(tags.get('highway:ref', '')).upper().split())
    known = str(tags.get('operator', '')).upper() in (('SANEF',) if route == 'A4' else ('SAPN', 'SANEF'))
    return bool(operator(tags) or (route in ('', 'A4') and known and frtollsource.public(tags)
                                   and not any(tags.get(k) for k in ('start_date', 'end_date'))))


def _stations(c, normal, reverse, exits, separated):
    import frtollsites as sites

    website = operator(c.tags)
    if not website or c.spec.cls != 'motorway' or not c.spec.oneway or not c.spec.dir or c.fid in separated:
        return
    after = replace(c, spec=c.spec._replace(dir=-c.spec.dir), travel=-c.travel)
    before = list(sites._upstream(c, normal, REACH))
    beyond = list(sites._upstream(after, reverse, REACH))

    def at(distance):
        downstream = distance > 0
        station = sites._advance_station(after if downstream else c, beyond if downstream else before,
                                         abs(distance), (), numbered=True, separated=separated)
        if station is None:
            return None
        q, travel, spec, lanes = station
        if spec.cls != 'motorway' or spec.link != c.spec.link:
            return None
        if downstream:
            # Reverse the lateral offsets as well as the travel direction.
            return q, -travel, spec._replace(dir=-spec.dir), tuple(replace(l, x=-l.x) for l in reversed(lanes))
        return station

    if c.spec.link:
        # A ramp is an exit only if the start diverges from a through motorway.
        # Refuse entry links and connectors with a through motorway at both ends.
        start, end = c.line[::c.spec.dir, :2][[0, -1]]
        if (any(sites._at_end(exits, start)) and not any(sites._at_end(exits, end)) and
                (station := at(55.)) is not None):
            yield frtolls.ApproachProfile('c65c'), station
        return

    def choices(distance, station):
        # Both spacings survive a 30 m move away from a barrier or steep ground.
        yield station
        for step in (-30., 30.):
            if (other := at(distance + step)) is not None:
                yield other

    # Keep a pair on one uninterrupted directed section. When a junction
    # prevents straddling the reader, put both on the same verified side.
    for first, second in ((-310., 175.), (145., 385.), (-385., -165.)):
        a, b = at(first), at(second)
        if a is not None and b is not None:
            for mode, distance, station in (('c65a', first, a), ('c65b', second, b)):
                for option in choices(distance, station):
                    yield frtolls.ApproachProfile(mode, legend=website), option
            break
    # Operator-specific information only at Sanef's documented camera portals,
    # never at arbitrary road cameras, speed enforcement points or other operators.
    if website == 'sanef.com' and (station := at(-85.)) is not None:
        yield frtolls.ApproachProfile('video', legend='sanef'), station


def _project(frame, context, left_hand, anchors):
    import frtollsites as sites

    x, y = np.asarray([row[:2] for row in anchors]).T
    lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
    points = np.column_stack((lon, lat))
    # Use the road context's bounded, frame-specific neighbour cache. Keep
    # only the directed station candidates and outlines, never terrain, guide
    # reservations or visibility from an earlier requesting tile.
    cache = None
    if isinstance(context, signroads.Context):
        owner = context.pavements(frame, points, left_hand, REACH + MARGIN)
        cache = owner.plans
        key = ('fr-free-flow', tuple((str(row[4]), operator(row[3])) for row in anchors))
        if key in cache:
            return cache[key]
    roads = sites._toll_pavements(context, frame, points, left_hand, REACH + MARGIN, paint=False)
    if not roads:
        return (), None
    crossings = sites._crossings(anchors, roads, required_kind='toll_gantry')
    if not crossings:
        return (), None
    spans = sites._approach_spans(frame, context, points, REACH + MARGIN, left_hand)
    separated = {fid for fid, *_ in spans}
    normal = sites._approach_ends(roads, spans)
    reverse = sites._approach_ends((fid, spec._replace(dir=-(spec.dir or 0)), line, width)
                                   for rows in (roads, spans) for fid, spec, line, width in rows)
    exits = {key: [item for item in values if item[1].cls == 'motorway' and not item[1].link]
             for key, values in normal[1].items()}
    projections = [(c.id, profile, station) for c in crossings
                   for profile, station in _stations(c, normal, reverse, exits, separated)]
    result = projections, signplacement.Context(exitsigns._outlines(roads))
    if cache is not None:
        cache[key] = result
    return result


def layout(md, frame, box, elev, context, chunks, left_hand, blocked):
    from dem import DemUnavailable
    import frtollsites as sites
    import revisit

    if left_hand:
        return [], []
    spread = np.asarray((-1., -1., 1., 1.))
    area = np.asarray(box) + MARGIN * spread
    anchors = [node for node in frtollsource.gantries(frame, area + REACH * spread) if operator(node[3])]
    if not anchors:
        return [], []
    options, pavement = _project(frame, context, left_hand, anchors)
    projections = [row for row in options if geotiles.box_owns(area, *row[2][0])]
    if not projections:
        return [], []
    barriers = sites._mapped_barriers(md, frame, anchors, search_box=area + 45. * spread)
    output, peers, placed = [], [], []
    handled = set()
    for node_id, profile, (q, travel, spec, lanes) in projections:
        if exitsigns._on_deck(q, chunks, spec.width / 2.):
            continue
        ident = f'gantry:{node_id}:{profile.mode}'
        if ident in handled:
            continue
        try:
            sign = sites._advance_shoulder(frame, elev, ident, q, travel, spec, lanes, pavement, barriers,
                                           chunks, profile=profile)
        except DemUnavailable:
            revisit.fault(here=True)
            continue
        if sign is None or blocked(sign) or euguardrails.country_at(frame, sign.centre) != 'FR':
            continue
        conflict = sites._guide_conflict(sign, peers) or any(
            dnp.dot(sign.travel, p['travel']) > .85 and
            dnp.norm(np.subtract(sign.centre[:2], p['centre'][:2])) < 65. for p in peers)
        handled.add(ident)
        descriptor = sites._advance_descriptor(sign)
        peers.append(descriptor)
        if not conflict:
            placed.append(descriptor)
            if geotiles.box_owns(box, *sign.centre[:2]):
                output.append(sign)
    return output, placed

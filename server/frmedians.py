"""Physical separation on French town roads, divided motorways and opposing connectors."""

from collections import defaultdict
import os

import numpy as np

import dnp
import frrouterefs
import furniture
import roads


# Restart override for comparing the same road tiles. Mapped objects use their own path.
INFER = os.environ.get('BNE_FR_FORCE_MOTORWAY_MEDIANS', 'on').lower() not in {'off','false','0'}
VERSION = 'fr-medians-9-speed-tapers-' + ('on' if INFER else 'off')
CLASSES = {'trunk', 'primary', 'secondary', 'tertiary'}
PAIR_MIN_M = 18.
PAIR_GAP_M = (1.0, 16.)
RESERVE_MARGIN_M = 2.5


def _eligible(spec):
    speed = spec.kmh
    return (spec.cls in CLASSES and spec.kind == 'paved' and not spec.link and not spec.mountain
            and ((speed is None and spec.urban) or (speed is not None and 20. <= speed <= 70.)))


def _identity(feature, i):
    attributes = feature.attrs
    name = ' '.join(str(attributes['name'][i]).casefold().split()) if 'name' in attributes else ''
    refs = frrouterefs.compact([str(attributes[key][i]) for key in ('osm_ref', 'ref') if key in attributes])
    return ({('name', name)} if name not in ('', 'none', 'nan') else set()) | {('ref', ref) for ref in refs}


def paired_index(paths, seen, excluded):
    """Index opposed carriageways that have a shared mapped route or street name."""
    identities, groups = {}, defaultdict(list)
    for fid, spec, line, _ in paths:
        if (fid in excluded or fid not in seen or not _eligible(spec) or not spec.oneway or spec.dir not in (-1, 1)
                or len(line) < 2 or spec.width < max(2.9, 2.6*(spec.lanes or 1))):
            continue
        if fid not in identities:
            identities[fid] = _identity(*seen[fid][:2])
        mapped = identities[fid]
        if not mapped:
            continue
        lo, hi = line[:, :2].min(0), line[:, :2].max(0)
        row = fid, spec, line, lo, hi
        for token in mapped:
            groups[token].append(row)
    return identities, groups


def paired_bands(fid, spec, pts, index):
    """Check the actual pavement gap, directions and running levels along each curb."""
    import roads

    identities, groups = index
    tokens = identities.get(fid)
    if not tokens:
        return []
    bounds = np.r_[pts[:, :2].min(0)-30., pts[:, :2].max(0)+30.]
    adjacent = {id(row): row for token in sorted(tokens) for row in groups[token]
                if row[0] != fid and np.all(row[3] <= bounds[2:]) and np.all(row[4] >= bounds[:2])}
    if not adjacent:
        return []
    points = roads.densify(pts, spacing=2.0)
    if len(points) < 2:
        return []
    arc = furniture._arclen(points)
    _, tangent = furniture._at(points, arc)
    direction = spec.dir*tangent
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    gap = np.full(len(points), np.inf)
    for _, other, line, _, _ in adjacent.values():
        beside, other_tangent = furniture._at(line, furniture._project(line, points[:, :2]))
        delta = beside[:, :2]-points[:, :2]
        width = dnp.vecdot(delta, normal) - (spec.width+other.width)/2.
        valid = ((dnp.vecdot(direction, other_tangent)*other.dir <= -.93)
                 & (np.abs(dnp.vecdot(delta, direction)) <= 1.)
                 & (np.abs(points[:, 2]-beside[:, 2]) <= .85)
                 & (PAIR_GAP_M[0] <= width) & (width <= PAIR_GAP_M[1]))
        gap[valid] = np.minimum(gap[valid], width[valid])
    runs = []
    sections = np.flatnonzero(np.diff(np.r_[False, np.isfinite(gap), False])).reshape(-1, 2)
    for a, b in sections:
        if arc[b-1]-arc[a] < PAIR_MIN_M:
            continue
        widths = gap[a:b]
        band = min(roads.MEDIAN_CURB_W, widths.min()/2.-.17)
        if widths.max() <= roads.MEDIAN_SLAB_M:
            band = widths.min()/2.-.17
        run = roads.offset_polyline(points[a:b], spec.dir*(spec.width/2.+band/2.))
        runs.append((band, run))
    return runs


def reserve_width(spec, feature, i, tags):
    """A physical OSM divider on a measured two-lane road can be rendered in place."""
    import roads

    if (not _eligible(spec) or spec.oneway or spec.lanes != 2 or spec.median
            or not tags or tags.get('divider') != 'median'
            or roads._osm(feature, 'lanes', i, 2., 2.) != 2.
            or roads.parking_width(spec) > .01 or abs(roads.driving_offset(spec)) > .04):
        return 0.
    # The tag must describe this whole source section, rather than just one
    # way in an Overture segment assembled from several ways.
    parts = roads.lane_tag_parts(feature, i)
    if (len(parts) != 1 or parts[0][2] is None or parts[0][0] > .001 or parts[0][1] < .999
            or (parts[0][3] or {}).get('divider') != 'median'):
        return 0.
    if any(tags.get(key) for key in ('placement', 'placement:forward', 'placement:backward', 'turn:lanes',
                                    'turn:lanes:forward', 'turn:lanes:backward', 'turn:lanes:both_ways',
                                    'bus:lanes', 'bus:lanes:forward', 'bus:lanes:backward', 'psv:lanes', 'busway')):
        return 0.
    if any(str(tags.get(key, expected)) != expected for key, expected in (
            ('lanes:forward', '1'), ('lanes:backward', '1'), ('lanes:both_ways', '0'))):
        return 0.
    mapped = roads._osm(feature, 'width', i, 6.8, 12.)
    if mapped is None:
        return 0.
    drive, count = roads.lane_layout(spec)
    width = min(.80, mapped-6.2, drive-6.2)
    return width if count == 2 and width >= .60 else 0.


def french_sections(frame, run, width, index):
    """A raised band's full footprint must stay in France when border data is available."""
    import roads

    points = roads.densify(run, spacing=2.)
    if len(points) < 2:
        return []
    sides = [roads.offset_polyline(points, side*width/2.) for side in (-1, 1)]
    xy = np.vstack((points, *sides))[:, :2]
    lat, lon, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.)
    covered = np.asarray(index.codes_at(np.c_[lat, lon])) == 'FR'
    return roads._runs_outside(points, ~covered.reshape(3, len(points)).all(axis=0))


# Synthetic shoulders can overlap on tightly paired connectors. Keep the complete
# running width, the 11 cm half-stripe and a margin on each side of the stock wall.
LINK_EDGE_KEEP_M = .15
LINK_MAX_GAP_M = 4.0   # concrete range in the French median style table
SPLIT_PITCH_M = 2.7    # 10% overlap on the source axis to absorb outside-bend stretch


# Rendering-only subclasses keep the exact Spec tuple layout. Never feed them
# back to the route graph, grading or bridge solver.
class CorridorSpec(roads.Spec):
    refs = ()
    restricted = False
    express = False
    layer_id = None


class ProtectedSpec(CorridorSpec):
    forward = 1


class ForwardPair(ProtectedSpec):
    forward = 2


def protected_link(spec):
    return isinstance(spec, ProtectedSpec)


def divider_offset(spec, left_hand=False):
    """Keep a DBA, centre stripes and both directions on the same lane grid."""
    import roadpairs
    if protected_link(spec):
        return roadpairs.reserve_offset(spec.width, spec.lanes, spec.forward, 1.6, left_hand)
    return 0.


def _nodes(f, i):
    rule = f.rules.get('connectors')
    return rule.for_feature(i) if rule is not None else ()


def _arms(seen, candidates):
    # Overture connectors are stable across clipped cells and OSM way changes.
    wanted = {n for fid in candidates for n, a, _ in _nodes(*seen[fid][:2]) if a in (0., 1.)}
    result = defaultdict(list)
    if wanted:
        for fid, (f, i, sp) in seen.items():
            for node, a, _ in _nodes(f, i):
                if node in wanted and fid not in candidates:
                    result[node].append((1-2*a)*sp.dir if sp is not None and sp.oneway and sp.link
                                        and sp.cls in ('motorway','trunk') and sp.dir else 0)
    return result


def _field(f, i, key):
    col = f.attrs.get(key)
    return str(col[i]).strip().lower() if col is not None else ''


def _reserve(sp, f, i, arms):
    import roadlanes
    if sp.lanes not in (2, 3) or roads.has_sidewalks(sp) or abs(roads.driving_offset(sp)) > .04:
        return None
    parts = roads.lane_tag_parts(f, i)
    tags = [(item[3] or {}) for item in parts] or [{}]
    if any(str(t.get('lanes:both_ways', '0')) != '0' or
           any(t.get(key) for key in ('placement', 'placement:forward', 'placement:backward',
                                      'turn:lanes', 'turn:lanes:forward', 'turn:lanes:backward',
                                      'turn:lanes:both_ways', 'bus:lanes', 'busway')) for t in tags):
        return None
    nodes = list(_nodes(f, i))
    # A mid-link access is a local opening. A partial connector list, on the
    # other hand, cannot establish the extent of a bidirectional section.
    if any(.001 < a < .999 for n, a, b in nodes) and not {0., 1.} <= {a for n, a, b in nodes}:
        return None
    measured = roads._osm(f, 'width', i)
    width = min(sp.width, measured) if measured else sp.width
    if width < (8.2 if sp.lanes == 2 else 11.6):
        return None
    physically_split = all(t.get('divider') in ('barrier', 'median') for t in tags)
    if physically_split and parts and (parts[0][0] > .001 or parts[-1][1] < .999):
        return None
    if not physically_split:
        # The caller follows unbranched link continuations to a confirmed
        # split into an incoming and an outgoing one-way carriageway.
        if (not sp.link or sp.cls not in ('motorway','trunk') or sp.lanes != 2 or width < 10.
                or any(t.get('divider') for t in tags)):
            return None
    elif measured is None and not sp.link:
        return None
    # Count the complement of a partially tagged 2+1, but never adopt the
    # lane-count helper's default direction on contradictory or absent data.
    counts = set()
    for t in tags:
        fwd, bwd, _ = roadlanes.directions(sp.lanes, t)
        if (sp.lanes == 3 and not ('lanes:forward' in t or 'lanes:backward' in t)
                or any(key in t and roadlanes.count(t[key]) != n
                       for key, n in [('lanes:forward', fwd), ('lanes:backward', bwd)])):
            return None
        counts.add(fwd)
    if len(counts) != 1:
        return None
    spec = (ForwardPair if 2 in counts else ProtectedSpec)(*sp)
    spec.end_nodes = {n for n, a, _ in nodes if a in (0., 1.)}
    spec.split_nodes = {n for n in spec.end_nodes if sorted(arms.get(n, ())) == [-1, 1]}
    spec.confirmed = physically_split or (sp.cls == 'motorway' and bool(spec.split_nodes))
    return spec


def _restricted(f, i):
    return (_field(f, i, 'osm_barrier') in ('toll_booth','gate')
            or _field(f, i, 'osm_highway') == 'toll_gantry'
            or _field(f, i, 'subclass') in ('toll_plaza', 'toll_booth'))


def _shared_specs(seen, candidates):
    """Only a degree-two connector may carry split evidence into the next source section."""
    if not INFER or not candidates:
        return {}
    arms = _arms(seen, candidates)
    specs, ends = {}, defaultdict(list)
    for fid in sorted(candidates):
        f, i, sp = seen[fid]
        if _restricted(f, i):
            continue
        spec = _reserve(sp, f, i, arms)
        if spec is None:
            continue
        specs[fid] = spec
        for n in sorted(spec.end_nodes):
            ends[n].append(fid)
    known = {fid for fid, spec in specs.items() if spec.confirmed}
    pending = sorted(known)
    while pending:
        fid = pending.pop()
        sp = specs[fid]
        if not sp.link or sp.lanes != 2:
            continue
        for n in sorted(sp.end_nodes):
            if len(ends[n]) != 2 or arms.get(n):
                continue
            for peer in ends[n]:
                if peer not in known:
                    known.add(peer)
                    pending.append(peer)
    return {fid: specs[fid] for fid in sorted(known)}


def category(sp):
    if sp is None or sp.kind != 'paved' or getattr(sp, 'restricted', False) or roads.has_sidewalks(sp):
        return 'C'
    if protected_link(sp):
        return 'B' if sp.link else 'A'
    if not sp.oneway or not sp.dir:
        return 'C'
    if sp.link:
        return 'B' if sp.cls in ('motorway','trunk') else 'C'
    if sp.cls in ('motorway','trunk') or getattr(sp, 'express', False):
        return 'A'
    if sp.cls in ('primary','secondary') and ((sp.kmh or 0.) >= roads.NO_WALK_KMH
            or (sp.median and (sp.kmh or 0.) >= 70. and not sp.urban)):
        return 'B'
    return 'C'


def compatible(a, b):
    if a.link != b.link or (a.link and a.cls != b.cls and not (a.median or b.median)):
        return False
    if a.cls != b.cls and not {a.cls, b.cls} <= {'motorway', 'trunk'}:
        return False
    refs, other = getattr(a, 'refs', ()), getattr(b, 'refs', ())
    if refs and other and not set(refs).intersection(other):
        # Geometry can infer an apparent median between unrelated roads.
        # Conflicting numbers in the same network outweigh this estimate.
        # Different networks (e.g. E and A) can share one carriageway.
        if not (a.median or b.median) or {v[0] for v in refs if v}.intersection(v[0] for v in other if v):
            return False
    x, y = getattr(a, 'layer_id', None), getattr(b, 'layer_id', None)
    return x is None or y is None or x == y


def context(paths, seen):
    """Bounded source evidence for the renderer. Avoid global route searches or identities based on name alone."""
    import franceroads
    import frrouteinfo
    import railtags
    candidates = {fid for fid, sp, *_ in paths if not sp.oneway and sp.cls in ('motorway','trunk','primary','secondary')
                  and sp.kind == 'paved' and sp.france and fid in seen and sp.lanes in (2,3) and sp.width >= 8.2}
    # Include the sources already in the tile halo, even if a continuation
    # starts just beyond the clipped drawing area.
    if candidates:
        candidates.update(fid for fid, (_, _, sp) in seen.items()
                          if sp and not sp.oneway and sp.link and sp.cls in ('motorway','trunk')
                          and sp.kind == 'paved' and sp.france and sp.lanes == 2 and sp.width >= 10.)
    reserves = _shared_specs(seen, candidates)
    out, shared = [], {}
    for original in paths:
        fid, sp, p, lon = original
        if (fid not in seen or not franceroads.enabled(sp) or sp.kind != 'paved'
                or sp.cls not in ('motorway','trunk','primary','secondary') or not (sp.oneway or fid in candidates)):
            out.append(original)
            continue
        f, i = seen[fid][:2]
        restricted = _restricted(f, i)
        choice = reserves.get(fid)
        spec = choice or CorridorSpec(*sp)
        way = railtags.way_id(_field(f, i, 'src_record'))
        evidence = frrouteinfo.expressways().get(int(way)) if way and sp.cls in ('primary','secondary','trunk') else None
        refs = [v for k,v in _identity(f, i) if k == 'ref']
        if not refs and evidence:
            refs = frrouterefs.compact(evidence[0])
        spec.refs = tuple(sorted(refs))
        spec.restricted = restricted
        flags = [_field(f, i, k) for k in ('osm_motorroad', 'osm_expressway', 'motorroad', 'expressway')]
        spec.express = any(x in frrouteinfo.YES for x in flags) if any(flags) else evidence is not None
        spec.layer_id = roads._osm(f, 'layer', i)
        if choice is not None:
            shared[fid] = spec
        out.append((fid, spec, p, lon))
    # At one-to-two transitions the pair can be shorter than an independent
    # motorway run. Only mark the two branches of a verified split: exactly
    # one incoming and one outgoing one-way arm, with no other access.
    split_nodes = {node for sp in shared.values() for node in sp.split_nodes}
    if split_nodes:
        for fid, spec, *_ in out:
            if isinstance(spec, CorridorSpec) and spec.link and spec.oneway and fid in seen:
                spec.split_branch = any(n in split_nodes and a in (0., 1.) for n, a, _ in _nodes(*seen[fid][:2]))
    _external_merges(out)
    _outside_lane(out, seen, shared)
    _compact_mainline(out, seen, shared)
    return _paired_layout(out, seen, shared), shared


def _external_merges(paths):
    """Confirm which end of a ramp leaves or joins the *outside* of a through pair."""
    if not any(isinstance(sp, CorridorSpec) and sp.link and sp.oneway for _, sp, *_ in paths):
        return
    for arms in furniture._arms(paths).values():
        if len(arms) != 3 or any(not isinstance(a[1], CorridorSpec) or not a[1].oneway
                                 or category(a[1]) == 'C' for a in arms):
            continue
        ramps = [a for a in arms if a[1].link]
        if len(ramps) != 1:
            continue
        ramp = ramps[0]
        a, b = [arm for arm in arms if not arm[1].link]
        if (furniture._outbound(a) == furniture._outbound(b) or not compatible(a[1], b[1])
                or dnp.vecdot(a[2], b[2]) > -.95 or max(dnp.norm(arm[3]-ramp[3]) for arm in (a,b)) > .35):
            continue
        outbound = furniture._outbound(ramp)
        u = a[2] if furniture._outbound(a) == outbound else b[2]
        v = ramp[2]
        outer = (u[0]*v[1]-u[1]*v[0]) * (-1. if outbound else 1.)
        if outer > .005 and dnp.vecdot(u, v) > .93:
            spec = ramp[1]
            spec.external_join = getattr(spec, 'external_join', 0) | (256 if ramp[4] else 512)


class OutsideLane(CorridorSpec):
    # No change to the centreline, width, lane count or direction.
    outside_lane = True


def deck_evidence(spec, source):
    """Preserve same-source restrictions across a bridge without carrying ground-only offsets."""
    if not isinstance(source, CorridorSpec):
        return spec
    spec = (type(spec) if isinstance(spec, CorridorSpec) else CorridorSpec)(*spec)
    spec.refs, spec.restricted = source.refs, source.restricted
    spec.express, spec.layer_id = source.express, source.layer_id
    return spec


def deck_auxiliary(parts):
    """A tile may contain only the deck end of a 2/3-lane change.

    Use the complete profiled spans for the same joint and spacing checks
    when the ground part carrying this split lane record is outside the tile.
    """
    if not any(sp.cls == 'motorway' and sp.lanes == 3 and '~lanes' in fid
               for fid, sp, *_ in parts):
        return {}
    paths = [(fid, CorridorSpec(*sp._replace(france=True)), xyz, lon)
             for fid, sp, xyz, lon in parts if len(xyz) >= 2]
    selected = {}
    _outside_lane(paths, None, selected)
    return selected


def _outside_lane(paths, seen, reserved):
    """On a close pair, put an unplaced auxiliary lane on the free side.

    Require a real two-to-three-lane continuity joint, inferred shoulders,
    and a sustained opposing two-lane motorway alongside the wider part.
    A ramp mouth or explicit placement has its own merge plan instead.
    """
    import lanesections
    import roadpairs
    options = [row for row in paths if isinstance(row[1], CorridorSpec) and row[1].cls == 'motorway'
               and row[1].lanes in (2, 3) and category(row[1]) == 'A' and row[1].oneway and not row[1].link
               and abs(row[1].width - row[1].lanes * roads.LANE_W['motorway'] - 2.*roads.SHOULDER_M) < .01]
    if not options:
        return
    # A measured three-lane carriageway can sit beside an overestimated
    # two-lane shoulder. Use the same protected margins for both sides.
    tight = [r for r in paths if isinstance(r[1], CorridorSpec) and r[1].cls == 'motorway'
             and category(r[1]) == 'A' and r[1].lanes == 3 and not r[1].link and r[1].width <= 12.]
    for other in tight:
        for row in options:
            if row[1].lanes == 2 and compatible(row[1], other[1]) and roadpairs.opposing_spacing(
                    (row, other), max_spacing=12., min_run=25.):
                row[1].balance_inner = True
    if len(options) < 3 or not any(sp.lanes == 3 for _, sp, *_ in options):
        return
    eligible = set()
    for fid, sp, *_ in options:
        if seen is None:
            # Only a generated lane section with the exact default deck
            # width can inherit the asymmetric layout without ground tags.
            if sp.lanes == 2 or '~lanes' in fid:
                eligible.add(fid)
            continue
        f, i = seen[fid][:2]
        if (roads._osm(f, 'width', i) is None and roads.mapped_rule_width(f, i) is None
                and not (lanesections.profile(f, i) or {}).get('extra')
                and not any((tags or {}).get(key) for *_, tags in roads.lane_tag_parts(f, i)
                            for key in ('placement', 'placement:forward', 'placement:backward'))):
            eligible.add(fid)
    selected = set()
    for arms in furniture._arms(paths).values():
        if seen is None and len(arms) == 3:
            # The other end of a lane section on a deck may be the
            # actual outside lane gain (or drop). Require 2 + 1 = 3,
            # compatible traffic flow and the single lane on the right.
            branch, main, wide = sorted(arms, key=lambda a: a[1].lanes or 0)
            u, v = main[2], branch[2]
            side = (u[0]*v[1] - u[1]*v[0]) * (-1 if furniture._outbound(main) else 1)
            if (branch[1].lanes != 1 or not branch[1].oneway or not branch[1].dir
                    or furniture._outbound(branch) != furniture._outbound(main)
                    or side <= .01 or dnp.vecdot(u, v) < .90):
                continue
            arms = [main, wide]
        if len(arms) != 2 or not all(a[0] in eligible for a in arms):
            continue
        small, large = sorted(arms, key=lambda a: a[1].lanes)
        if (small[1].lanes != 2 or large[1].lanes != 3 or furniture._outbound(small) == furniture._outbound(large)
                or dnp.vecdot(small[2], large[2]) > -.96 or dnp.norm(small[3]-large[3]) > .5):
            continue
        peers = [r for r in options if r[0] == large[0] or
                 (r[0] != small[0] and r[1].lanes == 2 and compatible(r[1], large[1]))]
        spacing = roadpairs.opposing_spacing(peers, max_spacing=11., min_run=25.)
        if 9. <= spacing.get(large[0], 0.) < 11.:
            selected.update((small[0], large[0]))
    for k, (fid, spec, path, lon) in enumerate(paths):
        if fid in selected:
            paired = OutsideLane(*spec)
            paired.__dict__.update(spec.__dict__)
            paths[k] = (fid, paired, path, lon)
            reserved[fid] = paired


class CompactThree(CorridorSpec):
    # Three 3.3 m running lanes, on the same physical pavement. The
    # median edge stays close to the inner line of a two-lane motorway.
    compact_three = True
    balance_inner = True


def _compact_mainline(paths, seen, reserved):
    """Reconcile unplaced, inferred 3-lane sections with an actual opposing road.

    A symmetric 13–18 m estimate can paint running lanes on top of each
    other. Use only a sustained opposing pair with room to carry the full
    strip outwards. Narrow, measured and explicitly placed lanes stay put.
    """
    import roadpairs
    import lanesections
    through = [row for row in paths if isinstance(row[1], CorridorSpec)
               and row[1].cls in ('motorway', 'trunk') and row[1].oneway
               and not row[1].link and category(row[1]) == 'A' and row[1].lanes in (2, 3)]
    if len(through) < 2:
        return
    for k, (fid, sp, p, lon) in enumerate(paths):
        if ((fid in reserved and not isinstance(reserved[fid], CompactThree))
                or fid not in seen or not isinstance(sp, CorridorSpec)
                or sp.cls not in ('motorway', 'trunk') or sp.lanes != 3 or sp.link or not sp.oneway
                or sp.width < 12.7 or category(sp) != 'A' or (sp.kmh or 0.) < 80.):
            continue
        f, i = seen[fid][:2]
        if (roads._osm(f, 'width', i) is not None or roads.mapped_rule_width(f, i) is not None
                or (lanesections.profile(f, i) or {}).get('extra')
                or any((tags or {}).get(key) for *_, tags in roads.lane_tag_parts(f, i)
                       for key in ('placement', 'placement:forward', 'placement:backward',
                                   'width:lanes', 'turn:lanes'))):
            continue
        peers = [r for r in through if compatible(sp, r[1])]
        spacing = roadpairs.opposing_spacing(peers, max_spacing=11.6, min_run=30.)
        if not 9. <= spacing.get(fid, 0.) <= 11.6:
            continue
        fitted = CompactThree(*sp)
        fitted.__dict__.update(sp.__dict__)
        paths[k] = (fid, fitted, p, lon)
        reserved[fid] = fitted


class PairedLink(CorridorSpec):
    running_width = 3.50


class ConstrainedLink(PairedLink):
    running_width = 3.00


class OffsetLink(ConstrainedLink):
    # Move the 3 m travel strip slightly towards the empty outer shoulder.
    # Keep the pavement footprint, lane width and centreline unchanged.
    outward = .20


def _paired_layout(paths, seen, reserved):
    """Do not count two synthetic 4.8 m lanes on a single overlapping strip of pavement.
    Measured widths, road surfaces, navigation and elevation inputs are never changed.
    """
    import frentrygantries
    import roadpairs
    candidates = [row for row in paths if row[0] in seen and row[1].link and row[1].oneway
                  and row[1].lanes == 1 and category(row[1]) == 'B' and isinstance(row[1], CorridorSpec)
                  and abs(row[1].width - (roads.LINK_LANE_M + 2. * roads.LINK_SHOULDER_M)) < .01
                  and roads._osm(seen[row[0]][0], 'width', seen[row[0]][1]) is None]
    if len(candidates) < 2:
        return paths
    # Half the DBA plus the edge line and margin on each side.
    keep = 2. * (.30 + LINK_EDGE_KEEP_M)
    spacing = roadpairs.opposing_spacing(candidates, max_spacing=roads.LINK_LANE_M + keep + .05)
    handoffs = {}
    for k, (fid, spec, path, lon) in enumerate(paths):
        if fid not in spacing:
            continue
        cls = ConstrainedLink if spacing[fid] < PairedLink.running_width + keep + .1 else PairedLink
        if spacing[fid] < ConstrainedLink.running_width + keep + .05:
            cls = OffsetLink
        paired = cls(*spec)
        paired.__dict__.update(spec.__dict__)
        signed = frentrygantries.signed_approach(*seen[fid][:2], paired, None)
        paired.signed_cut = signed[0] if signed else None
        paths[k] = (fid, paired, path, lon)
        reserved[fid] = paired
        if signed:
            import franceroads
            for node, a, _ in _nodes(*seen[fid][:2]):
                if a == 1.:
                    handoffs[node] = spec.width / 2. - franceroads.edge_inset(paired._replace(lanes=2))
    # At the fork the source can change from an unsplit two-lane envelope to two
    # one-lane ways at the very same point. Carry the inside face into the paired
    # outgoing link, not its same-direction sibling on the other side of the gore.
    if handoffs:
        for fid, spec, p, _ in paths:
            if not isinstance(spec, PairedLink) or getattr(spec, 'signed_cut', None):
                continue
            for node, a, _ in _nodes(*seen[fid][:2]):
                if node in handoffs and a == (0. if spec.dir > 0 else 1.):
                    spec.handoff = max(0., handoffs[node] - spec.running_width / 2.)
    return paths


def link_width(spec):
    """The same protected envelope is reserved by the outer shoulder generator."""
    import franceroads
    if not (franceroads.freeway_link(spec) and category(spec) == 'B' and franceroads.enabled(spec)):
        return 0.
    drive, lanes = franceroads.paint_layout(spec)
    if not (1 <= lanes <= 2 and drive >= 3. * lanes):
        return 0.
    # Symmetric native half-width is measured to the median-facing stripe.
    return drive + 2. * (LINK_EDGE_KEEP_M - getattr(spec, 'outward', 0.))


def _link_lines(paths, decks=()):
    import franceroads

    owners = {}
    for fid, spec, path, *_ in paths:
        if spec is None or len(path) < 2:
            continue
        protected = link_width(spec)
        if protected or (isinstance(spec, CorridorSpec) and spec.link):
            owners[fid] = spec
        if protected and getattr(spec, 'signed_cut', None):
            # Native clearance accepts one width per line. Move only its inner
            # test edge to follow the outside of the verified two-lane section.
            ss = furniture._arclen(path)
            samples, inset = franceroads.signed_taper(spec, ss, ss[-1]*spec.signed_cut)
            if samples is not ss:
                path = furniture._at(path, samples)[0]
            shift = franceroads.edge_inset(spec) - franceroads.edge_inset(spec._replace(lanes=2)) - inset
            path = roads.offset_polyline(path, shift*spec.dir)
        elif protected and getattr(spec, 'handoff', None):
            oriented = path[::spec.dir]
            ss = furniture._arclen(oriented)
            reach = min(ss[-1], spec.handoff * roads.TAPER_M_PER_M)
            if reach > 0.:
                stations = np.unique(np.r_[ss, np.linspace(0., reach, 9)])
                axis = furniture._at(oriented, stations)[0]
                path = roads.offset_polyline(axis, spec.handoff*np.maximum(0., 1.-stations/reach))[::spec.dir]
        yield fid, spec, np.asarray(path, np.float64)[:, :2], None, protected
    for fid, sp, xy, z, _ in decks:
        if len(xy) < 2 or not np.isfinite(z).all():
            continue
        owner = owners.get(fid)
        if owner is not None and owner.lanes == sp.lanes and sp.oneway and sp.link:
            sp = type(owner)(*sp._replace(france=True))
        elif sp.link and sp.oneway:
            sp = sp._replace(france=True)
        sp = deck_evidence(sp, owner)
        yield fid, sp, xy[:, :2], z, link_width(sp)


def connector_rows(frame, roads_near, box, elev, mapped, widened, french_ground, *, decks=()):
    """A dedicated native pass for links, on both graded pavement and joined decks."""
    import euguardrails
    import guardrails
    import medians
    from droprails import _ground
    from geotiles import box_owns

    if not euguardrails.enabled() or not (any(sp and sp.link and sp.france for _, sp, *_ in roads_near)
                                          or any(sp.link for _, sp, *_ in decks)):
        return []
    lines = list(_link_lines(roads_near, decks))
    if sum(row[4] > 0 for row in lines) < 2:
        return []
    bands = getattr(elev, 'content_bands', None)
    # A split's outside arc can be longer than the reference arm even
    # on a densely sampled line with no single pronounced corner. Use
    # the closer pitch only on those arms. Other links keep their own
    # phase across tiles, and still count as obstacles in both passes.
    split = [bool(width and getattr(sp, 'split_branch', False)) for _, sp, _, _, width in lines]
    if sum(split) >= 2:
        runs = []
        for selected, pitch in ((False, guardrails.MODULE_STEP_M), (True, SPLIT_PITCH_M)):
            group = [(*row[:4], row[4] if branch == selected else 0.) for row, branch in zip(lines, split)]
            if sum(row[4] > 0 for row in group) >= 2:
                runs.append(medians._modules(group, box, False, 'FR', (), bands, LINK_MAX_GAP_M, pitch))
        modules = np.concatenate(runs)
    else:
        modules = medians._modules(lines, box, False, 'FR', (), bands, LINK_MAX_GAP_M, guardrails.MODULE_STEP_M)
    if len(modules):
        mid = (modules[:, 2:4]+modules[:, 4:6])/2.
        modules = modules[box_owns(box, *mid.T)]
    if widened and len(modules):
        modules = medians._clear_widened(modules, widened, french=True)
    if len(modules) and mapped:
        ground = french_ground if french_ground is not None else lambda xy: _ground(frame, elev, xy)
        modules = modules[~medians._mapped_mask(modules, mapped, ground)]
    if not len(modules):
        return []
    deck = np.isfinite(modules[:, 9])
    rows = _banked(frame, elev, french_ground, modules[~deck]) if not deck.all() else []
    if deck.any():
        selected = modules[deck]
        centres = (selected[:, 2:4]+selected[:, 4:6])/2.
        selected = selected[euguardrails._french_stations(frame, np.c_[centres, selected[:, 9]])]
        if len(selected):
            rows.extend(medians.fast._ef.median_rows(selected, selected[:, 9].copy(), selected[:, 10].copy()).tolist())
    return rows


def _banked(frame, elev, french_ground, modules):
    import euguardrails
    import medians
    from droprails import _ground

    # Both lanes and the base must share one support surface. Measure transverse grade
    # locally at the wall as well as checking for split levels on either side.
    a, b = modules[:, 2:4], modules[:, 4:6]
    mid = (a+b)/2.
    normal = np.c_[b[:, 1]-a[:, 1], a[:, 0]-b[:, 0]]
    normal /= dnp.norm(normal, axis=1)[:, None]
    probes = np.concatenate((a, b, mid, mid+normal*.5, mid-normal*.5, mid+normal*2., mid-normal*2.))
    z = french_ground(probes) if french_ground is not None else _ground(frame, elev, probes)
    start, end, base, right, left, lane_a, lane_b = np.split(z, 7)
    common = ((np.abs(lane_a-lane_b) < medians.FR_SPLIT_DROP_M)
              & (np.abs(base-(lane_a+lane_b)/2.) < medians.FR_CENTRE_STEP_M)
              & (np.abs(base-(start+end)/2.) < .1))
    roll = right-left
    usable = common & (np.abs(roll) <= .15)
    # Where both carriageways share a bank, the 1 m probe can exceed the
    # model's roll limit even though the entire 60 cm foot is supported.
    # Test both corners at both ends, plus both edges at the centre. Keep
    # roll capped and seat the low side, rejecting steps or deep burial.
    steep = np.flatnonzero(common & ~usable & (np.abs(roll) <= .25))
    if len(steep):
        half = .30
        axis = b[steep] - a[steep]
        span = dnp.norm(axis, axis=1)
        along = np.array([-1.5, 0., 1.5])
        spine = mid[steep, None, :] + axis[:, None, :] * (along[None, :] / span[:, None])[:, :, None]
        across = np.array([-half, half])
        corners = spine[:, :, None, :] + normal[steep, None, None, :] * across[None, None, :, None]
        xy = corners.reshape(-1, 2)
        soil = french_ground(xy) if french_ground is not None else _ground(frame, elev, xy)
        floor = ((start[steep] + end[steep])[:, None] / 2.
                 + ((end[steep] - start[steep]) / span)[:, None] * along)
        roll[steep] = np.clip(roll[steep], -.15, .15)
        delta = soil.reshape(-1, 3, 2) - floor[:, :, None] - roll[steep, None, None] * across
        # The native overlapping end filler is lifted and moved sideways
        # by 1 cm. Include both offsets in its footprint clearance.
        seat = np.minimum(delta.min((1, 2)), 0.) - .013 * modules[steep, 7]
        supported = (seat >= -.05) & (delta.max((1, 2)) - seat <= .09)
        usable[steep] = supported
        start[steep] += seat
        end[steep] += seat
    usable &= euguardrails._french_stations(frame, np.c_[mid, base])
    if not usable.any():
        return []
    selected = modules[usable]
    rows = np.asarray(medians.fast._ef.median_rows(selected, start[usable], end[usable]))
    # The native concrete module follows the grade on its Y axis. Fit its X
    # axis to crossfall too, preserving the reversed basis of the start cap.
    across = rows[:, 8:11]
    along = rows[:, 11:14]
    across[:, 2] = roll[usable] * np.where(selected[:, 1] == 1., -1., 1.)
    up = np.cross(across, along)
    up /= dnp.norm(up, axis=1)[:, None]
    rows[:, 14:17] = up
    rows[:, 8:11] = np.cross(along, up)
    return rows.tolist()


def shared_rows(frame, paths, decks, box, elev, mapped, widened, french_ground):
    """A verified reserve within one road ribbon, sampled on the *actual* deck or graded road.

    The paired-carriageway kernel cannot handle the short approaches to a single bridge:
    it drops runs under 30 m and treats a two-way deck as one obstacle. Keep the same
    3 m Forest row converter but follow a continuous protected spine across its joints.
    """
    import droprails
    import euguardrails
    import medians
    import roadpairs
    from geotiles import box_owns

    owners = {fid: sp for fid, sp, *_ in paths if protected_link(sp)}
    if not owners or not euguardrails.enabled():
        return []
    runs = [(fid, sp, line, False) for fid, sp, line, _ in paths if fid in owners]
    runs.extend((fid, owners[fid], np.c_[xy, z], True) for fid, sp, xy, z, _ in decks
                if fid in owners and len(xy) >= 2 and np.isfinite(z).all() and not sp.oneway
                and sp.lanes == owners[fid].lanes and sp.width >= owners[fid].width-.2)
    support = french_ground if french_ground is not None else lambda xy: droprails._ground(frame, elev, xy)
    runs = [(fid, sp, roads.offset_polyline(p, divider_offset(sp)) if divider_offset(sp) else p, deck)
            for fid, sp, p, deck in runs if len(p) >= 2]
    endpoints = roadpairs.spine_ends(runs)
    result = []
    for index, (fid, sp, line, deck) in enumerate(runs):
        joins = [endpoints[index, e] for e in (0, -1)]
        lo = 0. if joins[0] else 6.
        hi = furniture._arclen(line)[-1] - (0. if joins[1] else 6.)
        if hi - lo < (2.3 if any(joins) else 5.):
            continue
        locations = np.linspace(lo, hi, int(np.ceil((hi-lo)/2.98))+1)
        ends, _ = furniture._at(line, locations)
        a, b = ends[:-1], ends[1:]
        mid = (a+b)*.5
        valid = box_owns(box, *mid[:, :2].T)
        if not valid.any():
            continue
        # Crossovers, independent turn arms and access roads remain open. A road on a
        # different level must never punch holes through an overpass median.
        continuation = joins[0] | joins[1] | {fid}
        if deck:
            obstacles = ((np.c_[xy, z], other.width/2.) for key, other, xy, z, _ in decks
                         if key not in continuation and len(z))
        else:
            obstacles = ((p, other.width/2.) for key, other, p, _ in paths
                         if key not in continuation and other.kind in roads.BUILT)
        probe = np.stack([a[valid], mid[valid], b[valid]], axis=1).reshape(-1,3)
        valid[valid] = ~roadpairs.access_hits(probe, obstacles, 1.4)
        valid &= euguardrails._french_stations(frame, mid)
        modules = np.zeros((len(mid), 11))
        modules[:,0] = medians.JERSEY
        modules[0,1], modules[-1,1] = (0 if joins[0] else 1), (0 if joins[1] else 2)
        modules[:,2:6] = np.c_[a[:,:2], b[:,:2]]
        modules[:,6] = (np.arange(len(mid))*.61803398875)%1.
        modules[:,9:] = np.c_[a[:,2], b[:,2]] if deck else np.nan
        selected = modules[valid]
        if mapped:
            selected = selected[~medians._mapped_mask(selected, mapped, support, reach=.9)]
        if widened and not deck and len(selected):
            selected = medians._clear_widened(selected, widened, french=True)
        if not len(selected):
            continue
        if deck:
            rows = medians.fast._ef.median_rows(selected, selected[:,9].copy(), selected[:,10].copy())
        else:
            rows = _banked(frame, elev, french_ground, selected)
        result.extend(np.asarray(rows).tolist())
    return result


def stitch(modules):
    """Spread the native end filler across its own run before assigning tile ownership.

    The last 3 m module can land almost entirely on its predecessor. Keep both
    outer ends fixed, interpolate on the checked alignment and preserve deck grade.
    Never interpolate between runs, across a cap or over an opening.
    """
    for last in np.flatnonzero((modules[:, 7] == 1.) & (modules[:, 0] == 1.)):
        if last < 6:
            continue
        run = modules[last-6:last+1]
        if (np.any(run[:-1, 7]) or np.any(run[:, 0] != 1.) or np.any(run[1:-1, 1])
                or np.any(np.isfinite(run[:, 9]) != np.isfinite(run[0, 9]))
                or np.any(dnp.norm(run[:-2, 4:6]-run[1:-1, 2:4], axis=1) > .05)):
            continue
        length = dnp.norm(np.diff(run[:, 2:4], axis=0), axis=1)
        if not (.2 < length[-1] < 2.2 and np.all((length[:-1] > 2.8) & (length[:-1] < 3.2))):
            continue
        axis = run[:, 4:6]-run[:, 2:4]
        if (np.any(dnp.vecdot(axis[1:], axis[:-1]) < 7.8) or
                dnp.norm(run[-1, 2:4]-run[-2, 2:4] - axis[-2]*length[-1]/3.) > .12):
            continue
        stations = np.r_[0., np.cumsum(length)]
        target = np.linspace(0., stations[-1], len(run))
        for col in (2, 3, 4, 5, 9, 10):
            run[:, col] = dnp.interp(target, stations, run[:, col])
        run[1::2, 7] = 1.  # native centimetre anti-flicker offset for overlapping ends


def localize(frame, rows, *, widened=()):
    """Only inferred centre walls get the symmetric concrete kit. Keep mapped rows unchanged."""
    import euguardrails
    import guardrails
    import franceroads
    import dmath

    out = euguardrails.localize(frame, rows)
    if out and euguardrails.enabled() and franceroads.ON:
        concrete = [r for r in out if int(r[0]) in (guardrails.G_JERSEY, guardrails.G_JERSEY_END)]
        if concrete:
            stations = np.array([r[1:4] for r in concrete])
            # Stock Jersey and its end were checked at 50 cm. At a taper,
            # only exchange them for the 60 cm DBA if its entire footprint
            # still fits. Rows include the filler offset and cap orientation.
            clearance = furniture.RoadClearance(widened)._fast if widened else None
            footprint = np.array([[-1.5, -.30, 0., 1.5, .30, 0.]])
            for r, french in zip(concrete, euguardrails._french_stations(frame, stations)):
                if not french:
                    continue
                if clearance is not None and not clearance.clear(
                        r[1], r[2], 0., dmath.atan2(r[12], r[11]), footprint, 0., 0.):
                    continue
                r[0] = guardrails.G_DBA_END if r[0] == guardrails.G_JERSEY_END else guardrails.G_DBA
                r[6] = .81
    return out

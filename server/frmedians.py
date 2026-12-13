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
VERSION = 'fr-medians-4-corridors-' + ('on' if INFER else 'off')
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
LINK_MAX_GAP_M = 2.7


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


def divider_offset(spec):
    """Signed distance left of geometry. Two forward lanes occupy the right side."""
    if protected_link(spec) and spec.lanes == 3:
        return (spec.forward - 1.5) * (spec.width - 1.6) / 3.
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
    if any(.001 < a < .999 for n, a, b in nodes):
        return None  # no inferred wall through an internal access
    measured = roads._osm(f, 'width', i)
    width = min(sp.width, measured) if measured else sp.width
    if width < (8.2 if sp.lanes == 2 else 11.6):
        return None
    physically_split = all(t.get('divider') in ('barrier', 'median') for t in tags)
    if physically_split and parts and (parts[0][0] > .001 or parts[-1][1] < .999):
        return None
    if not physically_split:
        # A single wide link can carry both directions over a structure.
        # Require exactly one arriving and one departing arm at the same fork.
        # A painted centre stripe or a route number alone establishes nothing.
        if (not sp.link or sp.cls != 'motorway' or sp.lanes != 2 or width < 10.
                or any(t.get('divider') for t in tags)
                or not any(sorted(arms.get(n, ())) == [-1,1] for n, a, b in nodes)):
            return None
    elif measured is None and not sp.link:
        return None
    orientations = {(str(t.get('lanes:forward', '1')), str(t.get('lanes:backward', '1'))) for t in tags}
    if sp.lanes == 2 and orientations == {('1', '1')}:
        return ProtectedSpec(*sp)
    if sp.lanes == 3 and orientations in ({('1','2')}, {('2','1')}):
        return (ForwardPair if ('2','1') in orientations else ProtectedSpec)(*sp)
    return None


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
    if refs and other and not set(refs).intersection(other) and not (a.median or b.median):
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
    arms = _arms(seen, candidates)
    out, shared = [], {}
    for original in paths:
        fid, sp, p, lon = original
        if (fid not in seen or not franceroads.enabled(sp) or sp.kind != 'paved'
                or sp.cls not in ('motorway','trunk','primary','secondary') or not (sp.oneway or fid in candidates)):
            out.append(original)
            continue
        f, i = seen[fid][:2]
        restricted = (_field(f, i, 'osm_barrier') in ('toll_booth','gate')
                      or _field(f, i, 'osm_highway') == 'toll_gantry'
                      or _field(f, i, 'subclass') in ('toll_plaza', 'toll_booth'))
        choice = None
        if INFER and not restricted and fid in candidates:
            choice = _reserve(sp, f, i, arms)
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
    return out, shared


def _link_lines(paths):
    import franceroads

    for fid, spec, path, *_ in paths:
        if spec is None or len(path) < 2:
            continue
        protected = 0.
        if (spec.link and category(spec) == 'B' and spec.oneway
                and franceroads.freeway_link(spec) and franceroads.enabled(spec)):
            drive, lanes = franceroads.paint_layout(spec)
            if 1 <= lanes <= 2 and drive >= 3.2 * lanes:
                protected = drive + 2. * LINK_EDGE_KEEP_M
        yield fid, spec, np.asarray(path, np.float64)[:, :2], None, protected


def connector_rows(frame, roads_near, box, elev, mapped, widened, french_ground):
    """Pair links separately so a ramp cannot partner with a through road. Use the stock
    3 m concrete sections with the verge rail stride for a continuous inside bend."""
    import euguardrails
    import guardrails
    import medians
    from geotiles import box_owns

    if not euguardrails.enabled() or not any(sp and sp.link and sp.france for _, sp, *_ in roads_near):
        return []
    lines = list(_link_lines(roads_near))
    if sum(row[4] > 0 for row in lines) < 2:
        return []
    modules = medians._modules(lines, box, False, 'FR', mapped, getattr(elev, 'content_bands', None),
                               LINK_MAX_GAP_M, guardrails.MODULE_STEP_M)
    if len(modules):
        mid = (modules[:, 2:4]+modules[:, 4:6])/2.
        modules = modules[box_owns(box, *mid.T)]
    if widened and len(modules):
        modules = medians._clear_widened(modules, widened)
    if not len(modules):
        return []
    return _banked(frame, elev, french_ground, modules)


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
    usable = ((np.abs(lane_a-lane_b) < medians.FR_SPLIT_DROP_M)
              & (np.abs(base-(lane_a+lane_b)/2.) < medians.FR_CENTRE_STEP_M)
              & (np.abs(base-(start+end)/2.) < .1) & (np.abs(right-left) <= .15))
    usable &= euguardrails._french_stations(frame, np.c_[mid, base])
    if not usable.any():
        return []
    selected = modules[usable]
    rows = np.asarray(medians.fast._ef.median_rows(selected, start[usable], end[usable]))
    # The native concrete module follows the grade on its Y axis. Fit its X
    # axis to crossfall too, preserving the reversed basis of the start cap.
    across = rows[:, 8:11]
    along = rows[:, 11:14]
    across[:, 2] = (right-left)[usable] * np.where(selected[:, 1] == 1., -1., 1.)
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
    import euguardrails
    import medians
    from geotiles import box_owns

    owners = {fid: sp for fid, sp, *_ in paths if protected_link(sp)}
    if not owners or not euguardrails.enabled():
        return []
    runs = [(fid, sp, line, False) for fid, sp, line, _ in paths if fid in owners]
    runs.extend((fid, owners[fid], np.c_[xy, z], True) for fid, sp, xy, z, _ in decks
                if fid in owners and len(xy) >= 2 and np.isfinite(z).all() and not sp.oneway
                and sp.lanes == owners[fid].lanes and sp.width >= owners[fid].width-.2)
    result = []
    mapped_segments = medians._mapped_segments(mapped)
    for fid, sp, line, deck in runs:
        if len(line) < 2:
            continue
        joins = [any(fid == other and p is not line and len(p) >= 2 and
                     dnp.norm(p[[0,-1], :2]-end[:2], axis=1).min() < .5
                     for other, _, p, _ in runs) for end in line[[0,-1]]]
        shift = divider_offset(sp)
        if shift:
            line = roads.offset_polyline(line, shift)
        lo = 0. if joins[0] else 6.
        hi = furniture._arclen(line)[-1] - (0. if joins[1] else 6.)
        if hi - lo < 5.:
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
        if deck:
            obstacles = {i:(xy, other.width/2.) for i,(key, other, xy, z, _) in enumerate(decks)
                         if key != fid and len(z) and np.min(z) < line[:,2].max()+2.
                         and np.max(z) > line[:,2].min()-2.}
        else:
            obstacles = {i:(p, other.width/2.) for i,(key,other,p,_) in enumerate(paths)
                         if key != fid and other.kind in roads.BUILT}
        probe = np.stack([a[:, :2], mid[:, :2], b[:, :2]], axis=1).reshape(-1,2)
        if obstacles:
            valid &= ~roads._Segs(obstacles).near(probe, 1.4).reshape(-1,3).any(1)
        if mapped:
            # The road passing below a shared connector often has guardrails
            # exactly under its divider. Only same-level protection owns it.
            import rampmerges
            positions = np.asarray(mapped)[:, 1:4]
            along, _, _, _, separation = rampmerges.project(line[:, :2], positions[:, :2])
            height = dnp.interp(along, furniture._arclen(line), line[:,2])
            level = (np.abs(height - positions[:, 2]) < 1.6) & (separation < 3.)
            mapped_index = roads._Segs({i: (s.reshape(2, 2), .7)
                                        for i, s in enumerate(mapped_segments[level])})
            valid &= ~mapped_index.near(probe, .1).reshape(-1,3).any(1)
        valid &= euguardrails._french_stations(frame, mid)
        modules = np.zeros((len(mid), 11))
        modules[:,0] = medians.JERSEY
        modules[0,1], modules[-1,1] = (0 if joins[0] else 1), (0 if joins[1] else 2)
        modules[:,2:6] = np.c_[a[:,:2], b[:,:2]]
        modules[:,6] = (np.arange(len(mid))*.61803398875)%1.
        modules[:,9:] = np.c_[a[:,2], b[:,2]] if deck else np.nan
        selected = modules[valid]
        if widened and not deck and len(selected):
            selected = medians._clear_widened(selected, widened)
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


def localize(frame, rows):
    """Only inferred centre walls get the symmetric concrete kit. Keep mapped rows unchanged."""
    import euguardrails
    import guardrails
    import franceroads

    out = euguardrails.localize(frame, rows)
    if out and euguardrails.enabled() and franceroads.ON:
        concrete = [r for r in out if int(r[0]) in (guardrails.G_JERSEY, guardrails.G_JERSEY_END)]
        if concrete:
            stations = np.array([r[1:4] for r in concrete])
            for r, french in zip(concrete, euguardrails._french_stations(frame, stations)):
                if french:
                    r[0] = guardrails.G_DBA_END if r[0] == guardrails.G_JERSEY_END else guardrails.G_DBA
                    r[6] = .81
    return out

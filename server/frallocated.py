"""French rural 2+1 marking policy, IISR part 7, article 114-1.

The shared native classifier consumes source ranges, not inferred AI lane
counts. All stationing is relative to the uncut source, including on a deck.
Only the markings change. A missing or conflicting allocation remains visible
in the diagnostic result of profiles() and never chooses a side by default.
"""
import logging
from functools import lru_cache

import numpy as np

import dnp
import fast
import franceroads as fr
import lanesections
import markings
import rampmerges
import roadlanes

LOG = logging.getLogger('earthd.roads')
ACTIVE = ('direct', 'inferred')


def eligible(spec):
    return (spec.kind == 'paved' and not spec.oneway and not spec.urban and not spec.link
            and not spec.median and spec.cls in fr.THROUGH_CLASSES and not spec.mountain)


def profiles(rows):
    """[(metres, total, tags)] in road order → status, direction, reaches, warning distance."""
    def clean(tags):
        return {str(k): str(v).lower() for k, v in (tags or {}).items() if v is not None and v != ''}
    return fast._ef.allocated_lanes([(float(length), int(n or 0), clean(t)) for length, n, t in rows])


def plan_tags(tags, status, direction):
    """Feed directional counts (including bracketed evidence) into the common lane grid."""
    if direction:
        return {**tags, 'lanes': '3', 'lanes:forward': '2' if direction > 0 else '1',
                'lanes:backward': '1' if direction > 0 else '2'}
    if status == 'shared' and tags.get('turn:lanes:both_ways') and not tags.get('lanes:both_ways'):
        return {**tags, 'lanes:both_ways': '1'}
    return tags


def interior(spec, pts, tags, profile, left_hand, ws=None, *, start=0., length=None, phase=0., deck=False,
             normals=None):
    """Interior paint only. 'start' is the road-part start within the complete OSM way."""
    import roads
    status, direction, lead, tail, drop = profile
    if status not in ACTIVE:
        if status in ('unresolved', 'conflict', 'excluded', 'unmarked') or (status == 'mapped' and not direction):
            LOG.debug('French three-lane allocation %s, no assumed directional paint', status)
            return []
        return None                         # retain the mapped exception, shared lane or turn pocket
    drive, _ = fr.paint_layout(spec)
    if drive < 3 * markings.MIN_LANE_M:
        LOG.debug('French three-lane allocation unresolved, insufficient driving width')
        return []
    grid = markings.lane_plan(plan_tags(tags, status, direction), True, drive, 3, left_hand)
    centre = next(off for off, kind, _ in grid if kind == 'centre')
    lane, solid = next((off, how) for off, kind, how in grid if kind == 'lane')
    axis = fr.stations(pts)
    end = axis[-1]
    if end < .01:
        return []
    if length is None:
        length = end
    # Give even a two-vertex straight a smooth transition. Both boundaries
    # converge at the same datum as the single centre line on the 1+1 side.
    knots = [axis]
    for a, b in ((0., lead), (length-tail, length)):
        if b > a and a < start+end and b > start:
            knots.append(np.clip(np.linspace(a, b, 10)-start, 0., end))
    s = np.unique(np.concatenate(knots))
    p = fr.sample(pts, s)[0] if len(knots) > 1 or len(s) != len(axis) else pts
    scale = lanesections._ease(start+s, length, (lead, tail), (0., 0.))
    if ws is not None:
        scale *= np.maximum(.5, drive + dnp.interp(s, axis, np.broadcast_to(ws, axis.shape)) - spec.width) / drive
    width = fr.unit(spec)
    look = dict(m=fr.PAINT_MATERIAL, tl=1., p=5)

    def boundary(offset):
        line = roads.offset_polyline(p, offset*scale)
        if normals is not None:
            # A source or ground/deck break at a bend needs the same mitre
            # on both pieces, not a square cap using each local tangent.
            line[[0, -1], :2] = p[[0, -1], :2]+normals*offset*scale[[0, -1], None]
        return line

    out = [(dict(look, kind='centre'), 3*width, boundary(centre))]
    # T1 on the ordinary run. Warn of a confirmed loss with close-spaced
    # T3 on the approach, retaining a mapped prohibition on lane changes.
    travel = start if direction > 0 else length-start-end
    travel_drop = None if drop is None else drop-travel
    warning = 55.
    change = None
    if travel_drop is not None:
        change = travel_drop-warning if direction > 0 else end-travel_drop+warning
    cuts = [0., end]
    if change is not None and .01 < change < end-.01:
        cuts.insert(1, change)
    stripe = boundary(lane)
    for a, b in zip(cuts, cuts[1:]):
        warning_run = travel_drop is not None and travel_drop-(.5*(a+b) if direction > 0 else end-.5*(a+b)) < warning
        pattern = fr.T3 if warning_run else fr.T1
        x = np.r_[a, s[(s > a)&(s < b)], b]
        line = np.column_stack([dnp.interp(x, s, col) for col in stripe.T])
        room = dnp.interp(x, s, abs(centre-lane)*scale)-.75
        # Count back from a verified taper even when Overture reverses
        # its geometry at a join. Plain sections keep their source phase.
        dash_phase = phase+a
        if travel_drop is not None:
            dash_phase = (a if direction > 0 else end-b)-travel_drop
            if direction < 0:
                line, room = line[::-1], room[::-1]
        for piece, before in roads._lane_runs(line, room):
            if solid:
                out.append((dict(look, kind='lane'), 2*width, piece))
            else:
                for dash in markings.dashes(piece, pattern, phase=dash_phase+before):
                    out.append((dict(look, kind='lane', dash=True), 2*width, dash))
    # Recall arrows sit inside the passing lane before it narrows. Keep
    # them off structures where the deck writer accepts ribbons only.
    if not deck and not solid and travel_drop is not None:
        merge = tags.get('turn:lanes:'+('forward' if direction > 0 else 'backward'), '')
        if ('merge_to_right' if left_hand else 'merge_to_left') not in merge:
            for back in (22., 44., 66.):
                at = travel_drop-back
                at = at if direction > 0 else end-at
                if 4. <= at <= end-4. and dnp.interp(at, s, abs(centre-lane)*scale) >= 2.35:
                    out.extend((dict(look, kind='recall', polygon=True), 0., q)
                               for q in fr.recall_polygons(pts, at, direction, left_hand=left_hand))
    return out


def _parts(f, i, default):
    import roads
    result = []
    for a, b, _, tags in roads.lane_tag_parts(f, i):
        tags = tags or {}
        n = roadlanes.count(tags.get('lanes'))
        fw, bw = (roadlanes.count(tags.get('lanes:'+suffix)) for suffix in ('forward', 'backward'))
        if not n and fw and bw:
            n = fw + bw + (roadlanes.count(tags.get('lanes:both_ways')) or 0)
        result.append((float(a), float(b), n if n and n <= 12 else default, tags))
    # Preserve holes in the linear reference as their own unknown ranges.
    # Otherwise two mapped ways on opposite sides of a missing record look
    # contiguous. Only a known three-lane total and agreeing neighbours may
    # fill a short hole, using the native classifier's ordinary distance cap.
    ordered = []
    pos = 0.
    for part in sorted(result, key=lambda q: (q[0], q[1])):
        if part[0] > pos + 1e-6:
            ordered.append((pos, part[0], default, {}))
        ordered.append(part)
        pos = part[1]
    if ordered and pos < 1. - 1e-6:
        ordered.append((pos, 1., default, {}))
    return ordered


def _axis(frame, f, i):
    import mapgeom
    rings = [r for part in f.parts(i) for r in part if len(r) >= 2]
    if len(rings) != 1:
        return None
    e, n = mapgeom.enu_xy(f, frame, rings[0])
    return np.c_[e, n, np.zeros(len(e))]


def _neighbour(frame, f, i, spec, cells, axis, end, normals):
    """One short look beyond the way, only through a unique mapped connector."""
    import roads
    table = f.rules.get('connectors')
    if table is None:
        return []
    nodes = [node for node, a, b in table.for_feature(i) if abs(a-end) < 1e-6 and abs(b-end) < 1e-6]
    if len(nodes) != 1:
        return []
    found = {}
    for g in cells:
        if g is None or (conn := g.rules.get('connectors')) is None:
            continue
        for k in np.flatnonzero(conn.value == nodes[0]):
            j = int(conn.feature[k])
            fid = str(g.ids[j])
            if fid == str(f.ids[i]):
                continue
            pos = float(conn.start[k])
            if min(abs(pos), abs(pos-1)) > 1e-6:
                return []
            found.setdefault(fid, (g, j, int(round(pos))))
    if len(found) != 1:
        return []
    g, j, far = next(iter(found.values()))
    sp = roads.road_specs(g)[j] or roads.bridge_specs(g)[j]
    if (not sp or sp.cls != spec.cls or not eligible(sp) or roads.is_ring(g, j)
            or not fr.french_feature(g, j)):
        return []
    other = _axis(frame, g, j)
    if other is None:
        return []
    # Directions here are outwards from the common endpoint.
    a = axis[::-1] if end else axis
    b = other[::-1] if far else other
    if dnp.norm(a[0, :2]-b[0, :2]) > .75 or dnp.matmul(fr.at(a, 0.)[1], fr.at(b, 0.)[1]) > -.90:
        return []
    parts = _parts(g, j, sp.lanes)
    if not parts:
        return []
    joint = np.array([a[1], a[0], b[1]])
    normals[-1 if end else 0] = (roads.offset_polyline(joint, 1.)[1, :2]-a[0, :2])*(1 if end else -1)
    # Include the neighbouring transition, not just the last constant
    # section, when the lane ends on the far side of the connector.
    flip = {'forward':'backward', 'backward':'forward'}
    length = fr.stations(other)[-1]
    rows = []
    for lo, hi, n, tags in (parts[-2:] if far else parts[:2]):
        if end == far:
            tags = {k.rsplit(':', 1)[0]+':'+flip[k.rsplit(':', 1)[1]] if k.endswith((':forward', ':backward'))
                    else k:v for k, v in tags.items()}
        rows.append((length*(hi-lo), n, tags))
    return rows[::-1] if end == far else rows


def section_lines(ex, f, i, spec, pts, frame, left_hand, ws, *, cells=(), deck=False):
    """Cut source evidence at projected ground/deck limits, before tile clipping."""
    import railtags
    import roads
    raw = f.attrs.get(railtags.LANE_PARTS)
    if spec.lanes != 3 and (raw is None or not raw[i]):
        return ex
    parts = _parts(f, i, spec.lanes)
    if not any(n == 3 for _, _, n, _ in parts):
        return ex
    if (any(not 0. <= a <= b <= 1. for a, b, _, _ in parts)
            or any(a[1] > b[0]+1e-6 for a, b in zip(parts, parts[1:]))):
        LOG.debug('French lane paint unresolved on %s due to inconsistent source ranges', f.ids[i])
        return [e for e in ex if e[0].get('kind') not in ('centre', 'lane', 'recall')]
    axis = _axis(frame, f, i)
    if axis is None or len(pts) < 2:
        return ex
    stations = fr.stations(axis)
    length = stations[-1]
    if length < .01:
        return ex
    limits, _, _, _, distance = rampmerges.project(axis, pts[[0, -1]])
    if distance.max() > spec.width/2:
        return ex
    if limits[1] < limits[0]:
        pts = pts[::-1]
        ws = np.asarray(ws)[::-1] if ws is not None else None
        limits = limits[::-1]
    s = fr.stations(pts)
    lo, hi = np.clip(limits, 0., length)
    if hi-lo < .01 or s[-1] < .01:
        return ex
    normals = roads.offset_polyline(axis, 1.)[:, :2]-axis[:, :2]
    before = _neighbour(frame, f, i, spec, cells or [f], axis, 0, normals)
    after = _neighbour(frame, f, i, spec, cells or [f], axis, 1, normals)
    rows = [((b-a)*length, n, tags) for a, b, n, tags in parts]
    plans = profiles(before+rows+after)[len(before):len(before)+len(rows)]
    out = [e for e in ex if e[0].get('kind') not in ('centre', 'lane', 'recall')]
    for (a, b, n, tags), profile in zip(parts, plans):
        u, v = max(lo, a*length), min(hi, b*length)
        if v-u < .01:
            continue
        if profile[0] in ('unresolved', 'conflict'):
            LOG.debug('French lane paint %s on %s at %.2f–%.2f m', profile[0], f.ids[i], u, v)
        x, y = (np.array([u, v])-lo)*(s[-1]/(hi-lo))
        cuts = np.r_[x, s[(s > x)&(s < y)], y]
        piece = fr.sample(pts, cuts)[0]
        section = spec._replace(lanes=n)
        widths = None if ws is None else dnp.interp(cuts, s, np.broadcast_to(ws, s.shape))
        ends = np.column_stack([dnp.interp([u, v], stations, col) for col in normals.T])
        paint = interior(section, piece, tags, profile, left_hand, widths, start=u-a*length,
                         length=(b-a)*length, phase=u, deck=deck, normals=ends)
        if paint is None:
            paint = fr.paint(section, piece, plan_tags(tags, *profile[:2]), left_hand=left_hand)
            paint = [e for e in paint if e[0].get('kind') in ('centre', 'lane', 'recall')]
        out.extend(e for e in paint if not (deck and e[0].get('polygon')))
    return out


def sign_version():
    """Small offline inventory of explicitly signed section lengths."""
    return _sign_data()[0]


@lru_cache(maxsize=1)
def _sign_data():
    import hashlib
    import json
    from pathlib import Path
    try:
        raw = Path(__file__).with_name('data').joinpath('fr_allocated_signs.json').read_bytes()
        data = json.loads(raw)
    except (OSError, ValueError):
        return 'c29b-missing', ()
    if data.get('format') != 1:
        return 'c29b-unknown', ()
    return 'c29b-1-' + hashlib.sha256(raw).hexdigest()[:16], tuple(data['signs'])


def signs(frame, roads, box, *, cells, way_ids):
    """Explicit C29b with an M2 extent only on a matching allocated side.

    The sign point can be on the way with an explicit direction, or on
    the two-lane side's verge. Never convert a one-way loss into C29b.
    """
    import frprioritywarning
    from signpanels import Event
    rows = _sign_data()[1]
    if not rows or not fr.ON:
        return []
    x0, y0, x1, y1 = box
    lat, lon = np.asarray(rows, float)[:, 1:3].T / 1.e7
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
    pins = [(row, np.asarray((a, b))) for row, a, b in zip(rows, x, y)
            if x0-32. <= a <= x1+32. and y0-32. <= b <= y1+32.]
    if not pins:
        return []
    candidates = [(str(fid), sp, line) for fid, sp, line, _ in roads
                  if sp and eligible(sp) and fr.enabled(sp) and len(line) > 1]
    wanted = {fid for fid, _, _ in candidates}
    sources = {}
    for f in cells:
        if f is not None:
            for i, fid in enumerate(f.ids):
                if str(fid) in wanted:
                    sources.setdefault(str(fid), (f, i))
    events = []
    for (node, _, _, metres, sense), pin in pins:
        matches = {}
        for fid, sp, line in candidates:
            if fid not in sources:
                continue
            station, q, axis, distance = frprioritywarning._course(line, pin)
            if distance > sp.width/2 + 5.:
                continue
            f, i = sources[fid]
            source = _axis(frame, f, i)
            if source is None:
                continue
            s, _, heading, _ = frprioritywarning._course(source, pin)
            total = fr.stations(source)[-1]
            if total < 1.:
                continue
            for a, b, n, tags in _parts(f, i, sp.lanes):
                if n != 3 or not a*total <= s <= b*total:
                    continue
                status, direction, *_ = profiles([((b-a)*total, n, tags)])[0]
                if status != 'direct' or (sense and sense != direction):
                    continue
                along = dnp.dot(axis[:2], heading[:2]) * direction
                if abs(along) < .9:
                    continue
                sign = 1 if along > 0. else -1
                right = sign*(axis[1]*(pin[0]-q[0])-axis[0]*(pin[1]-q[1]))
                if right < sp.width/2-.8 and not (sense and distance < 1.5):
                    continue
                path = line[::sign]
                at = station if sign > 0 else fr.stations(line)[-1]-station
                matches[fid] = Event(f'C29B/{node}', 'C29B', path, float(at), sp.width,
                                     f'OSM n{node} C29b', plate=('M2', metres), shift=7.)
        if len(matches) == 1:
            events.extend(matches.values())
    return events

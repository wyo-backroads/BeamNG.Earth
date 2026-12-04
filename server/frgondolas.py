"""Terrain-fitted scenery for mapped gondolas in the French Alps."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import dnp
import franceroads
import geotiles
import signmesh


DATA = Path(__file__).with_name('data') / 'fr_gondolas.json.gz'
INDEX_Z = 15
SEARCH_PAD_DEG = 0.00024
CABLE_STEP_M = 8.
CABLE_RADIUS_M = .045
MIN_CLEAR_M = 4.4
MIN_CABIN_ROPE_M = 7.7
PYLON_ROPE_M = 13.
MAX_PYLON_ROPE_M = 38.
CABIN_STEP_M = 95.
CABIN_FROM_SUPPORT_M = 17.
PORTAL_SEARCH_M = range(0, 33, 2)
MAX_SPAN_M = 800.
MIN_SPAN_M = 8.
MAX_SEGMENTS = 180
MAX_SUPPORTS = 18
MAX_CABINS = 16


@dataclass(frozen=True)
class _Support:
    ll: tuple
    heads: tuple             # geodetic targets pointing from the support down the cable
    station: bool
    neighbour: tuple | None = None


@dataclass(frozen=True)
class _Span:
    length: float
    along: np.ndarray        # distances of the shared samples from the first support
    rope: np.ndarray         # (two lines, samples, lat/lon), independent of the rendered tile
    supports: tuple
    tops: tuple              # rope heights measured above the mapped supports
    offset: float           # cabin spacing phase carried across the route's spans


def _unit(xy):
    x, y = np.asarray(xy).T
    length = dnp.hypot(x, y)
    return np.asarray(xy) / np.asarray(np.maximum(length, 1e-12))[..., None]


def _latlon(frame, xy):
    lat, lon, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.)
    return np.column_stack((lat, lon))


def _world(frame, ll, elevation=0.):
    return np.column_stack(geotiles.geodetic_to_world(frame, ll[:, 0], ll[:, 1], elevation))


def _compile(route):
    import frgondolamesh as model

    points = route['points']
    if len(points) < 2 or points[0][2] != 's' or points[-1][2] != 's':
        return (), ()
    ll = np.asarray([p[:2] for p in points], np.float64) / 1.e7
    if not np.isfinite(ll).all() or (np.abs(ll) > (85., 180.)).any():
        return (), ()
    frame = geotiles.WorldFrame(*ll[0])
    xy = _world(frame, ll)[:, :2]
    direction = np.diff(xy, axis=0)
    lengths = dnp.hypot(*direction.T)
    if (lengths < 1e-4).any():
        return (), ()
    along = np.r_[0., lengths.cumsum()]
    direction = _unit(direction)
    path_directions = _unit(np.vstack((direction[0], direction[:-1] + direction[1:], direction[-1])))
    inds = [i for i, p in enumerate(points) if p[2] in ('s', 'p')]
    geodetic = [tuple(p) for p in ll]
    supports = []
    for j, i in enumerate(inds):
        station = points[i][2] == 's'
        aim = path_directions[i] * 10.
        sides = (1., -1.) if station and 0 < j < len(inds) - 1 else (-1.,) if i == len(points) - 1 else (1.,)
        heads = tuple(tuple(p) for p in _latlon(frame, xy[i] + np.asarray(sides)[:, None] * aim))
        next_ = inds[j - 1] if j == len(inds) - 1 else inds[j + 1]
        supports.append(_Support(geodetic[i], heads, station, geodetic[next_] if station else None))
    spans = []
    for a, b in zip(inds, inds[1:]):
        start, end = along[[a, b]]
        length = float(end - start)
        if not MIN_SPAN_M <= length <= MAX_SPAN_M:
            continue
        # Include source bends as well as the regular samples used for the rope and terrain.
        dist = np.unique(np.r_[along[a:b+1], np.linspace(start, end, math.ceil(length / CABLE_STEP_M) + 1)])
        pos = np.column_stack([dnp.interp(dist, along, c) for c in xy.T])
        tangent = _unit(np.column_stack([dnp.interp(dist, along, c) for c in path_directions.T]))
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) * model.ROPE_OFFSET_M
        rope = np.array([_latlon(frame, pos + normal), _latlon(frame, pos - normal)])
        tops = tuple(model.STATION_ROPE_M if points[i][2] == 's' else PYLON_ROPE_M for i in (a, b))
        spans.append(_Span(length, dist - start, rope, (geodetic[a], geodetic[b]), tops,
                           float((int(route['id']) % 13) * 5) + float(start)))
    return supports, spans


def _buckets(points):
    lo, hi = points.min(axis=0) - SEARCH_PAD_DEG, points.max(axis=0) + SEARCH_PAD_DEG
    left, bottom = geotiles.tile_of(*lo, INDEX_Z)
    right, top = geotiles.tile_of(*hi, INDEX_Z)
    return ((x, y) for x in range(left, right + 1) for y in range(top, bottom + 1))


def _index(routes):
    boxes = defaultdict(lambda: ([], []))
    seen_supports, by_support = {}, defaultdict(list)
    for route in sorted(routes, key=lambda r: r['id']):
        try:
            supports, spans = _compile(route)
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        for support in supports:
            previous = seen_supports.get(support.ll)
            if previous is None:
                seen_supports[support.ll] = support
            elif previous.station and support.station and len(previous.heads) == len(support.heads) == 1:
                a, b = np.asarray((previous.heads[0], support.heads[0])) - support.ll
                if float((a * b).sum()) < 0.:
                    seen_supports[support.ll] = _Support(support.ll, previous.heads + support.heads, True, previous.neighbour)
        for span in spans:
            for key in _buckets(span.rope.reshape(-1, 2)):
                boxes[key][1].append(span)
            for support in span.supports:
                by_support[support].append(span)
    for support in seen_supports.values():
        for key in _buckets(np.array([support.ll])):
            boxes[key][0].append(support)
    return dict(boxes), dict(by_support)


@lru_cache(maxsize=1)
def _catalogue():
    try:
        compressed = DATA.read_bytes()
        source = json.loads(gzip.decompress(compressed))
        if not isinstance(source, dict) or source.get('format') != 1:
            return None, {}, {}
        return hashlib.sha256(compressed).hexdigest()[:16], *_index(source['routes'])
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        return None, {}, {}


def version():
    """Catalog version for the scenery cache."""
    return _catalogue()[0]


def _tile_buckets(frame, box):
    x0, y0, x1, y1 = box[:4]
    corners = _latlon(frame, np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]]))
    return _buckets(corners)


def _nearby(frame, box):
    boxes = _catalogue()[1] if franceroads.ON else {}
    if not boxes:
        return (), ()
    supports, spans = {}, {}
    for key in _tile_buckets(frame, box):
        first, second = boxes.get(key, ((), ()))
        supports.update((s.ll, s) for s in first)
        spans.update((id(s), s) for s in second)
    return tuple(supports.values()), tuple(spans.values())


def relevant(frame, box):
    """Whether the tile can touch the station or cable index."""
    boxes = _catalogue()[1] if franceroads.ON else {}
    return bool(boxes) and any(key in boxes for key in _tile_buckets(frame, box))


def cache_parts(frame, box):
    return ('fr-gondolas-v1', version()) if relevant(frame, box) else ()


def _envelope(xy, direction, bounds):
    left, back, right, nose = bounds
    cross = np.array([direction[1], -direction[0]])
    return xy + np.array([cross * left + direction * back, cross * right + direction * back,
                          cross * right + direction * nose, cross * left + direction * nose])


def _anchor(frame, support):
    world = _world(frame, np.asarray((support.ll, *support.heads)))[:, :2]
    return world[0], _unit(world[1:] - world[0])


def _render_support(mesh, frame, box, support, elev, clear, lifts, terrain, adjacent):
    import frgondolamesh as model

    xy, directions = _anchor(frame, support)
    if not geotiles.box_owns(box, *xy):
        return
    little = _envelope(xy, directions[0], (-1.2, -1.2, 1.2, 1.2))
    nearby = (support.ll, support.neighbour) if support.station else (support.ll,)
    coords = np.asarray(nearby, np.float64)
    heights = np.asarray(elev(*coords.T), np.float64).reshape(-1)
    if not np.isfinite(heights).all():
        return
    _, _, z = geotiles.geodetic_to_world(frame, *support.ll, float(heights[0]))
    base = (*xy, z)
    if not support.station:
        if clear(little):
            model.pylon(mesh, base, z + PYLON_ROPE_M + lifts.get(support.ll, 0.), directions[0])
        return
    through = len(directions) == 2
    upper = through or heights[0] > heights[1]
    polygon = _envelope(xy, directions[0], model.station_bounds(upper))
    if clear(polygon):
        corners = np.asarray(elev(*_latlon(frame, polygon).T), np.float64)
        if np.isfinite(corners).all() and abs(corners - heights[0]).max() <= 2.2:
            model.station(mesh, base, directions[0], upper=upper, through=through)
            return

    # Stock station buildings remain in place. Look just down the route for
    # room to depict the line machinery outside their footprints.
    for span in adjacent:
        if id(span) not in terrain:
            continue
        rail = _rope_altitude(span, terrain[id(span)], lifts)
        if rail is None:
            continue
        line = (span.rope[0] + span.rope[1]) / 2.
        if support.ll == span.supports[0]:
            along = span.along
        else:
            along, line, rail = span.length - span.along[::-1], line[::-1], rail[::-1]
        width = model.portal_bounds()
        half = (width[1] + width[3]) / 2.
        for distance in PORTAL_SEARCH_M:
            if distance + width[3] >= span.length - 2.:
                break
            interp = np.array([distance, distance + half, distance + width[3]])
            probe = np.column_stack([dnp.interp(interp, along, x) for x in line.T])
            w = _world(frame, probe)[:, :2]
            forward = _unit(w[-1] - w[0])
            if not clear(_envelope(w[0], forward, width)):
                continue
            ground = np.asarray(elev(*probe[:1].T), np.float64).reshape(-1)[0]
            wire = dnp.interp(distance + half, along, rail)
            if not model.PORTAL_MIN_ROPE_M <= wire - ground <= model.PORTAL_MAX_ROPE_M:
                continue
            _, _, base_z = geotiles.geodetic_to_world(frame, *probe[0], float(ground))
            _, _, head_z = geotiles.geodetic_to_world(frame, *probe[1], float(wire))
            if model.portal(mesh, (*w[0], base_z), forward, head_z=head_z):
                break


def _terrain(span, elev):
    n = len(span.along)
    source = np.vstack((span.rope.reshape(-1, 2), span.supports))
    height = np.asarray(elev(*source.T), np.float64).reshape(-1)
    return height[:2*n].reshape(2, n), height[2*n:]


def _adjustments(spans, terrain):
    """Shared tower-top adjustments from the terrain on both sides of each pylon."""
    lifts = defaultdict(float)
    for span in spans:
        surface, base = terrain[id(span)]
        adjust = np.asarray(span.tops) == PYLON_ROPE_M
        if not adjust.any() or not (np.isfinite(surface).all() and np.isfinite(base).all()):
            continue
        t = span.along / span.length
        a, b = base + span.tops
        straight = a + (b - a) * t
        # Preserve room for normal sag where possible. Near stations the rope is
        # fixed at its portal and the adjacent tower supplies the extra clearance.
        required = surface + MIN_CLEAR_M + min(2., span.length * .007) * 4. * t * (1. - t) - straight
        leverage = (1. - t) * adjust[0] + t * adjust[1]
        movable = leverage > .03
        if not movable.any():
            continue
        lift = min(MAX_PYLON_ROPE_M - PYLON_ROPE_M, float((required[:, movable] / leverage[movable]).max()))
        for ll, movable_end in zip(span.supports, adjust):
            if movable_end:
                lifts[ll] = max(lifts[ll], lift)
    return lifts


def _rope_altitude(span, terrain, lifts):
    surface, base = terrain
    a, b = base + span.tops + np.array([lifts.get(ll, 0.) for ll in span.supports])
    t = span.along / span.length
    straight = a + (b - a) * t
    clearance = straight - surface - MIN_CLEAR_M
    if not np.isfinite(clearance).all() or clearance.min() < 0.:
        return None
    profile = 4. * t * (1. - t)
    safe_sag = (clearance[:, 1:-1] / profile[1:-1]).min() if len(t) > 2 else math.inf
    return straight - min(10., span.length * .021, safe_sag) * profile


def _project_span(frame, box, span):
    points = span.rope.reshape(-1, 2)
    world = _world(frame, points)[:, :2].reshape(2, -1, 2)
    mid = (world[:, :-1] + world[:, 1:]) / 2.
    owns = geotiles.box_owns(box, mid[:, :, 0], mid[:, :, 1])
    return world, owns


def _render_span(mesh, frame, box, span, world, owns, terrain, lifts, budget):
    import frgondolamesh as model

    width = len(span.along)
    points = span.rope.reshape(-1, 2)
    h = _rope_altitude(span, terrain, lifts)
    if h is None:
        return
    _, _, z = geotiles.geodetic_to_world(frame, *points.T, np.tile(h, 2))
    lines = np.concatenate((world, z.reshape(2, width, 1)), axis=2)
    phase = span.offset + span.along
    for way, (line, own) in enumerate(zip(lines, owns)):
        indices = np.flatnonzero(own)[:budget[0]]
        if not len(indices):
            continue
        budget[0] -= len(indices)
        for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            model.cable(mesh, line[run[0]:run[-1]+2], CABLE_RADIUS_M)
        station = (phase + way * CABIN_STEP_M / 2.) // CABIN_STEP_M
        cabin_at = np.flatnonzero(np.diff(station) > 0) + 1
        for i in cabin_at:
            if (budget[1] == 0 or not geotiles.box_owns(box, *line[i, :2])
                    or not CABIN_FROM_SUPPORT_M <= span.along[i] <= span.length - CABIN_FROM_SUPPORT_M
                    or h[i] - terrain[0][way, i] < MIN_CABIN_ROPE_M):
                continue
            forward = _unit(line[i, :2] - line[i-1, :2]) * (1. if way == 0 else -1.)
            model.cabin(mesh, line[i], forward, variant=(int(station[i]) + way) % 3)
            budget[1] -= 1


def tile(frame, box, elev, *, clear=None):
    """One static scenery mesh for the tile. `elev(lat, lon)` returns geodetic terrain heights."""
    import frgondolamesh as model

    supports, spans = _nearby(frame, box)
    owned_supports = [support for support in supports if geotiles.box_owns(box, *_anchor(frame, support)[0])]
    plans = []
    for span in spans:
        world, owns = _project_span(frame, box, span)
        if owns.any():
            plans.append((span, world, owns))
    if not owned_supports and not plans:
        return None
    by_support = _catalogue()[2]
    heads = {s.ll for s in owned_supports}
    heads.update(ll for span, _, _ in plans for ll in span.supports)
    adjacent = {id(span): span for ll in sorted(heads) for span in by_support.get(ll, ())}
    terrain = {key: _terrain(span, elev) for key, span in adjacent.items()}
    lifts = _adjustments(adjacent.values(), terrain)
    mesh = signmesh.Mesh((box[0], box[1], 0.))
    mesh.materials = model.MATERIALS
    test_placement = clear if clear is not None else (lambda polygon: True)
    rendered = 0
    for support in owned_supports:
        before = len(mesh.t)
        _render_support(mesh, frame, box, support, elev, test_placement, lifts, terrain, by_support.get(support.ll, ()))
        rendered += len(mesh.t) > before
        if rendered >= MAX_SUPPORTS:
            break
    budget = [MAX_SEGMENTS, MAX_CABINS]
    for span, world, owns in plans:
        _render_span(mesh, frame, box, span, world, owns, terrain[id(span)], lifts, budget)
        if not budget[0]:
            break
    return mesh if mesh.t else None

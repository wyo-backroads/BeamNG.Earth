"""French toll structures on mapped toll lanes, with one owner for each site."""

from dataclasses import dataclass
from concurrent.futures import CancelledError
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import dnp

import drivefeat
import exitsigns
import geotiles
import mapcells
import mapgeom
import railtags
import signplacement

HALO_M = 105.
ADVANCE_STATIONS = (105., 90., 120., 75., 135., 60., 150.)
ADVANCE_MAX_M = max(ADVANCE_STATIONS)
LANE_MIN_M = 2.6
LANE_MAX_M = 4.1  # a broad rendered motorway shoulder does not become part of the booth opening
AXIS_DOT = .96
PAYMENTS = {
    'telepeage': ('payment:telepeage', 'payment:electronic_toll', 'payment:etc'),
    'card': ('payment:cards', 'payment:credit_cards', 'payment:debit_cards'),
    'cash': ('payment:cash', 'payment:coins', 'payment:notes'),
}


@dataclass(frozen=True)
class Site:
    id: str
    centre: tuple
    travel: tuple
    lanes: tuple
    pads: tuple
    supports: tuple
    width: float
    depth: float
    style: str
    name: str
    roof_id: str | None
    roof_way: str | None
    footprint: np.ndarray


@dataclass(frozen=True)
class Advance:
    id: str
    centre: tuple
    travel: tuple
    lanes: tuple
    supports: tuple
    width: float
    name: str


@dataclass(frozen=True)
class Roof:
    ring: np.ndarray
    way: str | None
    id: str | None = None
    name: str = ''


@dataclass(frozen=True)
class Crossing:
    id: str
    point: np.ndarray
    travel: np.ndarray
    tags: dict
    spec: object
    line: np.ndarray
    segment: int


@lru_cache(maxsize=1)
def _references():
    path = Path(__file__).with_name('data') / 'fr_toll_stations.json'
    return json.loads(path.read_text(encoding='utf-8'))['stations']


def _xy(frame, lon_lat):
    lon, lat = np.asarray(lon_lat, np.float64).T
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
    return np.column_stack((x, y))


def _overlaps(ring, box):
    return bool(np.all(ring.max(0) >= box[:2]) and np.all(ring.min(0) <= box[2:]))


def _source_roofs(md, keys, frame, points):
    seen = set()
    for key in keys:
        try:
            layer = md.cell(key, layers=('buildings',), kind='demand').layers.get('buildings')
        except CancelledError:
            raise
        except Exception:
            continue
        if layer is None:
            continue
        classes, tags = layer.attrs.get('class'), layer.attrs.get('tags')
        raw_ways = layer.attrs.get('src_record')
        if classes is None and tags is None:
            continue
        for i, ident in enumerate(layer.ids):
            if ident in seen or layer.kind[i] != mapgeom.POLYGON:
                continue
            seen.add(ident)
            raw = {}
            if tags is not None:
                try:
                    raw = json.loads(str(tags[i])) or {}
                except ValueError:
                    pass
            if not isinstance(raw, dict):
                raw = {}
            if (classes is None or str(classes[i]) != 'roof') and raw.get('building') != 'roof':
                continue
            for part in layer.parts(i):
                ring = signplacement.ring_of(_xy(frame, part[0])) if part else None
                if ring is not None and any(signplacement.inside(p, ring) for p in points):
                    way = railtags.way_id(str(raw_ways[i])) if raw_ways is not None else None
                    yield Roof(ring, way, str(ident), str(raw.get('name') or ''))


def _source(md, frame, box, context=None, margin=HALO_M):
    """The infrastructure layer supplies mapped crossings; reviewed OSM roofs supplement sparse cells."""
    x0, y0, x1, y1 = box
    halo = np.array((x0 - margin, y0 - margin, x1 + margin, y1 + margin))
    lat, lon, _ = frame.enu_to_geodetic(halo[[0, 2, 0, 2]], halo[[1, 1, 3, 3]], 0.)
    keys = mapcells.cells_for_points(lat, lon)
    nodes = []
    if hasattr(md, 'cell') and (not hasattr(context, 'cell') or _has_approach(context, keys, frame, halo)):
        nodes = [row for row in drivefeat.infra_points(md, keys, frame, ('toll_booth',))
                 if _overlaps(np.array([row[:2]]), halo)]
    roofs = []
    # Keep exact reviewed coordinates and identities when the same feature is also in Overture.
    for ref in _references():
        ring = _xy(frame, ref['roof'])
        if not _overlaps(ring, halo):
            continue
        for coords, item in zip(_xy(frame, [v['point'] for v in ref['nodes']]), ref['nodes']):
            coincident = [row for row in nodes if dnp.norm(coords - row[:2]) < 2.]
            tags = dict(item['tags'])
            if item.get('lanes') is not None:
                tags['lanes'] = item['lanes']
            for row in coincident:
                tags.update(row[3])
                nodes.remove(row)
            nodes.append((*map(float, coords), 'toll_booth', tags, str(item['id'])))
        roofs.append(Roof(ring, str(ref['roof_way'])))
    if nodes and hasattr(md, 'cell'):
        points = np.array([row[:2] for row in nodes])
        lat, lon, _ = frame.enu_to_geodetic(*points.T, 0.)
        roof_keys = mapcells.cells_for_points(lat, lon)
        mapped = list(_source_roofs(md, roof_keys, frame, points))
        roofs = [Roof(r.ring, r.way, next((v.id for v in mapped if v.way == r.way), None)) for r in roofs]
        reviewed = {r.way for r in roofs}
        roofs.extend(r for r in mapped if r.way not in reviewed)
    return nodes, roofs


def _has_approach(context, keys, frame, halo):
    for key in keys:
        try:
            roads = context.cell(key)
        except CancelledError:
            raise
        except Exception:
            continue
        if roads is None or not len(roads):
            continue
        classes = roads.attrs.get('class')
        if classes is None:
            continue
        major = np.isin(classes, ('motorway', 'trunk'))
        subtypes = roads.rules.get('subclass')
        if subtypes is not None:
            major[subtypes.feature[subtypes.value == 'link']] = True
        if major.any():
            bounds = roads.boxes(frame)[major]
            if np.any(np.all(bounds[:, :2] <= halo[2:], axis=1) & np.all(bounds[:, 2:] >= halo[:2], axis=1)):
                return True
    return False


def _options(tags, speed):
    values = tuple(name for name, keys in PAYMENTS.items()
                   if any(str(tags.get(key, '')).lower() == 'yes' for key in keys))
    if speed == 30 and 'telepeage' in values:
        values += ('30',)
    return values or ('arrow',)


def _crossings(nodes, pavements):
    outlines = exitsigns._outlines(pavements)
    result = []
    for x, y, kind, tags, ident in sorted(nodes, key=lambda row: str(row[4])):
        if kind != 'toll_booth' or str(tags.get('access', '')).lower() in ('private', 'no'):
            continue
        p = np.array([x, y], np.float64)
        close = np.flatnonzero(np.all(p + 4. >= outlines.lo, axis=1) & np.all(p - 4. <= outlines.hi, axis=1))
        roads = [pavements[i] for i in close if pavements[i][1].oneway and pavements[i][1].dir
                 and (pavements[i][1].link or pavements[i][1].cls in ('motorway', 'trunk'))]
        near = exitsigns._nearest(p, roads)
        if near is None or near[0] > min(4., near[2].width / 2.):
            continue
        _, _, spec, line, segment, _, foot, axis = near
        if any(dnp.norm(foot - c.point) < 2. for c in result):
            continue
        result.append(Crossing(str(ident), foot, axis * spec.dir, tags, spec, line, segment))
    return result


def _groups(crossings, roofs):
    """A shared mapped roof outranks separate names on its ramp and mainline booths."""
    left = list(crossings)
    for roof in roofs:
        group = [c for c in left if signplacement.inside(c.point, roof.ring)
                 or signplacement.distance(c.point, roof.ring) < 2.]
        if group:
            yield group, roof
            used = {c.id for c in group}
            left = [c for c in left if c.id not in used]
    while left:
        first = left.pop(0)
        side = np.array([first.travel[1], -first.travel[0]])
        group = [c for c in left if c.tags.get('name') == first.tags.get('name')
                 and abs(dnp.matmul(c.travel, first.travel)) >= AXIS_DOT
                 and abs(dnp.matmul(c.point - first.point, first.travel)) < 8.
                 and abs(dnp.matmul(c.point - first.point, side)) < 50.]
        yield [first] + group, None
        used = {c.id for c in group}
        left = [c for c in left if c.id not in used]


def _plan(frame, box, elev, chunks, group, roof, pavement):
    from frtolls import Foot, Lane, Pad

    major = min(group, key=lambda c: (c.spec.link, -(c.spec.lanes or 1), c.id))
    travel = major.travel
    right = np.array([travel[1], -travel[0]])
    axes = np.column_stack((right, travel))
    basis = roof.ring if roof is not None else np.asarray([c.point for c in group])
    local = dnp.matmul(basis - major.point, axes)
    low, high = local.min(0), local.max(0)
    mid = major.point + dnp.matmul(axes, (low + high) / 2.)
    if not geotiles.box_owns(box, *mid) or exitsigns._on_deck(mid, chunks, .8):
        return None
    lanes = []
    for c in group:
        axis_dot = float(dnp.matmul(c.travel, travel))
        if abs(axis_dot) < AXIS_DOT:
            return None
        count = str(c.tags.get('lanes', ''))
        n = int(count) if count.isdecimal() and len(count) <= 2 else c.spec.lanes or 1
        if not 1 <= n <= 12 or exitsigns._on_deck(c.point, chunks, .8):
            return None
        width = min((c.spec.drive_width or c.spec.width) / n, LANE_MAX_M)
        if width < LANE_MIN_M:
            return None
        lane_x = float(dnp.matmul(c.point - mid, right))
        for j in range(n):
            x = lane_x + (j - (n - 1) / 2.) * width * (1 if axis_dot > 0 else -1)
            lanes.append(Lane(x, width, 1 if axis_dot > 0 else -1, _options(c.tags, c.spec.kmh)))
    lanes.sort(key=lambda ln: ln.x)
    if any(a.x + a.width / 2. > b.x - b.width / 2. + .3 for a, b in zip(lanes, lanes[1:])):
        return None

    def at(x, y):
        return mid + right * x + travel * y

    def clear(x, y, radius):
        q = at(x, y)
        return pavement.clear(q, radius) and not exitsigns._on_deck(q, chunks, radius)

    def z(x, y):
        return exitsigns._ground_z(frame, elev, at(x, y))

    depth = float(np.clip(high[1] - low[1], 7., 24.))
    outer = min(lanes[0].x - lanes[0].width / 2., -5.), max(lanes[-1].x + lanes[-1].width / 2., 5.)
    roof_half = (high[0] - low[0]) / 2.
    edges = [min(outer[0] - 1., -roof_half + .5), max(outer[1] + 1., roof_half - .5)]
    gaps = [(a.x + a.width / 2., b.x - b.width / 2.) for a, b in zip(lanes, lanes[1:])]
    pads = []
    for a, b in gaps:
        if b - a < 1.2:
            continue
        x = (a + b) / 2.
        for w in (1.7, 1.3, .8):
            length = min(depth * .78, 9.)
            if b - a >= w + .25 and all(clear(x, d, w / 2. + .15) for d in (-length / 2., 0., length / 2.)):
                pads.append(Pad(x, 0., z(x, 0.), length, w, w >= 1.3))
                break
    if not any(p.booth for p in pads):
        # A compact plaza can have one continuous paved strip. Place a service island by an outside lane
        # only if its entire length fits beside the rendered road.
        length, w = min(depth * .70, 7.), 1.5
        outer_pad = next((x for reach in (1.10, 1.8, 2.5, 3.2, 4.0, 4.8)
                          for x in (outer[0] - reach, outer[1] + reach)
                          if all(clear(x, y, w / 2. + .15) for y in (-length / 2., 0., length / 2.))), None)
        if outer_pad is not None:
            pads.append(Pad(outer_pad, 0., z(outer_pad, 0.), length, w))
    supports = []
    near_y = depth / 3.
    for edge, side in zip(edges, (-1., 1.)):
        for offset in (0., 1., 2., 3.5, 5.):
            x = edge + side * offset
            if all(clear(x, y, .52) for y in (-near_y, near_y)):
                supports.extend(Foot(x, y, z(x, y)) for y in (-near_y, near_y))
                break
    if len(supports) != 4:
        return None
    for pad in pads:
        if pad.width >= 1.3:
            for y in (-near_y, near_y):
                if clear(pad.x, y, .52):
                    supports.append(Foot(pad.x, y, z(pad.x, y)))
    extent = [abs(foot.x) + .5 for foot in supports] + [abs(pad.x) + pad.width / 2. + .4 for pad in pads]
    width = float(2. * max(extent))
    ground = [z(ln.x, 0.) for ln in lanes]
    heights = ground + [f.z for f in supports] + [p.z for p in pads]
    if width > 120. or not np.isfinite(heights).all() or max(heights) - min(heights) > 1.6:
        return None
    footprint = roof.ring if roof else np.asarray([at(x, y) for x, y in (
        (-width / 2., -depth / 2.), (width / 2., -depth / 2.), (width / 2., depth / 2.), (-width / 2., depth / 2.))])
    footprint = np.vstack((footprint, footprint[0])) if not np.array_equal(footprint[0], footprint[-1]) else footprint
    ident = f'way:{roof.way}' if roof is not None and roof.way else f'booth:{major.id}'
    name = (roof.name if roof is not None else '') or str(major.tags.get('name') or '')
    style = 'wave' if (2. * roof_half if roof is not None else outer[1] - outer[0]) >= 30. else 'flat'
    return Site(ident, (*map(float, mid), float(max(ground))), tuple(map(float, travel)), tuple(lanes), tuple(pads),
                tuple(supports), width, depth, style, name,
                roof.id if roof is not None else None, roof.way if roof is not None else None, footprint)


def plans(frame, box, elev, pavements, nodes, roofs=(), chunks=()):
    if not nodes or not pavements:
        return []
    crossings = _crossings(nodes, pavements)
    pavement = signplacement.Context(exitsigns._outlines(pavements))
    return [site for group, roof in _groups(crossings, roofs)
            if (site := _plan(frame, box, elev, chunks, group, roof, pavement)) is not None]


def tile_plans(md, frame, box, elev, context, chunks=(), left_hand=False):
    """Find real locally mapped toll plazas independently of the highway sign index."""
    import euguardrails

    nodes, roofs = _source(md, frame, box, context)
    if not nodes:
        return []
    x, y = np.array([v[:2] for v in nodes]).T
    lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
    roads = context.pavements(frame, np.column_stack((lon, lat)), left_hand)
    return [s for s in plans(frame, box, elev, roads, nodes, roofs, chunks)
            if euguardrails.country_at(frame, s.centre) == 'FR']


def _upstream(crossing, pavements):
    """Walk the directed approach through its original ground roads, stopping at an ambiguous join."""
    import furniture

    spec = crossing.spec
    source = crossing.line
    i = crossing.segment
    before = source[:i + 1][::-1, :2] if spec.dir > 0 else source[i + 1:, :2]
    line = np.vstack((crossing.point, before))
    used = {id(source)}
    distance, head = 0., -crossing.travel
    for _ in range(24):
        arc = furniture._arclen(line)
        if arc[-1] > .01:
            yield distance, arc, line, spec
            distance += arc[-1]
            head = line[-1] - line[-2]
            head /= max(dnp.norm(head), 1e-9)
        if distance >= ADVANCE_MAX_M:
            return
        end = line[-1]
        candidates = []
        for _, way, points, _ in pavements:
            if id(points) in used or not way.oneway or not way.dir or way.cls != spec.cls or way.link != spec.link:
                continue
            upstream = points[::-1, :2] if way.dir > 0 else points[:, :2]
            if dnp.norm(upstream[0] - end) > 1.5:
                continue
            step = upstream[1] - upstream[0]
            aligned = dnp.matmul(step, head) / max(dnp.norm(step), 1e-9)
            if aligned > .8:
                candidates.append((float(aligned), id(points), upstream, way))
        candidates.sort(key=lambda c: -c[0])
        if not candidates or len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .08:
            return
        _, key, line, spec = candidates[0]
        used.add(key)


def _advance(frame, box, elev, site, crossing, side, pavements, pavement, chunks):
    import furniture
    from frtolls import Foot, Lane

    chain = list(_upstream(crossing, pavements))
    for distance in ADVANCE_STATIONS:
        part = next((item for item in chain if item[0] <= distance <= item[0] + item[1][-1]), None)
        if part is None:
            continue
        start, _, line, spec = part
        at, heading = furniture._at(line, np.array([distance - start]))
        q = at[0]
        travel = -heading[0]
        right = np.array([travel[1], -travel[0]])
        if exitsigns._on_deck(q, chunks, spec.width / 2.):
            continue
        n = min(12, spec.lanes or 1)
        lane_width = min((spec.drive_width or spec.width) / n, LANE_MAX_M)
        if lane_width < LANE_MIN_M:
            continue
        feet = []
        for lateral in (-1., 1.):
            for reach in (.85, 1.5, 2.5, 4.0):
                x = lateral * (spec.width / 2. + reach)
                p = q + x * right
                if pavement.clear(p, .52) and not exitsigns._on_deck(p, chunks, .52):
                    feet.append(Foot(x, 0., exitsigns._ground_z(frame, elev, p)))
                    break
        if len(feet) != 2:
            continue
        options = _options(crossing.tags, spec.kmh)
        lanes = tuple(Lane((j - (n - 1) / 2.) * lane_width, lane_width, 1, options) for j in range(n))
        ground = [exitsigns._ground_z(frame, elev, q + ln.x * right) for ln in lanes]
        heights = ground + [f.z for f in feet]
        if not np.isfinite(heights).all() or max(heights) - min(heights) > 1.6:
            continue
        if not geotiles.box_owns(box, *q):
            return None  # the first safe station is canonical even if the next tile owns it
        width = max(abs(f.x) + .5 for f in feet) * 2.
        return Advance(f'{site.id}:{side}', (*map(float, q), float(max(ground))), tuple(map(float, travel)), lanes,
                       tuple(feet), width, 'PÉAGE')
    return None


def tile_layout(md, frame, box, elev, context, chunks=(), left_hand=False):
    """Owned mapped shelters and one independently cleared advance span per directed approach."""
    import euguardrails

    nodes, roofs = _source(md, frame, box, context, margin=HALO_M + ADVANCE_MAX_M)
    if not nodes:
        return [], []
    x, y = np.array([v[:2] for v in nodes]).T
    lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
    roads = context.pavements(frame, np.column_stack((lon, lat)), left_hand)
    if not roads:
        return [], []
    pavement = signplacement.Context(exitsigns._outlines(roads))
    halo = tuple(v + d * ADVANCE_MAX_M for v, d in zip(box, (-1., -1., 1., 1.)))
    sites, advances = [], []
    for group, roof in _groups(_crossings(nodes, roads), roofs):
        site = _plan(frame, halo, elev, chunks, group, roof, pavement)
        if site is None or euguardrails.country_at(frame, site.centre) != 'FR':
            continue
        if geotiles.box_owns(box, *site.centre[:2]):
            sites.append(site)
        for side in (-1, 1):
            own = [c for c in group if dnp.matmul(c.travel, site.travel) * side > 0.]
            if not own:
                continue
            crossing = min(own, key=lambda c: (c.spec.link, -(c.spec.lanes or 1), c.id))
            advance = _advance(frame, box, elev, site, crossing, side, roads, pavement, chunks)
            if advance is not None and euguardrails.country_at(frame, advance.centre) == 'FR':
                advances.append(advance)
    return sites, advances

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
import roads
import signplacement
import signroads

HALO_M = 105.
ADVANCE_STATIONS = (105., 90., 120., 75., 135., 60., 150.)
ADVANCE_SPARE_STATIONS = (180., 210., 240.)
ADVANCE_GAP_M = 50.
ADVANCE_MAX_M = max(ADVANCE_SPARE_STATIONS)
# Every candidate stays in view of the tile owning any one of them, even when
# the chosen advance and the obstructing guide are on opposite sides of a seam.
ADVANCE_GUIDE_HALO_M = ADVANCE_MAX_M - min(ADVANCE_STATIONS) + ADVANCE_GAP_M + 20.
LANE_MIN_M = 2.6
AXIS_DOT = .96
ACCESS_MAX_M = .72
BOOTH_CLEAR_M = .12
VERGE_RAIL_OFFSET_M = 1.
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
    fid: str


@dataclass(frozen=True)
class ApproachBand:
    crossing: Crossing
    road: np.ndarray
    drive: np.ndarray
    direction: int
    paved_width: float
    lanes: tuple


@lru_cache(maxsize=1)
def _references():
    path = Path(__file__).with_name('data') / 'fr_toll_stations.json'
    return json.loads(path.read_text(encoding='utf-8'))['stations']


def replaces_roof(way):
    """Whether this reviewed OSM roof is drawn by the modular toll kit."""
    return way is not None and any(way == str(site['roof_way']) for site in _references())


def replacement_roofs(frame, box):
    """Identities of stock building roofs to remove in the vicinity of this tile."""
    import euguardrails

    if not (railtags.SIGNS_ON and euguardrails.enabled()):
        return frozenset()
    try:
        sites = _references()
    except (OSError, ValueError, KeyError):
        return frozenset()
    halo = np.asarray(box) + [-25., -25., 25., 25.]
    return frozenset(str(site['roof_way']) for site in sites
                     if _overlaps(_xy(frame, site['roof']), halo))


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


def _lane_options(tags, speed, count):
    if count == 1:
        return (_options(tags, speed),)
    options = [[] for _ in range(count)]
    for name, keys in PAYMENTS.items():
        for key in keys:
            values = str(tags.get(f'{key}:lanes', '')).lower().split('|')
            if len(values) == count:
                for i, value in enumerate(values):
                    if value.strip() in ('yes', 'designated', 'only') and name not in options[i]:
                        options[i].append(name)
    return tuple(tuple(v + (['30'] if speed == 30 and 'telepeage' in v else [])) or ('arrow',) for v in options)


def _mapped_barriers(md, frame, nodes):
    """Only toll neighbourhoods need an unobstructed access path to the road."""
    import guardrails

    if not nodes or not hasattr(md, 'cell'):
        return signplacement.Context()
    points = np.asarray([row[:2] for row in nodes])
    lo = points.min(0) - ADVANCE_MAX_M - 25.
    hi = points.max(0) + ADVANCE_MAX_M + 25.
    lat, lon, _ = frame.enu_to_geodetic(np.array([lo[0], hi[0], lo[0], hi[0]]),
                                        np.array([lo[1], lo[1], hi[1], hi[1]]), 0.)
    seen, lines = set(), []
    for key in mapcells.cells_for_points(lat, lon):
        try:
            layer = md.cell(key, layers=('infrastructure',), kind='demand').layers.get('infrastructure')
        except CancelledError:
            raise
        except Exception:
            continue
        if layer is None or not len(layer):
            continue
        bounds = layer.boxes(frame)
        near = (layer.kind == mapgeom.LINE) & np.all(bounds[:, :2] <= hi, axis=1) & np.all(bounds[:, 2:] >= lo, axis=1)
        for i in np.flatnonzero(near):
            ident = str(layer.ids[i])
            if ident in seen:
                continue
            seen.add(ident)
            kind = guardrails._barrier_kind(layer, i) or guardrails._osm_tags(layer, i).get('barrier')
            if kind not in (*guardrails.KINDS, 'fence', 'wall', 'retaining_wall', 'hedge'):
                continue
            for part in layer.parts(i):
                if part and len(part[0]) >= 2:
                    lines.append((.45, _xy(frame, part[0])))
    return signplacement.pavement(lines)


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
        _, fid, spec, line, segment, _, foot, axis = near
        if any(dnp.norm(foot - c.point) < 2. for c in result):
            continue
        result.append(Crossing(str(ident), foot, axis * spec.dir, tags, spec, line, segment, fid))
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


def _drive_line(line, spec):
    return roads.offset_polyline(line, spec.drive_offset) if spec.drive_offset else line


def _lateral_at(line, y, near):
    starts, ends = line[:-1, 1], line[1:, 1]
    dy = ends - starts
    hits = np.flatnonzero((np.abs(dy) > 1e-6) & (np.minimum(starts, ends) <= y) & (np.maximum(starts, ends) >= y))
    if not len(hits):
        return None
    i = int(hits[np.argmin(abs(hits - near))])
    t = (y - starts[i]) / dy[i]
    return float(line[i, 0] + t * (line[i+1, 0] - line[i, 0]))


def _band(crossing, centre, axes, depth, chunks):
    from frtolls import Lane

    spec = crossing.spec
    dot = float(dnp.matmul(crossing.travel, axes[:, 1]))
    if abs(dot) < AXIS_DOT or exitsigns._on_deck(crossing.point, chunks, .8):
        return None
    count = spec.lanes or 1
    width = (spec.drive_width or spec.width) / (abs(dot) * count)
    if not 1 <= count <= 12 or width < LANE_MIN_M:
        return None
    direction = 1 if dot > 0 else -1
    road = dnp.matmul(crossing.line[:, :2] - centre, axes)
    drive = dnp.matmul(_drive_line(crossing.line, spec)[:, :2] - centre, axes)
    lane_x = _lateral_at(drive, 0., crossing.segment)
    front_x = _lateral_at(drive, -direction * (depth / 2. + .07), crossing.segment)
    if lane_x is None:
        return None
    lanes = []
    for i, options in enumerate(_lane_options(crossing.tags, spec.kmh, count)):
        x = (i - (count - 1) / 2.) * width * direction
        lanes.append(Lane(lane_x + x, width, direction, options if front_x is not None else (),
                          front_x=None if front_x is None else front_x + x))
    return ApproachBand(crossing, road, drive, direction, spec.width / abs(dot), tuple(lanes))


def _estimated_rail(band, y):
    """The optional outer motorway verge rail lies one metre beyond this ribbon."""
    spec = band.crossing.spec
    if spec.cls != 'motorway' or spec.link:
        return None
    centre = _lateral_at(band.road, y, band.crossing.segment)
    if centre is None:
        return None
    return centre + band.direction * (band.paved_width / 2. + VERGE_RAIL_OFFSET_M)


def _booth_pad(band, side, depth, at, z, drive, barriers, chunks):
    from frtolls import Pad

    half_drive = sum(lane.width for lane in band.lanes) / 2.
    segment = band.crossing.segment
    for length in (min(depth * .64, 6.), 4.5):
        ys = np.linspace(-length / 2., length / 2., 5)
        axes = [_lateral_at(band.drive, y, segment) for y in ys]
        pavement = [_lateral_at(band.road, y, segment) for y in ys]
        if None in axes or None in pavement:
            continue
        edges = [x + side * half_drive for x in axes]
        near = side * (max(side * x for x in edges) + BOOTH_CLEAR_M)
        if any(side * (near - edge) > ACCESS_MAX_M or abs(near - centre) > band.paved_width / 2. - .12
               for edge, centre in zip(edges, pavement)):
            continue
        for width in (1.50, 1.30):
            x, far = near + side * width / 2., near + side * width
            rail = [_estimated_rail(band, y) for y in ys] if side == band.direction else [None] * len(ys)
            if any(r is not None and side * (r - far) < .28 for r in rail):
                continue
            for y, edge in zip(ys, edges):
                q = at(x, y)
                if (not drive.clear(q, width / 2. + .09) or exitsigns._on_deck(q, chunks, width / 2.)
                        or not barriers.visible(at(edge - side * .15, y), at(far, y), .12)):
                    break
            else:
                heights = [z(x, y) for y in ys]
                if not np.isfinite(heights).all() or max(heights) - min(heights) > .55:
                    continue
                if abs(heights[2] - z(edges[2] - side * .35, 0.)) > .33:
                    continue
                return Pad(x, 0., heights[2], length, width, direction=band.direction, side=-side)
    return None


def _divider_pads(band, bands, roof, depth, at, z, drive_rings, barriers, chunks):
    """A booth on a wide toll lane separator leaves four clear metres around each existing lane centre."""
    from frtolls import Pad, TOLL_OPENING_M

    crossing = band.crossing
    spec = crossing.spec
    count = len(band.lanes)
    width = (spec.drive_width or spec.width) / count
    if count < 2 or width < TOLL_OPENING_M + 1.30 + .18 or not signplacement.inside(crossing.point, roof.ring):
        return
    protected = [(TOLL_OPENING_M / 2., roads.offset_polyline(crossing.line, spec.drive_offset + offset))
                 for offset in (np.arange(count) - (count - 1) / 2.) * width]
    # Protect the full driving ribbon of every other road, including parallel ramps.
    others = [poly for fid, line, poly in drive_rings
              if fid != crossing.fid or not np.array_equal(line, crossing.line)]
    safe = signplacement.pavement(protected, others)
    lane_pairs = zip(band.lanes, band.lanes[1:])
    for a, b in lane_pairs:
        x = (a.x + b.x) / 2.
        pad = None
        for length in (min(depth * .64, 6.), 4.5):
            ys = np.linspace(-length / 2., length / 2., 13)
            pavement = [_lateral_at(band.road, y, crossing.segment) for y in ys]
            alignment = [_lateral_at(band.drive, y, crossing.segment) for y in ys]
            if None in pavement or None in alignment:
                continue
            center = len(ys) // 2
            destination = b.x - alignment[center]  # driver on the lane to the right of the booth sees the terminal
            for booth_width in (1.50, 1.30):
                # Overlapping sample discs cover the entire rectangular island and its margin.
                radius = dnp.hypot(booth_width / 2. + .09, (ys[1] - ys[0]) / 2.)
                if any(abs(x - centre) + radius > band.paved_width / 2. for centre in pavement):
                    continue
                for y, axis_x in zip(ys, alignment):
                    p = at(x, y)
                    if (not signplacement.inside(p, roof.ring) or signplacement.distance(p, roof.ring) < radius
                            or not safe.clear(p, radius) or not barriers.clear(p, radius)
                            or exitsigns._on_deck(p, chunks, radius)
                            or not barriers.visible(at(axis_x + destination, y), p, .12)
                            or any(r is not None and abs(r - x) < radius + .25
                                   for r in (_estimated_rail(c, y) for c in bands))):
                        break
                else:
                    heights = [z(x, y) for y in ys]
                    if not np.isfinite(heights).all() or max(heights) - min(heights) > .55:
                        continue
                    if abs(heights[center] - z(b.x, 0.)) > .33:
                        continue
                    pad = Pad(x, 0., heights[center], length, booth_width, direction=band.direction,
                              side=band.direction, divider=True)
                    break
            if pad is not None:
                yield pad
                break


def _inner_supports(bands, ys, outside, clear):
    """Intermediate columns of a wide canopy can stand on clear medians between roadway groups."""
    if outside[1] - outside[0] < 32.:
        return []
    spans = []
    for band in bands:
        xs = [_lateral_at(band.road, y, band.crossing.segment) for y in ys]
        if None not in xs:
            spans.append((min(xs) - band.paved_width / 2., max(xs) + band.paved_width / 2.))
    ordered = sorted(spans)
    supports = list(outside)
    for (_, a), (b, _) in zip(ordered, ordered[1:]):
        lo, hi = a + .55, b - .55
        if hi < lo:
            continue
        for portion in (.5, .25, .75, 0., 1.):
            x = lo + portion * (hi - lo)
            if all(abs(x - other) > 6. for other in supports) and all(clear(x, y, .52) for y in ys):
                supports.append(x)
                break
    return supports[len(outside):]


def _plan(frame, box, elev, chunks, group, roof, pavement, pavements, barriers):
    from frtolls import Foot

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
    depth = float(np.clip(high[1] - low[1], 7., 24.))
    bands = [_band(c, mid, axes, depth, chunks) for c in group]
    if any(b is None for b in bands):
        return None
    lanes = sorted((ln for band in bands for ln in band.lanes), key=lambda ln: ln.x)
    if any(b.x - a.x < LANE_MIN_M for a, b in zip(lanes, lanes[1:])):
        return None

    def at(x, y):
        return mid + right * x + travel * y

    def clear(x, y, radius):
        q = at(x, y)
        if not (pavement.clear(q, radius) and drive.clear(q, radius) and barriers.clear(q, radius)):
            return False
        if exitsigns._on_deck(q, chunks, radius):
            return False
        rails = [_estimated_rail(band, y) for band in bands]
        return all(r is None or abs(r - x) >= radius + .25 for r in rails)

    def z(x, y):
        return exitsigns._ground_z(frame, elev, at(x, y))

    radius = max(25., (high[0] - low[0]) / 2. + 15., max(abs(ln.x) + ln.width / 2. for ln in lanes) + 15.)
    close = exitsigns._near_rows(pavements, mid, radius)
    drive_rings = [(fid, line, signroads.polygon(_drive_line(line, sp), sp.drive_width or w))
                   for i in close for fid, sp, line, w in [pavements[i]]]
    drive = signplacement.Context([poly for _, _, poly in drive_rings])
    outer = min(lanes[0].x - lanes[0].width / 2., -5.), max(lanes[-1].x + lanes[-1].width / 2., 5.)
    roof_half = (high[0] - low[0]) / 2.
    edges = [min(outer[0] - 1., -roof_half + .5), max(outer[1] + 1., roof_half - .5)]
    pads = []
    for band in bands:
        # An attached median or verge can serve a lane; a freestanding booth on grass cannot.
        for side in (-band.direction, band.direction):
            pad = _booth_pad(band, side, depth, at, z, drive, barriers, chunks)
            if pad is not None and all(abs(pad.x - other.x) > (pad.width + other.width) / 2. + .25 for other in pads):
                pads.append(pad)
                break
    if roof is not None:
        for band in bands:
            pads.extend(_divider_pads(band, bands, roof, depth, at, z, drive_rings, barriers, chunks))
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
    outside = supports[0].x, supports[2].x
    for x in _inner_supports(bands, (-near_y, near_y), outside, clear):
        supports.extend(Foot(x, y, z(x, y)) for y in (-near_y, near_y))
    for pad in pads:
        if pad.divider:
            continue  # Booths occupy narrow islands; canopy columns stay entirely outside road ribbons.
        for y in (-near_y, near_y):
            if (abs(y) - pad.length / 2. > .4 and clear(pad.x, y, .52)
                    and all(abs(pad.x - other.x) >= .8 for other in supports if abs(y - other.y) < .72)):
                supports.append(Foot(pad.x, y, z(pad.x, y)))
    extent = [abs(foot.x) + .5 for foot in supports] + [abs(pad.x) + pad.width / 2. + .4 for pad in pads]
    width = float(2. * max(extent))
    ground = [z(ln.x, 0.) for ln in lanes]
    ground.extend(z(ln.front_x, -ln.direction * depth / 2.) for ln in lanes if ln.front_x is not None)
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


def plans(frame, box, elev, pavements, nodes, roofs=(), chunks=(), barriers=None):
    if not nodes or not pavements:
        return []
    crossings = _crossings(nodes, pavements)
    pavement = signplacement.Context(exitsigns._outlines(pavements))
    if barriers is None:
        barriers = signplacement.Context()
    return [site for group, roof in _groups(crossings, roofs)
            if (site := _plan(frame, box, elev, chunks, group, roof, pavement, pavements, barriers)) is not None]


def tile_plans(md, frame, box, elev, context, chunks=(), left_hand=False):
    """Find real locally mapped toll plazas independently of the highway sign index."""
    import euguardrails

    nodes, roofs = _source(md, frame, box, context)
    if not nodes:
        return []
    x, y = np.array([v[:2] for v in nodes]).T
    lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
    roads = context.pavements(frame, np.column_stack((lon, lat)), left_hand)
    barriers = _mapped_barriers(md, frame, nodes)
    return [s for s in plans(frame, box, elev, roads, nodes, roofs, chunks, barriers)
            if euguardrails.country_at(frame, s.centre) == 'FR']


def _upstream(crossing, pavements, limit):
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
        if distance >= limit:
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


def _guide_conflict(sign, gantries):
    """Leave a clear stretch of approach between supports spanning the same pavement."""
    travel = np.asarray(sign.travel)
    right = np.array([travel[1], -travel[0]])
    half_width = sign.width / 2.
    for guide in gantries:
        axis = np.asarray(guide['travel'])
        across = np.array([axis[1], -axis[0]])
        ends = np.asarray(guide['centre'][:2]) - sign.centre[:2] + np.asarray(guide['poles'])[:, None] * across
        along, lateral = dnp.matmul(ends, travel), dnp.matmul(ends, right)
        # Across a junction, check the physical crossing instead of spacing
        # separate approaches as if they were one continuous carriageway.
        gap = ADVANCE_GAP_M if abs(dnp.dot(travel, axis)) >= AXIS_DOT else 12.
        if (along.min() < gap and along.max() > -gap and
                lateral.min() < half_width + .65 and lateral.max() > -half_width - .65):
            return True
    return False


def _advance(frame, box, elev, site, crossing, side, pavements, pavement, barriers, chunks, blocked):
    import furniture
    from frtolls import Foot, Lane, SUPPORT_HALF_M, _across_clear

    distances = ADVANCE_STATIONS + ADVANCE_SPARE_STATIONS if blocked else ADVANCE_STATIONS
    chain = list(_upstream(crossing, pavements, max(distances)))
    crossing_count = str(crossing.tags.get('lanes', crossing.spec.lanes or 1))
    blocked_at = None
    for distance in distances:
        if blocked_at is not None and distance <= blocked_at:
            continue
        if blocked_at is None and distance in ADVANCE_SPARE_STATIONS:
            break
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
        n = spec.lanes or 1
        lane_width = (spec.drive_width or spec.width) / n
        if not 1 <= n <= 12 or lane_width < LANE_MIN_M:
            continue
        options = _lane_options(crossing.tags, spec.kmh, n) if crossing_count == str(n) else [('arrow',)] * n
        driving_centre = -spec.dir * spec.drive_offset
        lanes = tuple(Lane(driving_centre + (j - (n - 1) / 2.) * lane_width, lane_width, 1, payment)
                      for j, payment in enumerate(options))
        feet = []
        for lateral in (-1., 1.):
            for reach in (.85, 1.5, 2.5, 4.0):
                x = lateral * (spec.width / 2. + reach)
                if not _across_clear(x, SUPPORT_HALF_M, lanes):
                    continue
                p = q + x * right
                if pavement.clear(p, .52) and barriers.clear(p, .52) and not exitsigns._on_deck(p, chunks, .52):
                    feet.append(Foot(x, 0., exitsigns._ground_z(frame, elev, p)))
                    break
        if len(feet) != 2:
            continue
        ground = [exitsigns._ground_z(frame, elev, q + ln.x * right) for ln in lanes]
        heights = ground + [f.z for f in feet]
        if not np.isfinite(heights).all() or max(heights) - min(heights) > 1.6:
            continue
        width = max(abs(f.x) + .5 for f in feet) * 2.
        candidate = Advance(f'{site.id}:{side}', (*map(float, q), float(max(ground))), tuple(map(float, travel)),
                            lanes, tuple(feet), width, 'PÉAGE')
        if blocked and blocked(candidate):
            blocked_at = distance
            continue
        # The first clear station is canonical even when the next tile owns it.
        return candidate if geotiles.box_owns(box, *q) else None
    return None


def tile_layout(md, frame, box, elev, context, chunks=(), left_hand=False, *, guide_gantries=None):
    """Owned shelters and a safely spaced advance span on each directed approach."""
    from dem import DemUnavailable
    import euguardrails
    import revisit

    limit = ADVANCE_MAX_M if guide_gantries else max(ADVANCE_STATIONS)
    nodes, roofs = _source(md, frame, box, context, margin=HALO_M + limit)
    if not nodes:
        return [], []
    x, y = np.array([v[:2] for v in nodes]).T
    lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
    roads = context.pavements(frame, np.column_stack((lon, lat)), left_hand)
    if not roads:
        return [], []
    pavement = signplacement.Context(exitsigns._outlines(roads))
    barriers = _mapped_barriers(md, frame, nodes)
    halo = tuple(v + d * limit for v, d in zip(box, (-1., -1., 1., 1.)))
    nearby = None

    def blocked(sign):
        nonlocal nearby
        if nearby is None:
            nearby = tuple(guide_gantries())
        return _guide_conflict(sign, nearby)

    sites, advances = [], []
    for group, roof in _groups(_crossings(nodes, roads), roofs):
        try:
            site = _plan(frame, halo, elev, chunks, group, roof, pavement, roads, barriers=barriers)
        except DemUnavailable:
            revisit.fault(here=True)
            continue
        if site is None or euguardrails.country_at(frame, site.centre) != 'FR':
            continue
        if geotiles.box_owns(box, *site.centre[:2]):
            sites.append(site)
        for side in (-1, 1):
            own = [c for c in group if dnp.matmul(c.travel, site.travel) * side > 0.]
            if not own:
                continue
            crossing = min(own, key=lambda c: (c.spec.link, -(c.spec.lanes or 1), c.id))
            try:
                advance = _advance(frame, box, elev, site, crossing, side, roads, pavement, barriers, chunks,
                                   blocked if guide_gantries else None)
            except DemUnavailable:
                revisit.fault(here=True)
                continue
            if advance is not None and euguardrails.country_at(frame, advance.centre) == 'FR':
                advances.append(advance)
    return sites, advances

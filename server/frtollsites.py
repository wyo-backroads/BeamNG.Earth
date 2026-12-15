"""French toll structures on mapped toll lanes, with one owner for each site."""

from collections import defaultdict
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import logging
import math
from pathlib import Path
import re
import unicodedata

import numpy as np
import dnp

import drivefeat
import exitsigns
import frfreeflow
import frtollsource
import geotiles
import mapcells
import mapgeom
import railtags
import roads
import signplacement
import signroads

HALO_M = 105.
MAX_ROOF_SPAN_M = 280.
ROOF_REACH_M = MAX_ROOF_SPAN_M / 2. + 25.
ADVANCE_STATIONS = (105., 90., 120., 75., 135., 60., 150.)
ADVANCE_SPARE_STATIONS = (180., 210., 240.)
ADVANCE_SHORT_STATIONS = (48., 36., 28.)
ADVANCE_GAP_M = 50.
ADVANCE_MAX_M = max(ADVANCE_SPARE_STATIONS)
COUNTDOWN_STATIONS = (1000, 750, 500, 250)
PAYMENT_STATION_M = 600
# VINCI identifies the two Lançon A7 directions as offering télépéage sans arrêt.
# https://radio.vinci-autoroutes.com/article/passer-le-peage-presque-sans-s-arreter-4276
REVIEWED_STOPLESS = {'26410395', '26410440'}
# The A7 Lançon operations spur is private and gated (OSM n2430619384).
# Overture retains the way id but does not carry access on its road ribbon.
PRIVATE_SERVICE_WAYS = {111773606}
# The short notice's tile also checks the 250 m board and its immediate competitors across a seam.
COUNTDOWN_MARGIN_M = 315.
# Every candidate stays in view of the tile owning any one of them, even when
# the chosen advance and the obstructing guide are on opposite sides of a seam.
ADVANCE_GUIDE_HALO_M = ADVANCE_MAX_M - min(ADVANCE_SHORT_STATIONS) + ADVANCE_GAP_M + 20.
LANE_MIN_M = 2.6
AXIS_DOT = .96
ACCESS_MAX_M = .72
BOOTH_CLEAR_M = .12
VERGE_RAIL_OFFSET_M = 1.
TOLL_PASSAGE_SHIFT_M = .92
TOLL_PASSAGE_TAPER_M = 6.
# Mer's Overture 2026-11-18 ribbon still uses D205 w446900301, which
# contained the booth n448438837 through OSM way version 2. Retain the
# historical identity only for this node, after the tight placement match.
HISTORICAL_CROSSINGS = {'448438837': 446900301}
log = logging.getLogger('earthd.frtollsites')
PAYMENTS = {
    'telepeage': ('payment:telepeage', 'payment:electronic_toll', 'payment:etc', 'payment:liber-t'),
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
    replaces_roof: bool = False
    modules: tuple = ()
    unmatched_equipment: tuple = ()
    unserved_lanes: tuple = ()


@dataclass(frozen=True)
class Advance:
    id: str
    centre: tuple
    travel: tuple
    lanes: tuple
    supports: tuple
    width: float
    name: str
    roadside: bool = False
    distance_m: int | None = None
    profile: object | None = None


@dataclass(frozen=True)
class Roof:
    ring: np.ndarray
    way: str | None
    id: str | None = None
    name: str = ''
    replaceable: bool = True
    tagged: bool = False
    stock_slab: bool = False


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
    offset: float = math.inf


@dataclass(frozen=True)
class ApproachBand:
    crossing: Crossing
    road: np.ndarray
    drive: np.ndarray
    direction: int
    paved_width: float
    lanes: tuple
    sources: tuple
    paint_axis: np.ndarray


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


def open_roof(cls, tags):
    """A mapped canopy can also be stored as building=yes with no walls."""
    return (cls == 'roof' or tags.get('building') == 'roof'
            or cls in ('', 'yes', 'building', 'unknown') and tags.get('wall') == 'no')


def canopy_class(layer, i, cls):
    """Ignore only generic business uses inferred from a survey of an anonymous shell."""
    estimated = layer.attrs.get('_bdtopo_business')
    if cls in ('commercial', 'industrial') and estimated is not None and estimated[i]:
        return ''
    return cls


def untyped_roof(layer, i, cls, tags, ring, verified):
    """Recognize an untyped canopy from verified public toll lanes inside its outline."""
    if canopy_class(layer, i, cls) not in ('', 'yes', 'building', 'unknown') or not verified:
        return False
    # Survey attribution and a generic building designation say nothing about use.
    # A named shop, office, gallery or enclosed station must retain its own walls.
    if (tags.get('building', 'yes') not in ('yes', 'building')
            or set(tags) - {'building', 'source', 'source:geometry', 'operator', 'height', 'roof:shape', 'name'}
            or tags.get('roof:shape', 'flat') != 'flat'):
        return False
    attrs = layer.attrs
    records = attrs.get('src_record')
    levels = attrs.get('level')
    if levels is not None and np.isfinite(levels[i]) and levels[i] > 1.:
        return False
    shapes, names = attrs.get('roof_shape'), attrs.get('name')
    if shapes is not None and str(shapes[i] or '').lower() not in ('', 'nan', 'none', 'flat'):
        return False
    # Overture can keep the name of a toll barrier but lose its open-roof
    # class. Require multiple separated lane matches below for these. A
    # neighbouring named shop, toll office or elevated gallery is not a roof.
    name = unicodedata.normalize('NFC', str(tags.get('name') or (names[i] if names is not None else '') or ''))
    name = name.casefold().strip()
    named = name not in ('', 'none', 'nan')
    if named and (not re.match(r'^(?:(?:gare|barri[èe]re|station) (?:de )?)?p[ée]age\b', name)
                  or re.search(r'\b(?:bureau|bureaux|centre|administration|boutique|local|service|galerie)\b', name)):
        return False
    floors, heights = attrs.get('num_floors'), attrs.get('height')
    if floors is not None and np.isfinite(floors[i]):
        measured = attrs.get('_bdtopo_floors')
        if floors[i] != 1. or measured is None or not measured[i]:
            return False
    if heights is not None and np.isfinite(heights[i]) and heights[i] > 10.:
        return False
    import buildings
    centre, axis, half_span, half_depth = buildings.oriented_box(ring)
    if not (8. <= half_span <= MAX_ROOF_SPAN_M / 2. and 2.5 <= half_depth <= 12.):
        return False
    offsets = [float(dnp.dot(np.subtract(p, centre), axis)) for p in verified if signplacement.inside(p, ring)]
    if not offsets:
        return False
    if named:
        if levels is not None and np.isfinite(levels[i]) and levels[i] > 0.:
            return False
        return (half_span >= 1.5 * half_depth and max(offsets) - min(offsets) >= 4.
                and min(map(abs, offsets)) < .8 * half_span)
    if (records is not None and railtags.way_id(str(records[i])) is not None and half_span <= 45.
            and min(map(abs, offsets)) < .8 * half_span):
        return True
    # A survey shell can lack any OSM identity. Require a long, narrow outline
    # spanning distinct toll lanes rather than a point somewhere inside a building.
    return half_span >= 1.8 * half_depth and max(offsets) - min(offsets) >= 4.


def _source_roofs(md, keys, frame, points, verified=()):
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
        classes, tags, names = (layer.attrs.get(k) for k in ('class', 'tags', 'name'))
        raw_ways = layer.attrs.get('src_record')
        if classes is None and tags is None:
            continue
        low, high = points.min(0), points.max(0)
        bounds = layer.boxes(frame)
        near = ((layer.kind == mapgeom.POLYGON) & np.all(bounds[:, :2] <= high, axis=1)
                & np.all(bounds[:, 2:] >= low, axis=1))
        for i in np.flatnonzero(near):
            ident = layer.ids[i]
            if ident in seen:
                continue
            cls = canopy_class(layer, i, str(classes[i] or '') if classes is not None else '')
            encoded = str(tags[i]) if tags is not None else ''
            if not verified and cls != 'roof' and '"roof"' not in encoded and '"wall"' not in encoded:
                continue
            raw = {}
            if encoded:
                try:
                    raw = json.loads(encoded) or {}
                except ValueError:
                    pass
            if not isinstance(raw, dict):
                raw = {}
            explicit = open_roof(cls, raw)
            if not explicit and (not verified or cls not in ('', 'yes', 'building', 'unknown')):
                continue
            parts = layer.parts(i)
            single = len(parts) == 1 and len(parts[0]) == 1
            tagged = raw.get('barrier') == 'toll_booth' or raw.get('amenity') in ('toll_booth', 'toll_plaza')
            minimums = layer.attrs.get('min_height')
            elevated = minimums is not None and np.isfinite(minimums[i]) and minimums[i] > .50
            functional = (elevated or raw.get('bridge') not in (None, '', 'no', '0', 'false')
                          or raw.get('man_made') == 'bridge' or raw.get('wall') == 'yes'
                          or (not tagged and bool(raw.get('amenity') or raw.get('public_transport') or raw.get('shop'))))
            name = str(raw.get('name') or (names[i] if names is not None else '')).strip()
            if name.lower() in ('nan', 'none'):
                name = ''
            for part in parts:
                ring = signplacement.ring_of(_xy(frame, part[0])) if part else None
                if ring is not None and any(signplacement.inside(p, ring) for p in points):
                    if not explicit and not (single and not functional and untyped_roof(layer, i, cls, raw, ring, verified)):
                        continue
                    seen.add(ident)
                    way = railtags.way_id(str(raw_ways[i])) if raw_ways is not None else None
                    yield Roof(ring, way, str(ident), name,
                               not functional and len(parts) == 1 and len(part) == 1, tagged)


def _source(md, frame, box, context=None, margin=HALO_M, *, physical=False):
    """The infrastructure layer supplies mapped crossings; reviewed OSM roofs supplement sparse cells."""
    x0, y0, x1, y1 = box
    halo = np.array((x0 - margin, y0 - margin, x1 + margin, y1 + margin))
    lat, lon, _ = frame.enu_to_geodetic(halo[[0, 2, 0, 2]], halo[[1, 1, 3, 3]], 0.)
    keys = mapcells.cells_for_points(lat, lon)
    nodes = frtollsource.nodes(frame, halo)
    if hasattr(md, 'cell') and (physical or not hasattr(context, 'cell') or _has_approach(context, keys, frame, halo)):
        for row in drivefeat.infra_points(md, keys, frame, ('toll_booth',)):
            if not _overlaps(np.array([row[:2]]), halo):
                continue
            matches = [i for i, other in enumerate(nodes) if row[4] == other[4]
                       or (str(other[4]).isdecimal() and dnp.norm(np.subtract(other[:2], row[:2])) < 2.)]
            if len(matches) == 1:
                i, = matches
                x, y, kind, tags, ident = nodes[i]
                nodes[i] = (x, y, kind, dict(row[3], **tags), ident)
            else:
                nodes.append(row)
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
        roofs.append(Roof(ring, str(ref['roof_way']), tagged=True))
    if nodes and hasattr(md, 'cell'):
        points = np.array([row[:2] for row in nodes])
        lat, lon, _ = frame.enu_to_geodetic(*points.T, 0.)
        roof_keys = mapcells.cells_for_points(lat, lon)
        verified = tuple(row[:2] for row in nodes if row[3].get('osm_toll_ways') and frtollsource.public(row[3]))
        mapped = list(_source_roofs(md, roof_keys, frame, points, verified))
        roofs = [Roof(r.ring, r.way, next((v.id for v in mapped if v.way == r.way), None), tagged=True) for r in roofs]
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


def _lane_tag(tags, key, count):
    entries = tuple(value.strip().lower() for value in str(tags.get(key, '')).split('|'))
    return entries if len(entries) == count else ('',)*count


def _payment_advance_profile(crossing):
    from frtolls import ApproachProfile

    way = str(exitsigns._way_id(crossing.fid))
    mapped = (crossing.tags.get('osm_toll_payment') or {}).get(way)
    tags = {**mapped, **crossing.tags} if mapped else crossing.tags
    count = crossing.spec.lanes or 1
    selected = []
    raw_count = (tags.get('osm_toll_lanes') or {}).get(way, tags.get('lanes', count))
    if str(raw_count) == str(count):
        stopless = _lane_tag(tags, 'toll:express:lanes', count)
        electronic = [_lane_tag(tags, key+':lanes', count) for key in PAYMENTS['telepeage']]
        for i, declared in enumerate(zip(*electronic)):
            if stopless[i] == 'yes' and any(v in ('yes', 'designated', 'only') for v in declared):
                selected.append(i)
    side = ''
    if 0 < len(selected) < count:
        if selected == list(range(len(selected))):
            side = 'left'
        elif selected == list(range(count-len(selected), count)):
            side = 'right'
    vehicles = []
    if side:
        for key, icon in (('motorcar:lanes', 'car'), ('hgv:lanes', 'truck')):
            access = _lane_tag(tags, key, count)
            if all(access[i] in ('yes', 'designated') for i in selected):
                vehicles.append(icon)
    if selected or crossing.id in REVIEWED_STOPLESS:
        return ApproachProfile('stopless', side=side, vehicles=tuple(vehicles))
    if ('telepeage' in _options(tags, None) or
            any('telepeage' in options for options in _lane_options(tags, None, count))):
        return ApproachProfile('telepeage')
    return None


def _mapped_barriers(md, frame, nodes, *, search_box=None):
    """Only toll neighbourhoods need an unobstructed access path to the road."""
    import guardrails

    if not nodes or not hasattr(md, 'cell'):
        return signplacement.Context()
    if search_box is None:
        points = np.asarray([row[:2] for row in nodes])
        lo = points.min(0) - ADVANCE_MAX_M - 25.
        hi = points.max(0) + ADVANCE_MAX_M + 25.
    else:
        lo, hi = np.asarray(search_box).reshape(2, 2)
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


def _crossings(nodes, pavements, roofs=(), *, physical=False, two_way=False, required_kind='toll_booth'):
    outlines = exitsigns._outlines(pavements)
    result = []
    for x, y, kind, tags, ident in sorted(nodes, key=lambda row: (not str(row[4]).isdecimal(), str(row[4]))):
        if kind != required_kind or not frtollsource.public(tags):
            continue
        p = np.array([x, y], np.float64)
        close = np.flatnonzero(np.all(p + 4. >= outlines.lo, axis=1) & np.all(p - 4. <= outlines.hi, axis=1))
        under_roof = any(roof.replaceable and signplacement.inside(p, roof.ring) for roof in roofs)
        ways = set(tags.get('osm_toll_ways', ()))
        if two_way and (historical := HISTORICAL_CROSSINGS.get(str(ident))) is not None:
            ways.add(historical)
        roads, exact = [], []
        for i in close:
            row = pavements[i]
            fid, spec, _, _ = row
            direct = spec.oneway and spec.dir
            exact_way = exitsigns._way_id(fid) in ways
            if (spec.cls not in frtollsource.ROAD_CLASSES or
                    not (physical or direct or (two_way and not spec.oneway and exact_way))):
                continue
            if exact_way:
                exact.append(row)
            if spec.link or spec.cls in ('motorway', 'trunk') or (physical and spec.cls != 'unknown'):
                roads.append(row)
        near = exitsigns._nearest(p, exact or roads)
        if near is None or near[0] > min(4., near[2].width / 2.):
            continue
        if not exact:
            local = not near[2].link and near[2].cls not in ('motorway', 'trunk')
            if local and near[0] > (.8 if under_roof else 1.2):
                continue
            alternatives = [exitsigns._nearest(p, [row]) for row in roads if row[0] != near[1]]
            if any(other is not None and other[0] < near[0] + 1.2
                   and dnp.norm(other[6] - near[6]) > .6 for other in alternatives):
                continue
        _, fid, spec, line, segment, _, foot, axis = near
        if any(dnp.norm(foot - c.point) < 2. for c in result):
            continue
        result.append(Crossing(str(ident), foot, axis * (spec.dir or 1), tags, spec, line, segment, fid,
                               float(near[0])))
    return result


def _groups(crossings, roofs):
    """A shared mapped roof outranks separate names on its ramp and mainline booths."""
    left = list(crossings)
    for roof in sorted(roofs, key=lambda r: (not r.tagged, not r.replaceable, r.way or '', r.id or '')):
        group = [c for c in left if signplacement.inside(c.point, roof.ring)
                 or signplacement.distance(c.point, roof.ring) < 2.]
        if group:
            yield group, roof
            used = {c.id for c in group}
            left = [c for c in left if c.id not in used]
    while left:
        first = left.pop(0)
        side = np.array([first.travel[1], -first.travel[0]])
        group = [c for c in left if c.tags.get('gantry') == first.tags.get('gantry')
                 and (first.tags.get('gantry') or c.tags.get('name') == first.tags.get('name'))
                 and abs(dnp.matmul(c.travel, first.travel)) >= AXIS_DOT
                 and abs(dnp.matmul(c.point - first.point, first.travel)) < 8.
                 and abs(dnp.matmul(c.point - first.point, side)) < 50.]
        yield [first] + group, None
        used = {c.id for c in group}
        left = [c for c in left if c.id not in used]


def _paint_offset(spec):
    return spec.drive_offset if spec.paint_offset is None else spec.paint_offset


def _drive_line(line, spec, paint_axes=None):
    if paint_axes is not None and id(line) in paint_axes:
        return paint_axes[id(line)]
    offset = _paint_offset(spec)
    return roads.offset_polyline(line, offset) if offset else line


def _lateral_at(line, y, near):
    starts, ends = line[:-1, 1], line[1:, 1]
    dy = ends - starts
    hits = np.flatnonzero((np.abs(dy) > 1e-6) & (np.minimum(starts, ends) <= y) & (np.maximum(starts, ends) >= y))
    if not len(hits):
        return None
    i = int(hits[np.argmin(abs(hits - near))])
    t = (y - starts[i]) / dy[i]
    return float(line[i, 0] + t * (line[i+1, 0] - line[i, 0]))


def _joined_crossing(crossing, pavements):
    """Join compatible toll ribbons where the source way ends at the booth."""
    spec = crossing.spec
    sources = [(crossing.fid, crossing.line)]
    ways = set(crossing.tags.get('osm_toll_ways', ()))
    paint_axes = getattr(pavements, 'paint_axes', {})
    paint = paint_axes.get(id(crossing.line))
    if not ways:
        return crossing, tuple(sources), paint
    direction = spec.dir or 1
    path = crossing.line[::direction]
    offset = direction * _paint_offset(spec)
    painted = _drive_line(crossing.line, spec, paint_axes)[::direction]
    have_shift = paint is not None
    for at_start in (True, False):
        end = 0 if at_start else -1
        if dnp.norm(path[end, :2] - crossing.point) > 7.:
            continue
        axis = path[1, :2] - path[0, :2] if at_start else path[-1, :2] - path[-2, :2]
        candidates = []
        for fid, other, raw, _ in pavements:
            if (raw is crossing.line or other.oneway != spec.oneway or (other.oneway and not other.dir)
                    or (not spec.oneway and exitsigns._way_id(fid) not in ways)
                    or len(raw) < 2 or (spec.cls, spec.link, spec.lanes) != (other.cls, other.link, other.lanes)
                    or abs(spec.width - other.width) > .08
                    or abs((spec.drive_width or spec.width) - (other.drive_width or other.width)) > .08):
                continue
            for orientation in (other.dir,) if other.oneway else (1, -1):
                if abs(offset - orientation * _paint_offset(other)) > .05:
                    continue
                line = raw[::orientation]
                join = -1 if at_start else 0
                if dnp.norm(line[join, :2] - path[end, :2]) > 1.2:
                    continue
                leg = line[-1, :2] - line[-2, :2] if at_start else line[1, :2] - line[0, :2]
                if dnp.dot(leg, axis) > .985 * dnp.norm(leg) * dnp.norm(axis):
                    moved = _drive_line(raw, other, paint_axes)[::orientation]
                    shifted = have_shift or id(raw) in paint_axes
                    if not shifted or dnp.norm(moved[join, :2] - painted[end, :2]) < .35:
                        candidates.append((fid, raw, line, moved, shifted))
        if exact := [c for c in candidates if exitsigns._way_id(c[0]) in ways]:
            candidates = exact
        if len(candidates) == 1:
            fid, raw, line, moved, have_shift = candidates[0]
            path = np.vstack((line[:-1], path)) if at_start else np.vstack((path, line[1:]))
            painted = np.vstack((moved[:-1], painted)) if at_start else np.vstack((painted, moved[1:]))
            sources.append((fid, raw))
    if len(sources) == 1:
        return crossing, tuple(sources), paint
    joined = spec._replace(dir=1 if spec.oneway else 0, drive_offset=direction * spec.drive_offset, paint_offset=offset)
    segment = exitsigns._nearest(crossing.point, [(crossing.fid, joined, path, spec.width)])[4]
    return replace(crossing, spec=joined, line=path, segment=segment), tuple(sources), painted if have_shift else None


def _exact_crossing(crossing):
    way = exitsigns._way_id(crossing.fid)
    return way is not None and (way in crossing.tags.get('osm_toll_ways', ())
                                or way == HISTORICAL_CROSSINGS.get(crossing.id))


def _divider_supported(crossing):
    """A merged Overture mainline can change way ID at a surveyed booth.
    Accept its unambiguous centreline match only for clearance-tested divider
    equipment. Do not turn a geometric association into a way or sign match."""
    tags, road = crossing.tags, crossing.spec
    if not (tags.get('operator') and tags.get('osm_toll_mainline')):
        return False
    return _exact_crossing(crossing) or (
        crossing.offset <= .35 and not road.link and road.oneway and road.cls == 'motorway'
        and bool(tags.get('osm_toll_ways') and tags.get('highway:ref') and tags.get('name'))
    )


def _band(crossing, centre, axes, depth, chunks, pavements=()):
    from frtolls import Lane

    if crossing.spec.oneway or (crossing.spec.link and _exact_crossing(crossing)):
        crossing, sources, paint = _joined_crossing(crossing, pavements)
    else:
        sources = ((crossing.fid, crossing.line),)
        paint = None
    spec = crossing.spec
    dot = float(dnp.matmul(crossing.travel, axes[:, 1]))
    if abs(dot) < AXIS_DOT or exitsigns._on_deck(crossing.point, chunks, .8):
        return None
    count = spec.lanes or (1 if spec.oneway else 2)
    width = (spec.drive_width or spec.width) / (abs(dot) * count)
    if not 1 <= count <= 12 or width < LANE_MIN_M or (not spec.oneway and count % 2):
        return None
    road = dnp.matmul(crossing.line[:, :2] - centre, axes)
    paint = _drive_line(crossing.line, spec) if paint is None else paint
    drive = dnp.matmul(paint[:, :2] - centre, axes)
    lane_x = _lateral_at(drive, 0., crossing.segment)
    if lane_x is None:
        return None
    direction = (1 if dot > 0 else -1) if spec.oneway else 0
    if direction:
        options = _lane_options(crossing.tags, spec.kmh, count)
        lane_directions = (direction,) * count
    else:
        # Opposing halves use the right-hand side of their direction of travel.
        options = (('arrow',),) * count
        lane_directions = (-1,) * (count // 2) + (1,) * (count // 2)
    fronts = {d: _lateral_at(drive, -d * (depth / 2. + .07), crossing.segment) for d in set(lane_directions)}
    lanes = []
    for i, (d, option) in enumerate(zip(lane_directions, options)):
        x = (i - (count - 1) / 2.) * width * (direction or 1)
        front = fronts[d]
        lanes.append(Lane(lane_x + x, width, d, option if front is not None else (),
                          front_x=None if front is None else front + x))
    return ApproachBand(crossing, road, drive, direction, spec.width / abs(dot), tuple(lanes), sources, paint)


def _estimated_rail(band, y):
    """The optional outer motorway verge rail lies one metre beyond this ribbon."""
    spec = band.crossing.spec
    if spec.cls != 'motorway' or spec.link:
        return None
    centre = _lateral_at(band.road, y, band.crossing.segment)
    if centre is None:
        return None
    return centre + band.direction * (band.paved_width / 2. + VERGE_RAIL_OFFSET_M)


def _booth_pad(band, side, depth, at, z, drive, barriers, chunks, *, verge_roof=None, outside_pavement=False):
    from frtolls import Pad

    crossing = band.crossing
    if not band.direction and (not _exact_crossing(crossing) or
                               (crossing.spec.cls in ('motorway', 'trunk') and not crossing.spec.link)):
        return None
    # A single-lane booth with no shoulder can stand immediately beyond the paved edge.
    verge = outside_pavement or verge_roof is not None
    lip = -.12 if band.direction and not verge else ACCESS_MAX_M
    widths = (1.50, 1.30, 1.10, .95) if verge else (1.50, 1.30)
    half_drive = sum(lane.width for lane in band.lanes) / 2.
    segment = crossing.segment
    lengths = (min(depth * .64, 6.), 4.5)
    for length in (*lengths, 3.65) if outside_pavement else lengths:
        ys = np.linspace(-length / 2., length / 2., 13 if outside_pavement else 5)
        axes = [_lateral_at(band.drive, y, segment) for y in ys]
        pavement = [_lateral_at(band.road, y, segment) for y in ys]
        if None in axes or None in pavement:
            continue
        edges = [x + side * half_drive for x in axes]
        verge_start = max(side * x for x in edges)
        if outside_pavement:
            verge_start = max(verge_start, max(side * x for x in pavement) + band.paved_width / 2.)
        near = side * (verge_start + BOOTH_CLEAR_M)
        if any(side * (near - edge) > ACCESS_MAX_M or abs(near - centre) > band.paved_width / 2. + lip
               for edge, centre in zip(edges, pavement)):
            continue
        for width in widths:
            x, far = near + side * width / 2., near + side * width
            radius = width / 2. + .09
            if outside_pavement:
                radius = dnp.hypot(radius, (ys[1] - ys[0]) / 2.)
            if verge_roof is not None and not all(
                    signplacement.inside(at(end, y), verge_roof.ring)
                    for end in (near - side*.08, far + side*.08) for y in ys):
                continue
            rail = [_estimated_rail(band, y) for y in ys] if side == band.direction else [None] * len(ys)
            if any(r is not None and side * (r - far) < .28 for r in rail):
                continue
            for y, edge in zip(ys, edges):
                q = at(x, y)
                if (not drive.clear(q, radius) or exitsigns._on_deck(q, chunks, radius if outside_pavement else width / 2.)
                        or not barriers.visible(at(edge - side * .15, y), at(far, y), .12)):
                    break
            else:
                heights = z(x, tuple(ys))
                if not np.isfinite(heights).all() or max(heights) - min(heights) > .55:
                    continue
                middle = len(ys) // 2
                if abs(heights[middle] - z(edges[middle] - side * .35, 0.)) > .33:
                    continue
                return Pad(x, 0., heights[middle], length, width, direction=band.direction or side, side=-side)
    return None


def _other_ribbons(band, drive_rings):
    return [poly for fid, line, poly in drive_rings
            if not any(fid == way and np.array_equal(line, part) for way, part in band.sources)]


def _divider_options(band, bands, roof, depth, at, z, safe, barriers, chunks, x, serving, widths, opening,
                     *, compact=False, opening_at_edges=()):
    from frtolls import Pad

    segment = band.crossing.segment
    lengths = (min(depth * .64, 6.), 4.5)
    for length in (*lengths, 3.65) if compact else lengths:
        ys = np.linspace(-length / 2., length / 2., 13)
        pavement = [_lateral_at(band.road, y, segment) for y in ys]
        alignment = [_lateral_at(band.drive, y, segment) for y in ys]
        if None in pavement or None in alignment:
            continue
        middle = len(ys) // 2
        destination = serving - alignment[middle]
        for width in widths:
            # Overlapping sample discs cover the entire rectangular island and its margin.
            radius = dnp.hypot(width / 2. + .09, (ys[1] - ys[0]) / 2.)
            if any(abs(x - centre) + radius > band.paved_width / 2. for centre in pavement):
                continue
            opening_across = opening * band.paved_width / band.crossing.spec.width
            if any(side*(centre-x) + band.paved_width/2. < width/2. + opening_across + .08
                   for side in opening_at_edges for centre in pavement):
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
                heights = z(x, tuple(ys))
                if not np.isfinite(heights).all() or max(heights) - min(heights) > .55:
                    continue
                if abs(heights[middle] - z(serving, 0.)) > .33:
                    continue
                yield Pad(x, 0., heights[middle], length, width, direction=band.direction,
                          side=band.direction, divider=True, opening=opening)


def _divider_pads(band, bands, roof, depth, at, z, drive_rings, barriers, chunks):
    """Put booths on separators where the painted lanes already have room."""
    from frtolls import SLOW_TOLL_OPENING_M, TOLL_OPENING_M

    crossing = band.crossing
    spec = crossing.spec
    count = len(band.lanes)
    width = (spec.drive_width or spec.width) / count
    slow = 0 < (spec.kmh or 0) <= 30.
    opening = SLOW_TOLL_OPENING_M if slow else TOLL_OPENING_M
    booth_widths = (1.50, 1.30, 1.10, .95)
    if count < 2 or width < opening + booth_widths[-1] + .18 or not signplacement.inside(crossing.point, roof.ring):
        return
    protected = [(opening / 2., roads.offset_polyline(band.paint_axis, offset))
                 for offset in (np.arange(count) - (count - 1) / 2.) * width]
    # Protect the full driving ribbon of every other road, including parallel ramps.
    safe = signplacement.pavement(protected, _other_ribbons(band, drive_rings))
    lanes = sorted(band.lanes, key=lambda lane: lane.x)
    for i, (a, b) in enumerate(zip(lanes, lanes[1:])):
        x = (a.x + b.x) / 2.
        edges = tuple(side for side, index in ((-1, 0), (1, count-2)) if i == index)
        candidate = next(_divider_options(band, bands, roof, depth, at, z, safe, barriers, chunks,
                                          x, b.x if band.direction > 0 else a.x, booth_widths, opening,
                                          opening_at_edges=edges), None)
        if candidate is not None:
            yield candidate


def _parallel_islands(bands, roof, depth, at, z, drive_rings, barriers, chunks):
    """Two adjacent, individually mapped toll lanes can have overlapping
    *road* widths (each inherits a whole ramp's shoulders). Protect both
    actual centre paths at full opening and every other ribbon at full
    width. Never shift a path to manufacture an island in a narrow gap."""
    from frtolls import TOLL_OPENING_M

    if not roof.id or not roof.replaceable:
        return
    ordered = sorted(bands, key=lambda band: band.lanes[0].x)
    for a, b in zip(ordered, ordered[1:]):
        if (not a.direction or a.direction != b.direction or a.crossing.fid == b.crossing.fid
                or any(len(v.lanes) != 1 or not v.crossing.spec.oneway
                       or not v.crossing.tags.get('osm_toll_ways')
                       or not signplacement.inside(v.crossing.point, roof.ring)
                       or v.lanes[0].width < TOLL_OPENING_M for v in (a, b))):
            continue
        left, right = a.lanes[0].x, b.lanes[0].x
        if not TOLL_OPENING_M + 1.15 <= right-left <= 7.:
            continue
        # Only the two mapped ribbons contribute their shoulders. A third
        # frontage road, split, median obstruction or raised deck still vetoes.
        other = [poly for fid, line, poly in drive_rings
                 if not any(fid == way and np.array_equal(line, part) for v in (a, b) for way, part in v.sources)]
        safe = signplacement.pavement([(TOLL_OPENING_M/2., v.paint_axis) for v in (a, b)], other)
        serving = b if a.direction > 0 else a
        candidate = next(_divider_options(serving, bands, roof, depth, at, z, safe, barriers, chunks,
                                          (left+right)/2., serving.lanes[0].x, (1.30, 1.10, .95), TOLL_OPENING_M,
                                          compact=True), None)
        if candidate:
            yield serving, candidate


def _passage_clear(band, lanes, shifted, opening, pad, at, barriers, others, chunks):
    """Check full-width openings through the hut and their tapers back into the painted lanes."""
    segment = band.crossing.segment
    drive0 = _lateral_at(band.drive, 0., segment)
    hold = pad.length / 2. + .12
    limit = hold + TOLL_PASSAGE_TAPER_M
    stations = np.r_[np.linspace(-limit, -hold, 7), np.linspace(-hold, hold, 9)[1:],
                     np.linspace(hold, limit, 7)[1:]]
    for y in stations:
        road = _lateral_at(band.road, y, segment)
        drive = _lateral_at(band.drive, y, segment)
        if road is None or drive is None:
            return False
        taper = min(1., (limit - abs(y)) / TOLL_PASSAGE_TAPER_M)
        for lane, moved in zip(lanes, shifted):
            centre = drive - drive0 + lane.x + taper * (moved - lane.x)
            normal = min(lane.width, opening)
            half = (normal + taper * (opening - normal)) / 2.
            if abs(centre - road) + half + .13 > band.paved_width / 2.:
                return False
            if abs(y) <= hold and abs(pad.x-centre) < (pad.width/2. + half + .06):
                return False
            left, right = at(centre-half, y), at(centre+half, y)
            if not barriers.visible(left, right, .10) or not others.visible(left, right, .07):
                return False
            if any(exitsigns._on_deck(at(probe, y), chunks, .1) for probe in (centre-half, centre, centre+half)):
                return False
    return True


def _shifted_divider(band, bands, roof, depth, at, z, drive_rings, barriers, chunks):
    """A divider can use surplus pavement without reducing the lane opening."""
    from frtolls import SLOW_TOLL_OPENING_M, TOLL_OPENING_M

    spec = band.crossing.spec
    lanes = sorted(band.lanes, key=lambda lane: lane.x)
    count = len(lanes)
    if (count < 2 or (count == 2 and (spec.link or spec.cls not in ('motorway', 'trunk')))
            or not signplacement.inside(band.crossing.point, roof.ring)):
        return None
    opening = SLOW_TOLL_OPENING_M if 0 < (spec.kmh or 0) <= 30. else TOLL_OPENING_M
    # Convert the opening normal to the approach into this plaza's local cross section.
    across = opening * band.paved_width / spec.width
    painted = np.asarray([lane.x for lane in lanes])
    road_centre = _lateral_at(band.road, 0., band.crossing.segment)
    if road_centre is None:
        return None
    candidates = (painted[1:] + painted[:-1]) / 2.
    others = signplacement.Context(_other_ribbons(band, drive_rings))
    for cut in sorted(range(count - 1), key=lambda i: (abs(candidates[i] - painted.mean()), i)):
        x = candidates[cut]
        for width in (1.30, 1.10, .95):
            moved = painted.copy()
            gap = (width + across) / 2. + .14
            moved[cut] = min(moved[cut], x - gap)
            moved[cut+1] = max(moved[cut+1], x + gap)
            for j in range(cut-1, -1, -1):
                moved[j] = min(moved[j], moved[j+1] - across)
            for j in range(cut+2, count):
                moved[j] = max(moved[j], moved[j-1] + across)
            if np.max(np.abs(moved-painted)) > TOLL_PASSAGE_SHIFT_M:
                continue
            # Reject the same impossible centre cross-section as _passage_clear
            # once, before probing every island length and its terrain heights.
            if np.max(np.abs(moved - road_centre)) + across / 2. + .13 > band.paved_width / 2. + 1e-8:
                continue
            access = moved[cut+1 if band.direction > 0 else cut]
            for pad in _divider_options(band, bands, roof, depth, at, z, others, barriers, chunks,
                                        x, access, (width,), opening, compact=True):
                if _passage_clear(band, lanes, moved, across, pad, at, barriers, others, chunks):
                    return pad, {lane.x: (float(pos), float(across)) for lane, pos in zip(lanes, moved)}
    return None


def _inner_supports(bands, ys, outside, clear):
    """Intermediate column pairs use clear medians or verges within a wide canopy."""
    if outside[1] - outside[0] < 32.:
        return []
    spans = []
    for band in bands:
        xs = [_lateral_at(band.road, y, band.crossing.segment) for y in ys]
        if None not in xs:
            spans.append((min(xs) - band.paved_width / 2., max(xs) + band.paved_width / 2.))
    ordered = [(outside[0], outside[0]), *sorted(spans), (outside[1], outside[1])]
    supports = list(outside)
    for (_, a), (b, _) in zip(ordered, ordered[1:]):
        lo, hi = a + .55, b - .55
        if hi < lo:
            continue
        divisions = max(2, min(10, int(np.ceil((hi - lo) / 22.)) + 1))
        for portion in sorted(np.linspace(0., 1., divisions + 1), key=lambda f: abs(f - .5)):
            x = lo + portion * (hi - lo)
            if all(abs(x - other) > 6. for other in supports) and all(clear(x, y, .52) for y in ys):
                supports.append(x)
                if hi - lo < 28.:
                    break
    return supports[len(outside):]


def _site_axes(group, roof):
    major = min(group, key=lambda c: (c.spec.link, -(c.spec.lanes or 1), c.id))
    travel = major.travel
    axes = np.column_stack(([travel[1], -travel[0]], travel))
    basis = roof.ring if roof is not None else np.asarray([c.point for c in group])
    local = dnp.matmul(basis - major.point, axes)
    low, high = local.min(0), local.max(0)
    return major, axes, major.point + dnp.matmul(axes, (low + high) / 2.), high - low


def _oversized(group):
    return any(count > roads.OSM_LANES[1] for c in group for count in (c.tags.get('osm_toll_lanes') or {}).values())


def _plan(frame, box, elev, chunks, group, roof, pavement, pavements, barriers, *, section=False):
    from frtolls import Foot, _feet, _pad_usable

    major, axes, mid, dimensions = _site_axes(group, None if section else roof)
    right, travel = axes.T
    if not geotiles.box_owns(box, *mid) or exitsigns._on_deck(mid, chunks, .8):
        return None
    if not section and _oversized(group):
        return None
    depth = float(np.clip(dimensions[1] + (8. if section else 0.), 7., 36.))
    bands = [_band(c, mid, axes, depth, chunks, pavements) for c in group]
    if any(b is None for b in bands):
        return None
    lanes = sorted((ln for band in bands for ln in band.lanes), key=lambda ln: ln.x)
    if any(b.x - a.x < LANE_MIN_M for a, b in zip(lanes, lanes[1:])):
        return None
    reserved_pads = []

    def at(x, y):
        return mid + right * x + travel * y

    def clear(x, y, radius):
        if any(abs(x - pad.x) < pad.width / 2. + radius and abs(y - pad.y) < pad.length / 2. + radius
               for pad in reserved_pads):
            return False
        q = at(x, y)
        if not (pavement.clear(q, radius) and drive.clear(q, radius) and barriers.clear(q, radius)):
            return False
        if exitsigns._on_deck(q, chunks, radius):
            return False
        rails = [_estimated_rail(band, y) for band in bands]
        return all(r is None or abs(r - x) >= radius + .25 for r in rails)

    @lru_cache(maxsize=256)
    def z(x, y):
        # Grade all probes along an island in one pass. The same sample row
        # can be shared by different widths at this station.
        if isinstance(y, tuple):
            probes = mid + right * x + np.asarray(y)[:, None] * travel
            return frame.surface_enu(*probes.T, elev)[-1]
        return exitsigns._ground_z(frame, elev, at(x, y))

    radius = max(25., dimensions[0] / 2. + 15., max(abs(ln.x) + ln.width / 2. for ln in lanes) + 15.)
    close = exitsigns._near_rows(pavements, mid, radius)
    paint_axes = getattr(pavements, 'paint_axes', None)
    drive_rings = [(fid, line, signroads.polygon(_drive_line(line, sp, paint_axes), sp.drive_width or w))
                   for i in close for fid, sp, line, w in [pavements[i]]]
    drive = signplacement.Context([poly for _, _, poly in drive_rings])
    outer = lanes[0].x - lanes[0].width / 2., lanes[-1].x + lanes[-1].width / 2.
    if not section:
        outer = min(outer[0], -5.), max(outer[1], 5.)
    roof_half = dimensions[0] / 2.
    edges = [min(outer[0] - 1., -roof_half + .5), max(outer[1] + 1., roof_half - .5)]
    pads = []
    served = set()
    equipment = defaultdict(list)

    def attach(band, pad):
        if pad is None or any(abs(pad.x - other.x) <= (pad.width + other.width) / 2. + .25 for other in pads):
            return False
        pads.append(pad)
        served.add(band.crossing.id)
        equipment[band.crossing.id].append(pad)
        return True

    for band in bands:
        # An attached median or verge can serve a lane; a freestanding booth on grass cannot.
        two_way_link = (not band.direction and band.crossing.spec.link
                        and band.crossing.spec.cls in ('motorway', 'trunk'))
        sides = (-band.direction, band.direction) if band.direction else (-1, 1)
        for side in sides:
            pad = _booth_pad(band, side, depth, at, z, drive, barriers, chunks)
            if attach(band, pad):
                if two_way_link:
                    reserved_pads.append(pad)
                if band.direction:
                    break
        if len(band.lanes) == 1 and band.direction and band.crossing.id not in served:
            for side in sides:
                pad = _booth_pad(band, side, depth, at, z, drive, barriers, chunks, outside_pavement=True)
                if attach(band, pad):
                    reserved_pads.append(pad)
                    break
    # With a surveyed crossing but no matching stock footprint the planner
    # already builds a bounded shelter. Fit equipment inside that same envelope.
    # This is a clearance test only, never a claim against an adjacent building.
    divider_roof = roof
    if roof is None and all(_divider_supported(b.crossing) for b in bands):
        divider_roof = Roof(np.asarray([at(x, y) for x, y in (
            (outer[0], -depth / 2.), (outer[1], -depth / 2.),
            (outer[1], depth / 2.), (outer[0], depth / 2.))]), None)
    if divider_roof is not None and divider_roof.replaceable:
        passages = {}
        for band in bands:
            if band.direction:
                dividers = list(_divider_pads(band, bands, divider_roof, depth, at, z, drive_rings, barriers, chunks))
                if dividers:
                    pads.extend(dividers)
                    equipment[band.crossing.id].extend(dividers)
                elif shifted := _shifted_divider(band, bands, divider_roof, depth, at, z, drive_rings, barriers, chunks):
                    pad, openings = shifted
                    pads.append(pad)
                    equipment[band.crossing.id].append(pad)
                    passages.update(openings)
                elif (roof is not None and band.crossing.id not in served and len(band.lanes) >= 2 and not band.crossing.spec.link
                      and band.crossing.spec.cls in ('motorway', 'trunk')
                      and signplacement.inside(band.crossing.point, roof.ring)):
                    # A fully occupied centre can still have a reachable booth outside the painted lanes.
                    for side in (-band.direction, band.direction):
                        pad = _booth_pad(band, side, depth, at, z, drive, barriers, chunks, verge_roof=roof)
                        if attach(band, pad):
                            break
        if roof is not None:
            for band, pad in _parallel_islands(bands, roof, depth, at, z, drive_rings, barriers, chunks):
                if band.crossing.id not in served and _pad_usable(pad, lanes):
                    attach(band, pad)
        if passages:
            lanes = [replace(lane, passage=passages.get(lane.x)) for lane in lanes]
            pads = [pad for pad in pads if _pad_usable(pad, lanes)]
    near_y = depth / 3.
    reaches = (0., 1., 2., 3.5, 5., 6.5, 8.) if section else (0., 1., 2., 3.5, 5.)

    def outer_feet():
        for edge, side in zip(edges, (-1., 1.)):
            for offset in reaches:
                x = edge + side * offset
                if all(clear(x, y, .52) for y in (-near_y, near_y)):
                    yield from (Foot(x, y, z(x, y)) for y in (-near_y, near_y))
                    break

    supports = list(outer_feet())
    if len(supports) != 4 and reserved_pads:
        pads = [pad for pad in pads if pad not in reserved_pads]
        reserved_pads.clear()
        supports = list(outer_feet())
    if len(supports) != 4:
        return None
    # Validate after the support fallback and passage shifts, using exactly
    # the renderer's final island test. Retain diagnostics per crossing.
    pads = [pad for pad in pads if _pad_usable(pad, lanes)]
    missing = tuple(b.crossing.id for b in bands if not any(p in pads for p in equipment[b.crossing.id]))
    affected = tuple(ln.x for b in bands if b.crossing.id in missing for ln in b.lanes)
    if missing:
        log.debug('Toll crossing(s) %s have no clear equipment fit', missing)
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
    extent.extend(max(abs(ln.x), abs(ln.front_x) if ln.front_x is not None else 0.) + ln.width / 2. + .23 for ln in lanes)
    width = float(2. * max(extent))
    ground = [z(ln.x, 0.) for ln in lanes]
    ground.extend(z(ln.front_x, -ln.direction * depth / 2.) for ln in lanes if ln.front_x is not None)
    heights = ground + [f.z for f in supports] + [p.z for p in pads]
    if width > MAX_ROOF_SPAN_M or not np.isfinite(heights).all() or max(heights) - min(heights) > 1.6:
        return None
    cover = np.asarray([at(x, y) for x, y in (
        (-width / 2., -depth / 2.), (width / 2., -depth / 2.), (width / 2., depth / 2.), (-width / 2., depth / 2.))])
    bounds = np.r_[cover.min(0) - .6, cover.max(0) + .6]
    spread = np.array([-1., -1., 1., 1.])
    hits_deck = any(c.get('deck') and len(c.get('n', ())) >= 2
                    and _overlaps(np.asarray(c['n'])[:, :2], bounds + float(c.get('w', 0.)) / 2. * spread)
                    for c in chunks)
    if (roof is None or section) and hits_deck:
        return None
    replaces = bool(roof is not None and roof.replaceable and not hits_deck
                    and len(_feet(lanes, supports, max(ground), depth / 2. - .24)) >= 4)
    footprint = roof.ring if roof is not None and not section else cover
    footprint = np.vstack((footprint, footprint[0])) if not np.array_equal(footprint[0], footprint[-1]) else footprint
    ident = f'way:{roof.way}' if roof is not None and roof.way and not section else f'booth:{major.id}'
    name = (roof.name if roof is not None else '') or str(major.tags.get('name') or '')
    return Site(ident, (*map(float, mid), float(max(ground))), tuple(map(float, travel)), tuple(lanes), tuple(pads),
                tuple(supports), width, depth, 'wave', name,
                roof.id if roof is not None else None, roof.way if roof is not None else None, footprint, replaces, unmatched_equipment=missing, unserved_lanes=affected)


def _separate_modules(first, second):
    for site in (first, second):
        travel = np.asarray(site.travel)
        for axis in (travel, np.array([travel[1], -travel[0]])):
            a, b = (dnp.matmul(part.footprint, axis) for part in (first, second))
            if a.max() + .12 <= b.min() or b.max() + .12 <= a.min():
                return True
    return False


def _unmatched_booths(group, roof, nodes):
    if roof is None:
        return []
    return [row for row in nodes if row[2] == 'toll_booth'
            and frtollsource.public(row[3])
            and signplacement.inside(row[:2], roof.ring)
            and all(dnp.norm(np.asarray(row[:2]) - c.point) > 4. for c in group)]


def _plan_modules(frame, box, elev, chunks, group, roof, pavement, pavements, barriers, nodes):
    """Keep safe road bands and replace the canopy only with covered through traffic."""
    if roof is None or not roof.replaceable:
        return None
    major, axes, centre, dimensions = _site_axes(group, roof)
    if not geotiles.box_owns(box, *centre):
        return None
    right, travel = axes.T
    through = [c for c in group if not c.spec.link and
               (c.spec.cls in ('motorway', 'trunk') or c.tags.get('osm_toll_mainline'))]
    required = {c.id for c in through or group}
    opposed = any(dnp.dot(a.travel, b.travel) < -AXIS_DOT for a in through for b in through)
    limits = [(float(dnp.dot(c.point - centre, right)), c.spec.width / 2.) for c in through]
    low = min((offset - width for offset, width in limits), default=0.)
    high = max((offset + width for offset, width in limits), default=0.)
    unresolved = False
    for row in _unmatched_booths(group, roof, nodes):
        x = float(dnp.dot(np.asarray(row[:2]) - centre, right))
        tags = row[3]
        if not (roof.id and opposed and not (tags.get('osm_toll_lanes') or tags.get('osm_toll_mainline'))
                and (x < low - 5. or x > high + 5.)):
            unresolved = True
            break

    sections = []
    ordered = sorted(group, key=lambda c: (c.id not in required, dnp.dot(c.point - centre, right)))
    for crossing in ordered:
        if not signplacement.inside(crossing.point, roof.ring):
            continue
        if sections:
            last = sections[-1][-1]
            separation = crossing.point - last.point
            if ((crossing.id in required) == (last.id in required)
                    and abs(dnp.dot(last.travel, crossing.travel)) >= AXIS_DOT and abs(dnp.dot(separation, travel)) <= 11.
                    and dnp.dot(separation, right) <= (last.spec.width + crossing.spec.width) / 2. + 4.):
                sections[-1].append(crossing)
                continue
        sections.append([crossing])
    # Do not let the stock roof's tile boundary cut off a valid module still in its footprint.
    extent = np.r_[roof.ring.min(0) - 16., roof.ring.max(0) + 16.]
    modules, covered = [], set()

    def add(crossings):
        module = _plan(frame, extent, elev, chunks, crossings, roof, pavement, pavements, barriers, section=True)
        if module is None or not module.replaces_roof or not all(_separate_modules(other, module) for other in modules):
            return False
        modules.append(module)
        covered.update(c.id for c in crossings)
        return True

    for crossings in sections:
        if not add(crossings) and len(crossings) > 1:
            for crossing in crossings:
                add([crossing])

    replaces_roof = roof.stock_slab or (required <= covered and not unresolved and
                                        (bool(roof.id) or len(covered) == len(group)))
    if not replaces_roof:
        # With the original canopy still present, draw only independent booth islands.
        modules = [replace(module, replaces_roof=False) for module in modules if roof.id and module.pads]
    if not modules:
        return None
    ident = f'way:{roof.way}' if roof.way else f'booth:{major.id}'
    return replace(modules[0], id=ident, centre=(*map(float, centre), max(module.centre[2] for module in modules)),
                   travel=tuple(map(float, travel)), lanes=(), supports=(), pads=(), width=float(dimensions[0]),
                   depth=float(dimensions[1]), footprint=roof.ring, replaces_roof=replaces_roof, modules=tuple(modules),
                   unmatched_equipment=tuple(sorted({c.id for c in group if c.id not in covered} |
                                                   {key for m in modules for key in m.unmatched_equipment})))


def _plan_site(frame, box, elev, chunks, group, roof, pavement, pavements, barriers, nodes):
    site = _plan(frame, box, elev, chunks, group, roof, pavement, pavements, barriers)
    if site is not None and site.replaces_roof:
        if not _unmatched_booths(group, roof, nodes):
            return site
        site = replace(site, replaces_roof=False) if roof.id else None
    return _plan_modules(frame, box, elev, chunks, group, roof, pavement, pavements, barriers, nodes) or site


def plans(frame, box, elev, pavements, nodes, roofs=(), chunks=(), barriers=None):
    if not nodes or not pavements:
        return []
    crossings = _crossings(nodes, pavements, roofs, physical=True)
    pavement = signplacement.Context(exitsigns._outlines(pavements))
    if barriers is None:
        barriers = signplacement.Context()
    sites = []
    for group, roof in _groups(crossings, roofs):
        site = _plan_site(frame, box, elev, chunks, group, roof, pavement, pavements, barriers, nodes)
        if site is not None:
            sites.append(site)
    return sites


def _reader_axes(crossings):
    """Use one span for an explicitly shared beam even on diverging ramps."""
    shared, loose = defaultdict(list), []
    for crossing in crossings:
        key = crossing.tags.get('gantry')
        if key:
            shared[key].append(crossing)
        else:
            loose.append(crossing)
    for group, _ in _groups(loose, ()):
        yield group, _site_axes(group, None)
    for group in shared.values():
        major, axes, centre, extent = _site_axes(group, None)
        if any(abs(dnp.dot(c.travel, major.travel)) < AXIS_DOT for c in group):
            # A single ramp's tangent can be too oblique for the other side.
            # Validate each original tangent against the bisector in _band.
            travel = sum((c.travel if dnp.dot(c.travel, major.travel) >= 0. else -c.travel) for c in group)
            travel /= max(1e-8, dnp.norm(travel))
            aligned = [replace(c, travel=travel) if c is major else c for c in group]
            major, axes, centre, extent = _site_axes(aligned, None)
        yield group, (major, axes, centre, extent)


def free_flow_plans(frame, box, elev, pavements, nodes, chunks=(), barriers=None):
    """Fit one electronic span to its mapped road crossings, never to an old booth roof."""
    if not nodes or not pavements:
        return []
    crossings = _crossings(nodes, pavements, required_kind='toll_gantry')
    pavement = signplacement.Context(exitsigns._outlines(pavements))
    if barriers is None:
        barriers = signplacement.Context()
    sites = []
    for group, (major, axes, centre, extent) in _reader_axes(crossings):
        if not geotiles.box_owns(box, *centre) or extent[1] > 4.:
            continue
        bands = [_band(c, centre, axes, 1., chunks, pavements) for c in group]
        if any(b is None for b in bands):
            continue
        lanes = tuple(sorted((lane for band in bands for lane in band.lanes), key=lambda lane: lane.x))
        if any(b.x - a.x < LANE_MIN_M for a, b in zip(lanes, lanes[1:])):
            continue
        half = max(abs(dnp.dot(b.crossing.point - centre, axes[:, 0])) + b.paved_width / 2. for b in bands)
        if half > 25.:
            continue
        ident = 'gantry:' + major.tags.get('gantry', 'node:' + major.id)
        # At a closely paired ramp a support can need the far verge of
        # the neighbouring ribbon. Keep the same beam and reader axes,
        # check the highest pavement underneath, and never relax clearance.
        reaches = (1.85, 2.6, 3.5, 4.5)
        if major.spec.link and half <= 10.:
            reaches += (5.5, 6.5)
        span = _advance_span(frame, elev, ident, centre, major.travel, major.spec._replace(width=2. * half),
                             lanes, pavements, pavement, barriers, chunks, reaches=reaches)
        if span is None:
            continue
        # The operator publishes the 72-hour window on its free-flow network.
        known = all(frfreeflow.deadline(c.tags) for c in group)
        corners = np.array([(f.x, y) for f, y in zip((*span.supports, *reversed(span.supports)), (-.5, -.5, .5, .5))])
        sites.append(Site(ident, span.centre, span.travel, lanes, (), span.supports, span.width, 1.,
                          'free-flow', 'PAIEMENT SOUS 72 H' if known else '', None, None,
                          centre + dnp.matmul(corners, axes.T)))
    return sites


def local_decks(frame, context, lon_lat):
    """Read the same nearby mapped road decks for both canopy and stock-roof planning."""
    if not hasattr(context, 'around'):
        return []
    feats = context.around(lon_lat)
    if feats is None:
        return []
    return [exitsigns.deck_chunk(_xy(frame, line), spec.width)
            for i, spec in enumerate(roads.bridge_specs(feats)) if spec is not None
            for line in roads.bridge_parts(feats, i) if len(line) >= 2]


def cache_parts(frame, box):
    """Treat mapped French toll tiles as a new scenery generation, including stale-cache lookups."""
    import euguardrails

    if not (railtags.SIGNS_ON and euguardrails.enabled()):
        return ()
    reach = 2. * ROOF_REACH_M
    halo = (box[0] - reach, box[1] - reach, box[2] + reach, box[3] + reach)
    if frtollsource.nodes(frame, halo) or any(_overlaps(_xy(frame, ref['roof']), halo) for ref in _references()):
        parts = ('fr-toll-structures-v14', frtollsource.version(), frtollsource.OPEN_CANOPY_VERSION)
    else:
        parts = ()
    if frtollsource.gantries(frame, halo):
        parts += ('fr-free-flow-v3', frtollsource.gantry_version())
    return parts


def tile_plans(md, frame, box, elev, context, chunks=(), left_hand=False, *, stock_roofs=()):
    """Find real locally mapped toll plazas independently of the highway sign index."""
    import euguardrails

    nodes, roofs = _source(md, frame, box, context, margin=ROOF_REACH_M, physical=True)
    margin = ROOF_REACH_M
    gantries = frtollsource.gantries(frame, (box[0]-margin, box[1]-margin, box[2]+margin, box[3]+margin))
    if not nodes and not gantries:
        return []
    if stock_roofs:
        roofs = [replace(roof, stock_slab=True) if roof.id in stock_roofs else roof for roof in roofs]
    x, y = np.array([v[:2] for v in (*nodes, *gantries)]).T
    lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
    lon_lat = np.column_stack((lon, lat))
    roads = _toll_pavements(context, frame, lon_lat, left_hand)
    barriers = _mapped_barriers(md, frame, [*nodes, *gantries])
    decks = (*chunks, *local_decks(frame, context, lon_lat))
    sites = plans(frame, box, elev, roads, nodes, roofs, decks, barriers)
    sites.extend(free_flow_plans(frame, box, elev, roads, gantries, decks, barriers))
    return [s for s in sites if euguardrails.country_at(frame, s.centre) == 'FR']


def building_plazas(md, frame, box, elev, cells, out, urban=None, widths=None, left_hand=False, *, stock_roofs=()):
    """Owned toll modules for the permanent tile and only the exact roofs they replace."""
    import fast
    import pools
    import revisit
    import roadrecovery

    try:
        modules, replacements = roadrecovery.detail(
            'toll plaza planning', _building_plazas, md, frame, box, elev, cells, urban, widths, left_hand,
            stock_roofs, fallback=((), frozenset()),
        )
    except (CancelledError, pools.Abandoned, revisit.StaleMiss, fast.NativeMissing, MemoryError, SystemError):
        raise
    except Exception as error:
        revisit.fault(here=True)
        log.debug('French toll canopy unavailable; keeping mapped buildings: %s', error)
        return frozenset()
    out.extend(modules)
    return replacements


def _building_plazas(md, frame, box, elev, cells, urban, widths, left_hand, stock_roofs):
    import euguardrails

    if not (railtags.SIGNS_ON and euguardrails.enabled()):
        return (), frozenset()
    halo = tuple(v + d * ROOF_REACH_M for v, d in zip(box, (-1., -1., 1., 1.)))
    if not frtollsource.nodes(frame, halo) and not frtollsource.gantries(frame, halo):
        nearby = False
        for cell in cells:
            layer = cell.layers.get('infrastructure')
            if layer is None:
                continue
            points = np.flatnonzero((layer.kind == mapgeom.POINT) & (layer.attrs.get('class', '') == 'toll_booth'))
            if any(_overlaps(_xy(frame, part[0]), halo) for i in points for part in layer.parts(i) if part):
                nearby = True
                break
        if not nearby and not any(_overlaps(_xy(frame, ref['roof']), halo) for ref in _references()):
            return (), frozenset()
    source = getattr(md, 'highway_signs', None)
    context = source.context(urban, widths) if source is not None else signroads.Context(
        lambda key: md.cell(key, layers=('roads',), kind='demand').layers.get('roads'), urban, widths)
    sites = tile_plans(md, frame, halo, elev, context, left_hand=left_hand, stock_roofs=stock_roofs)
    owned = tuple(site for site in sites if geotiles.box_owns(box, *site.centre[:2]))
    return owned, frozenset(s.roof_id for s in sites if s.replaces_roof and s.roof_id is not None
                            and _overlaps(s.footprint, halo))


def add_plazas(signs, plazas, origin):
    """Merge physical toll structures into the road tile's permanent render-only sign mesh."""
    if not plazas:
        return signs
    import frtolls
    import signmesh

    mesh, records = signs[0] if signs else (signmesh.Mesh(origin), [])

    def draw_module(mesh, module):
        if module.style == 'free-flow':
            return frtolls.draw_free_flow(mesh, module.centre, module.travel, module.lanes, module.supports, module.name)
        lanes = tuple(replace(lane, options=()) if lane.x in module.unserved_lanes else lane
                      for lane in module.lanes)
        return frtolls.draw(mesh, module.centre, module.travel, lanes, module.pads,
                            width=module.width, depth=module.depth, style=module.style, name=module.name,
                            supports=module.supports, existing_roof=module.roof_id is not None and not module.replaces_roof)

    for site in plazas:
        for module in site.modules or (site,):
            frtolls.mesh_detail('toll canopy module', mesh, draw_module, module)
    return [(mesh, records)] if mesh.t else signs


def _end_cell(point):
    return math.floor(point[0] / 1.5), math.floor(point[1] / 1.5)


def _approach_ends(pavements, grade_separated=()):
    """Directed road entries and exits near the toll site, including untolled alternatives."""
    from itertools import chain
    from navgraph import DRIVE

    starts, ends = defaultdict(list), defaultdict(list)
    for fid, spec, points, _ in chain(pavements, grade_separated):
        if (spec.cls not in DRIVE or len(points) < 2 or
                (spec.cls == 'service' and exitsigns._way_id(fid) in PRIVATE_SERVICE_WAYS)):
            continue
        directions = (spec.dir,) if spec.oneway and spec.dir else (1, -1)
        for direction in directions:
            path = points[::direction, :2]
            starts[_end_cell(path[0])].append((points, direction, path[0]))
            if spec.oneway and spec.dir and (spec.link or spec.cls in (*exitsigns.MAIN_CLASSES, *exitsigns.EXPRESSWAY_CLASSES)):
                ends[_end_cell(path[-1])].append((fid, spec, points, path, path[-1]))
    return starts, ends


def _at_end(index, point):
    x, y = _end_cell(point)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for entry in index.get((x + dx, y + dy), ()):
                if dnp.norm(entry[-1] - point) <= 1.5:
                    yield entry


def _upstream(crossing, connections, limit, toll_outlets=()):
    """Follow only directed pavement from which drivers have no other mapped outlet."""
    import furniture

    spec = crossing.spec
    fid = crossing.fid
    source = crossing.line
    starts, ends = connections
    i = crossing.segment
    before = source[:i + 1][::-1, :2] if spec.dir > 0 else source[i + 1:, :2]
    line = np.vstack((crossing.point, before))
    used = {id(source)}
    distance, head = 0., -crossing.travel
    for _ in range(24):
        arc = furniture._arclen(line)
        # Overture usually splits adjoining ways. A branch may also enter at an
        # interior vertex of a source line, where a sign before it would mislead.
        reach = np.searchsorted(arc, limit - distance, side='right')
        fork = next((j for j, point in enumerate(line[1:reach], 1)
                     if any(points is not source and (id(points), direction) not in toll_outlets
                            for points, direction, _ in _at_end(starts, point))), None)
        if fork is not None:
            line, arc = line[:fork + 1], arc[:fork + 1]
        if arc[-1] > .01:
            yield distance, arc, line, spec, fid
            distance += arc[-1]
            head = line[-1] - line[-2]
            head /= max(dnp.norm(head), 1e-9)
        if distance >= limit or fork is not None:
            return
        end = line[-1]
        candidates = []
        for candidate, way, points, path, _ in _at_end(ends, end):
            if id(points) in used:
                continue
            step = path[-2] - path[-1]
            aligned = dnp.matmul(step, head) / max(dnp.norm(step), 1e-9)
            if aligned > .8:
                candidates.append((candidate, way, points, path))
        if len(candidates) != 1:
            return
        fid, spec, source, path = candidates[0]
        distance += dnp.norm(path[-1] - end)
        line = path[::-1]
        used.add(id(source))


def _guide_conflict(sign, guides):
    """Separate competing spans and prevent overlapping roadside boards."""
    travel = np.asarray(sign.travel)
    right = np.array([travel[1], -travel[0]])
    half_width = sign.width / 2.
    for guide in guides:
        axis = np.asarray(guide['travel'])
        across = np.array([axis[1], -axis[0]])
        poles = guide.get('poles')
        roadside = sign.roadside or guide.get('roadside', poles is None)
        if poles is None:
            half = guide['width'] / 2.
            poles = (-half, half)
        ends = np.asarray(guide['centre'][:2]) - sign.centre[:2] + np.asarray(poles)[:, None] * across
        along, lateral = dnp.matmul(ends, travel), dnp.matmul(ends, right)
        # Across a junction, check the physical crossing instead of spacing
        # separate approaches as if they were one continuous carriageway.
        gap = 8. if roadside else ADVANCE_GAP_M if abs(dnp.dot(travel, axis)) >= AXIS_DOT else 12.
        if (along.min() < gap and along.max() > -gap and
                lateral.min() < half_width + .65 and lateral.max() > -half_width - .65):
            return True
    return False


def _advance_span(frame, elev, ident, q, travel, spec, lanes, pavements, pavement, barriers, chunks,
                  *, reaches=(.85, 1.5, 2.5, 4.0)):
    from frtolls import Foot, SUPPORT_HALF_M, _across_clear
    from throughsigns import _span_road_z

    right = np.array([travel[1], -travel[0]])
    feet = []
    for side in (-1., 1.):
        for reach in reaches:
            x = side * (spec.width / 2. + reach)
            p = q + x * right
            if (_across_clear(x, SUPPORT_HALF_M, lanes) and pavement.clear(p, .52)
                    and barriers.clear(p, .52) and not exitsigns._on_deck(p, chunks, .52)):
                feet.append(Foot(x, 0., exitsigns._ground_z(frame, elev, p)))
                break
    if len(feet) != 2:
        return None
    ground = _span_road_z(frame, pavements, q, travel, [f.x for f in feet], elev, chunks)
    if ground is None:
        return None
    heights = [ground, *(f.z for f in feet)]
    if not np.isfinite(heights).all() or max(heights) - min(heights) > 1.6:
        return None
    width = max(abs(f.x) + .5 for f in feet) * 2.
    return Advance(ident, (*map(float, q), ground), tuple(map(float, travel)), lanes, tuple(feet), width, 'PÉAGE')


def _advance_shoulder(frame, elev, ident, q, travel, spec, lanes, pavement, barriers, chunks, *, profile=None):
    """A short ramp with a clear right shoulder can carry a single payment board."""
    from frtolls import Foot, ROADSIDE_WIDTH_M, SUPPORT_HALF_M, profile_width

    right = np.array([travel[1], -travel[0]])
    edge = max(spec.width / 2., max((lane.x + lane.width / 2. for lane in lanes), default=0.))
    width = ROADSIDE_WIDTH_M if profile is None else profile_width(profile)
    for reach in (1.5, 2.25, 3.25, 4.5):
        x = edge + width / 2. + reach
        p = q + x * right
        if not pavement.clear(p, width / 2. + .35) or not barriers.clear(p, SUPPORT_HALF_M + .20):
            continue
        if exitsigns._on_deck(p, chunks, width / 2. + .3):
            continue
        z = exitsigns._ground_z(frame, elev, p)
        road_z = exitsigns._ground_z(frame, elev, q)
        if np.isfinite([z, road_z]).all() and abs(z - road_z) <= 1.6:
            return Advance(ident, (*map(float, p), max(z, road_z)), tuple(map(float, travel)), (),
                           (Foot(0., 0., z),), width, 'PÉAGE', roadside=True, profile=profile)
    return None


def _advance_station(crossing, chain, distance, chunks, *, numbered=False, separated=()):
    import furniture
    from frtolls import Lane

    part = next((row for row in chain if row[0] + .01 <= distance <= row[0] + row[1][-1] - .01), None)
    if part is None:
        return None
    start, _, line, spec, fid = part
    if fid in separated:
        return None
    if not numbered and distance in ADVANCE_SHORT_STATIONS and not (spec.link or 0 < (spec.kmh or 0) <= 70.):
        return None
    at, heading = furniture._at(line, np.array([distance - start]))
    q, travel = at[0], -heading[0]
    if exitsigns._on_deck(q, chunks, spec.width / 2.):
        return None
    n = spec.lanes or 1
    lane_width = (spec.drive_width or spec.width) / n
    if not 1 <= n <= 12 or lane_width < LANE_MIN_M:
        return None
    crossing_count = str(crossing.tags.get('lanes', crossing.spec.lanes or 1))
    options = (_lane_options(crossing.tags, spec.kmh, n) if not numbered and crossing_count == str(n) and fid == crossing.fid
               else [('arrow',)] * n)
    driving_centre = -spec.dir * _paint_offset(spec)
    lanes = tuple(Lane(driving_centre + (j - (n - 1) / 2.) * lane_width, lane_width, 1, payment)
                  for j, payment in enumerate(options))
    return q, travel, spec, lanes


def _advance(frame, elev, ident, crossing, connections, pavements, pavement, barriers, chunks, blocked):
    distances = ADVANCE_STATIONS + ADVANCE_SPARE_STATIONS + ADVANCE_SHORT_STATIONS
    chain = list(_upstream(crossing, connections, ADVANCE_MAX_M))
    shoulders = []
    blocked_at = 0.
    for distance in distances:
        station = _advance_station(crossing, chain, distance, chunks)
        if station is None:
            continue
        q, travel, spec, lanes = station
        shoulders.append(station)
        if distance <= blocked_at:
            continue
        candidate = _advance_span(frame, elev, ident, q, travel, spec, lanes, pavements, pavement, barriers, chunks)
        if candidate is not None:
            if not blocked(candidate):
                return candidate
            blocked_at = distance
    for q, travel, spec, lanes in shoulders:
        candidate = _advance_shoulder(frame, elev, ident, q, travel, spec, lanes, pavement, barriers, chunks)
        if candidate is not None and not blocked(candidate):
            return candidate
    return None


def _two_way_advances(frame, elev, ident, crossing, connections, pavements, pavement, barriers, chunks, blocked):
    """Mark both approaches to an exact public two-way crossing with roadside boards."""
    from dem import DemUnavailable
    import furniture
    import revisit

    crossing, sources, _ = _joined_crossing(crossing, pavements)
    corridor = {(id(line), direction) for _, line in sources for direction in (1, -1)}
    starts, _ = connections
    for direction in (1, -1):
        spec = crossing.spec._replace(dir=direction)
        approach = replace(crossing, travel=direction * crossing.travel, spec=spec)
        chain = _upstream(approach, (starts, {}), max(ADVANCE_STATIONS) + 1., corridor)
        part = next(chain, None)
        if part is None:
            continue
        _, arc, line, _, _ = part
        for distance in (*ADVANCE_STATIONS, *ADVANCE_SHORT_STATIONS):
            if distance >= arc[-1] - .01:
                continue
            points, heading = furniture._at(line, np.array([distance]))
            q, travel = points[0], -heading[0]
            if exitsigns._on_deck(q, chunks, spec.width / 2.):
                continue
            try:
                sign = _advance_shoulder(frame, elev, f'{ident}:{direction}', q, travel, spec, (), pavement,
                                         barriers, chunks)
            except DemUnavailable:
                revisit.fault(here=True)
                continue
            if sign is not None and not blocked(sign):
                yield sign
                break


def _split_profile(site, crossing):
    """Describe the two live passages around a verified divider on this approach."""
    from frtolls import ApproachProfile

    if site is None or not crossing.spec.oneway or crossing.spec.link:
        return None
    name = str(crossing.tags.get('name') or site.name).strip()
    if not name:
        return None
    route = ''.join(str(crossing.tags.get('highway:ref', '')).upper().split())
    route = route[0]+' '+route[1:] if re.fullmatch(r'A\d{1,3}', route) else ''
    for module in site.modules or (site,):
        axis = np.asarray(module.travel)
        alignment = float(dnp.dot(axis, crossing.travel))
        if abs(alignment) < AXIS_DOT:
            continue
        delta = crossing.point - module.centre[:2]
        if abs(dnp.dot(delta, axis)) > module.depth/2.:
            continue
        x = float(dnp.dot(delta, np.array([axis[1], -axis[0]])))
        direction = 1 if alignment > 0. else -1
        for pad in module.pads:
            if (pad.divider and pad.booth and pad.direction == direction and
                    abs(pad.x-x)+pad.width/2. < crossing.spec.width/2.):
                return ApproachProfile('split', route=route, legend=name)
    return None


def _toll_paint_axes(context, frame, points, pavements, left_hand):
    """The renderer's lane shifts near booths, before it paints the French lane grid."""
    import lanesections

    near = {int(i) for q in _xy(frame, points) for i in exitsigns._near_rows(pavements, q, 30.)}
    rows = [pavements[i] for i in sorted(near) if pavements[i][1].paint_offset is not None]
    if not rows:
        return {}
    lon, lat = np.asarray(points).T
    pad = 210. / 110540.
    lon_pad = pad / max(.01, float(dnp.cos(np.radians(lat)).min()))
    station = mapcells.cells_for_points(lat, lon)
    nearby = mapcells.cells_near_points(lat, lon, pad, lon_pad)
    copies = roads.copies_of([context.cell(k) for k in dict.fromkeys((*station, *nearby))])

    def lane_shifts(features):
        return roads.lane_shifts(features, context.urban, context.widths, left_hand)

    axes = {}
    for fid, _, line, _ in rows:
        found = copies.get(fid.rsplit(':', 1)[-1])
        if not found:
            continue
        features, i = found[0]
        profile = lanesections.profile(features, i)
        shifts = () if profile and profile['extra'] else roads.joint_desc(found, lane_shifts)
        if not shifts and not (profile and profile['extra']):
            continue
        line_lat, line_lon, _ = frame.enu_to_geodetic(line[:, 0], line[:, 1], 0.)
        shift = (roads.shift_at(shifts, line_lon, line_lat) if shifts else
                 profile['shift'] * (1. - lanesections.growth(profile, line_lon, line_lat)))
        if shift is not None and np.any(shift):
            axes[id(line)] = roads.offset_polyline(line, shift)
    return axes


def _toll_pavements(context, frame, points, left_hand, margin=None, *, paint=True):
    """Prefer a toll's local road copy to duplicates in the wider approach query."""
    wide = (context.pavements(frame, points, left_hand) if margin is None
            else context.pavements(frame, points, left_hand, margin))
    if not wide or not isinstance(context, signroads.Context):
        return wide
    # A neighbouring cell can carry the same way with a different inferred lane layout.
    # Use the station cells first and keep the wider query for barriers and approaches.
    local = context.pavements(frame, points, left_hand, margin=0.)
    result = wide
    if local and local is not wide:
        rows = list(local)
        outlines = list(exitsigns._outlines(local))
        local_ids = {row[0] for row in rows}
        for row, outline in zip(wide, exitsigns._outlines(wide)):
            if row[0] not in local_ids:
                rows.append(row)
                outlines.append(outline)
        result = signroads.Pavements(rows, outlines)
    if paint and (axes := _toll_paint_axes(context, frame, points, result, left_hand)):
        if result is wide:
            result = signroads.Pavements(wide, exitsigns._outlines(wide))
        result.paint_axes = axes
    return result


def _advance_split(frame, elev, ident, crossing, connections, pavement, barriers, chunks, profile, blocked):
    chain = list(_upstream(crossing, connections, ADVANCE_MAX_M))
    for distance in (180, 150, 135, 120, 105, 90, 75, 60):
        station = _advance_station(crossing, chain, distance, chunks, numbered=True)
        if station is not None:
            candidate = _advance_shoulder(frame, elev, ident, *station, pavement, barriers, chunks, profile=profile)
            if candidate is not None and not blocked(candidate):
                return replace(candidate, distance_m=distance)
    return None


def _approach_spans(frame, context, points, margin, left_hand):
    """Include bridges and tunnels in the distance trace, with no sign planting on them."""
    if not isinstance(context, signroads.Context):
        return ()
    feats = context.around(points, margin=margin)
    spans = []
    for kind, specs, parts in (('bridge', roads.bridge_specs, roads.bridge_parts),
                               ('tunnel', roads.tunnel_specs, roads.tunnel_parts)):
        for i, spec in enumerate(specs(feats)):
            if spec is None:
                continue
            link = signroads.is_link(feats, i)
            if not (link or spec.cls in (*exitsigns.MAIN_CLASSES, *exitsigns.EXPRESSWAY_CLASSES)):
                continue
            fid = kind + ':' + signroads.feature_id(feats, i)
            road = signroads.spec(spec, link, left_hand)
            for line in parts(feats, i):
                if len(line) >= 2:
                    spans.append((fid, road, _xy(frame, line), spec.width))
    return spans


def _countdown_layout(md, frame, box, elev, context, chunks, left_hand, guide_blocked):
    """Read long approaches from the bundled index without widening the live infrastructure query."""
    from dem import DemUnavailable
    import euguardrails
    import revisit

    spread = np.asarray((-1., -1., 1., 1.))
    limit = max(COUNTDOWN_STATIONS)
    # At the edge of the search, retain any peer candidate that could conflict.
    area = np.asarray(box) + COUNTDOWN_MARGIN_M * spread
    anchors = frtollsource.nodes(frame, area + (limit + 12.) * spread)
    if not anchors:
        return [], [], set()
    ax, ay = np.asarray([row[:2] for row in anchors]).T
    lat, lon, _ = frame.enu_to_geodetic(ax, ay, 0.)
    points = np.column_stack((lon, lat))
    margin = limit + COUNTDOWN_MARGIN_M
    pavements = _toll_pavements(context, frame, points, left_hand, margin, paint=False)
    if not pavements:
        return [], [], set()
    crossings = _crossings(anchors, pavements)
    if not crossings:
        return [], [], set()
    grade_separated = _approach_spans(frame, context, points, margin, left_hand)
    separated = {fid for fid, _, _, _ in grade_separated}
    connections = _approach_ends(pavements, grade_separated)
    chains = {c.id: list(_upstream(c, connections, limit + 1.)) for c in crossings}
    outlets = defaultdict(list)
    for crossing in crossings:
        name = str(crossing.tags.get('name') or crossing.tags.get('operator:ref') or '').strip().casefold()
        chain = chains[crossing.id]
        if not name or not chain:
            continue
        start = crossing.line[0 if crossing.spec.dir > 0 else -1, :2]
        if dnp.norm(chain[0][2][-1] - start) <= 1.5:
            outlets[name].append(crossing)
    projections = []
    for crossing in sorted(crossings, key=lambda c: (c.spec.link, -(c.spec.lanes or 1), c.id)):
        name = str(crossing.tags.get('name') or crossing.tags.get('operator:ref') or '').strip().casefold()
        # An alternate lane is through to the same local toll only if its mapped start has a
        # verified, uninterrupted path to a booth. Real exits still end the upstream trace.
        peers = {(id(other.line), other.spec.dir) for other in outlets.get(name, ()) if other.id != crossing.id
                 and dnp.norm(other.point - crossing.point) <= MAX_ROOF_SPAN_M}
        chain = list(_upstream(crossing, connections, limit + 1., peers)) if peers else chains[crossing.id]
        for distance in COUNTDOWN_STATIONS:
            station = _advance_station(crossing, chain, distance, (), numbered=True, separated=separated)
            if station is not None and geotiles.box_owns(area, *station[0]):
                projections.append((crossing.id, distance, station, None))
        if profile := _payment_advance_profile(crossing):
            station = _advance_station(crossing, chain, PAYMENT_STATION_M, (), numbered=True, separated=separated)
            if station is not None and geotiles.box_owns(area, *station[0]):
                projections.append((crossing.id, PAYMENT_STATION_M, station, profile))
    if not projections:
        return [], [], set()

    pavement = signplacement.Context(exitsigns._outlines(pavements))
    barriers = _mapped_barriers(md, frame, anchors, search_box=area + 45. * spread)
    output, peers, placed, covered = [], [], [], set()
    for crossing_id, distance, (q, travel, spec, lanes), profile in projections:
        if exitsigns._on_deck(q, chunks, spec.width / 2.):
            continue
        ident = f"booth:{crossing_id}:{'payment' if profile is not None else distance}"
        try:
            candidate = (_advance_span(frame, elev, ident, q, travel, spec, lanes, pavements, pavement, barriers, chunks)
                         if profile is None else None)
            if candidate is None or guide_blocked(candidate):
                candidate = _advance_shoulder(frame, elev, ident, q, travel, spec, lanes, pavement, barriers, chunks,
                                               profile=profile)
        except DemUnavailable:
            revisit.fault(here=True)
            continue
        if candidate is None or guide_blocked(candidate) or euguardrails.country_at(frame, candidate.centre) != 'FR':
            continue
        competing = _guide_conflict(candidate, peers)
        # A candidate only needs its immediate peers. Its priority therefore
        # does not change with the tiles that happen to be loaded around it.
        descriptor = _advance_descriptor(candidate)
        peers.append(descriptor)
        if not competing:
            placed.append(descriptor)
            if distance == min(COUNTDOWN_STATIONS):
                covered.add(crossing_id)
            if geotiles.box_owns(box, *candidate.centre[:2]):
                output.append(replace(candidate, distance_m=distance))
    return output, placed, covered


def _advance_descriptor(sign):
    poles = (-sign.width / 2., sign.width / 2.) if sign.roadside else tuple(f.x for f in sign.supports)
    return dict(centre=sign.centre, travel=sign.travel, poles=poles, roadside=sign.roadside)


def tile_layout(md, frame, box, elev, context, chunks=(), left_hand=False, *, guide_gantries=None, include_sites=True):
    """Owned shelters and a safely spaced advance span on each directed approach."""
    from dem import DemUnavailable
    import euguardrails
    import revisit

    nearby, accepted = None, []

    def guide_blocked(sign):
        nonlocal nearby
        if nearby is None:
            nearby = tuple(guide_gantries()) if guide_gantries else ()
        return _guide_conflict(sign, nearby)

    def blocked(sign):
        return guide_blocked(sign) or _guide_conflict(sign, accepted)

    advances, countdown, covered = _countdown_layout(md, frame, box, elev, context, chunks, left_hand, guide_blocked)
    accepted.extend(countdown)
    payment, peers = frfreeflow.layout(md, frame, box, elev, context, chunks, left_hand, blocked)
    advances.extend(payment)
    accepted.extend(peers)
    nodes, roofs = _source(md, frame, box, context, margin=max(ROOF_REACH_M, HALO_M + ADVANCE_MAX_M))
    if not nodes:
        return [], advances
    x, y = np.array([v[:2] for v in nodes]).T
    lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
    lon_lat = np.column_stack((lon, lat))
    roads = _toll_pavements(context, frame, lon_lat, left_hand)
    if not roads:
        return [], advances
    crossings = _crossings(nodes, roads, roofs, physical=include_sites, two_way=True)
    if not crossings:
        return [], advances
    pavement = signplacement.Context(exitsigns._outlines(roads))
    barriers = _mapped_barriers(md, frame, nodes)
    site_chunks = None
    connections = _approach_ends(roads)
    sites = []

    def keep(advance):
        if euguardrails.country_at(frame, advance.centre) == 'FR':
            accepted.append(_advance_descriptor(advance))
            if geotiles.box_owns(box, *advance.centre[:2]):
                advances.append(advance)

    for group, roof in _groups(crossings, roofs):
        split = (roof is not None and roof.replaceable and
                 any(c.spec.oneway and not c.spec.link and (c.spec.lanes or 1) >= 2 for c in group))
        site = None
        if include_sites or split:
            if site_chunks is None:
                site_chunks = (*chunks, *local_decks(frame, context, lon_lat))
            site_box = (np.asarray(box) + ADVANCE_MAX_M * np.array([-1., -1., 1., 1.])) if split else box
            try:
                site = _plan_site(frame, site_box, elev, site_chunks, group, roof, pavement, roads, barriers, nodes)
            except DemUnavailable:
                revisit.fault(here=True)
            if (include_sites and site is not None and geotiles.box_owns(box, *site.centre[:2])
                    and euguardrails.country_at(frame, site.centre) == 'FR'):
                sites.append(site)
        approaches = sorted(group, key=lambda c: (c.spec.link, -(c.spec.lanes or 1), c.id))
        major = approaches[0]
        base = f'way:{roof.way}' if roof is not None and roof.way else f'booth:{major.id}'
        used_fids, used_sides = set(), set()
        for crossing in approaches:
            if (crossing.spec.cls == 'service' or crossing.fid in used_fids
                    or euguardrails.country_at(frame, (*crossing.point, 0.)) != 'FR'):
                continue
            used_fids.add(crossing.fid)
            if not crossing.spec.oneway:
                if _exact_crossing(crossing):
                    for sign in _two_way_advances(frame, elev, f'{base}:two-way:{crossing.id}', crossing,
                                                  connections, roads, pavement, barriers, chunks, blocked):
                        keep(sign)
                continue
            side = 1 if dnp.dot(crossing.travel, major.travel) > 0. else -1
            ident = f'{base}:{side}:{crossing.id}' if side in used_sides else f'{base}:{side}'
            used_sides.add(side)
            try:
                profile = _split_profile(site, crossing)
                advance = (_advance_split(frame, elev, ident+':split', crossing, connections, pavement, barriers,
                                          site_chunks or chunks, profile, blocked) if profile is not None else None)
                if advance is None and crossing.id not in covered:
                    advance = _advance(frame, elev, ident, crossing, connections, roads, pavement, barriers, chunks, blocked)
            except DemUnavailable:
                revisit.fault(here=True)
                continue
            if advance is not None:
                keep(advance)
    return sites, advances

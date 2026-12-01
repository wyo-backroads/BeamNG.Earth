"""Detect genuine crossings of shared French regional boundaries on rendered roads."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import dnp
import exitsigns
import furniture


DATA = Path(__file__).with_name('data') / 'fr_region_borders.json.gz'
ROAD_CLASSES = frozenset({'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified',
                          'residential', 'living_street'})
# 170 m deck trace + 12 m onto ground + 126 m shoulder-search relocalization,
# with room for the transverse panel and the samples across the boundary.
HALO_M = 350.
PROBE_M = 10.
SETBACK_M = 16.
AFTER_DECK_M = 12.
MAX_DECK_EXIT_M = 170.
JOIN_M = 1.25
MIN_NUDGE_M = .18
GRID_DEG = .025


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _corners(box, pad):
    x0, y0, x1, y1 = box
    return np.array([(x0-pad, y0-pad), (x0-pad, y1+pad), (x1+pad, y0-pad), (x1+pad, y1+pad),
                     ((x0+x1)/2., (y0+y1)/2.)])


def _lonlat(frame, xy):
    lat, lon, _ = frame.enu_to_geodetic(*np.asarray(xy).T, 0.)
    return np.column_stack((lon, lat))


class Borders:
    """Read-only short-line geometry indexed by geographic cells."""

    def __init__(self, data):
        self.regions = data['regions']
        self.source = data['source']
        encoding = data.get('encoding')
        if encoding not in (None, 'delta-e6'):
            raise ValueError('Unsupported regional boundary encoding')
        starts, ends, codes = [], [], []
        for left, right, points in data['borders']:
            if left == right or left not in self.regions or right not in self.regions:
                raise ValueError('Invalid regional neighbours')
            line = (np.cumsum(np.asarray(points, dtype=np.int64), axis=0) * 1e-6 if encoding else
                    np.asarray(points, dtype=np.float64))
            if len(line) < 2 or line.shape[1:] != (2,) or not np.isfinite(line).all():
                raise ValueError('Invalid regional boundary line')
            keep = np.any(line[:-1] != line[1:], axis=1)
            starts.append(line[:-1][keep])
            ends.append(line[1:][keep])
            codes.extend([(left, right)]*int(keep.sum()))
        self.a = np.concatenate(starts) if starts else np.empty((0, 2))
        self.b = np.concatenate(ends) if ends else np.empty((0, 2))
        self.codes = tuple(codes)
        self.low, self.high = np.minimum(self.a, self.b), np.maximum(self.a, self.b)
        self.grid = defaultdict(list)
        for j, (start, end) in enumerate(zip(np.floor(self.low/GRID_DEG).astype(int),
                                               np.floor(self.high/GRID_DEG).astype(int))):
            for x in range(start[0], end[0]+1):
                for y in range(start[1], end[1]+1):
                    self.grid[x, y].append(j)

    def near(self, bounds):
        lo, hi = bounds.min(axis=0), bounds.max(axis=0)
        (x0, y0), (x1, y1) = np.floor([lo/GRID_DEG, hi/GRID_DEG]).astype(int)
        ids = np.asarray(sorted({i for x in range(x0, x1+1) for y in range(y0, y1+1)
                                 for i in self.grid.get((x, y), ())}), dtype=np.intp)
        return ids[((self.low[ids] <= hi) & (self.high[ids] >= lo)).all(axis=1)]


@lru_cache(maxsize=1)
def _asset():
    try:
        raw = DATA.read_bytes()
    except OSError:
        return None, b''
    return hashlib.sha256(b'fr-region-borders-1\0'+raw).hexdigest()[:16], raw


def version():
    return _asset()[0]


@lru_cache(maxsize=1)
def _catalogue():
    try:
        data = json.loads(gzip.decompress(_asset()[1]))
        return Borders(data) if data['format'] == 1 else None
    except (OSError, EOFError, ValueError, TypeError, KeyError):
        return None


@dataclass(frozen=True)
class Ribbon:
    fid: str
    spec: object
    xy: np.ndarray
    arc: np.ndarray
    deck: bool = False


def _eligible(spec):
    return (spec.cls in ROAD_CLASSES and not spec.link and spec.kind == 'paved'
            and (not spec.oneway or spec.dir in (-1, 1)))


def _ribbons(frame, context, bounds, box, left_hand):
    def append(fid, spec, xy, deck=False):
        if not _eligible(spec) or not np.isfinite(xy).all():
            return
        xy = xy[np.r_[True, dnp.norm(np.diff(xy, axis=0), axis=1) > .001]]
        if len(xy) < 2 or np.any(xy.min(axis=0) > box[2:]) or np.any(xy.max(axis=0) < box[:2]):
            return
        lines.append(Ribbon(str(fid), spec, xy, furniture._arclen(xy), deck))

    lines = []
    for fid, spec, line, _ in context.pavements(frame, bounds, left_hand):
        if len(line) >= 2:
            append(fid, spec, np.asarray(line)[:, :2])
    # Sign-road pavement rows contain ground only. Follow surveyed road-deck
    # ribbons to a connected incoming/outgoing verge before mounting a sign.
    if hasattr(context, 'around'):
        import roads
        import signroads

        data = context.around(bounds)
        if data is not None:
            for i, spec in enumerate(roads.bridge_specs(data)):
                if spec is None:
                    continue
                value = signroads.spec(spec, spec.link, left_hand)
                if not _eligible(value):
                    continue
                for line in roads.bridge_parts(data, i):
                    if len(line) >= 2:
                        append(signroads.feature_id(data, i), value, exitsigns._xy(frame, line), True)
    return lines


def _station(road, at, sign):
    k = int(np.clip(np.searchsorted(road.arc, at, side='right' if sign > 0 else 'left')-1,
                    0, len(road.arc)-2))
    length = road.arc[k+1] - road.arc[k]
    axis = (road.xy[k+1] - road.xy[k])/length
    return road.xy[k] + axis*(at - road.arc[k]), axis*sign


class Trace:
    """Trace unique, aligned neighbouring road fragments at exact Overture splits."""

    def __init__(self, lines):
        self.lines = lines
        self.ends = defaultdict(list)
        for i, line in enumerate(lines):
            for j, point in enumerate(line.xy[[0, -1]]):
                self.ends[tuple(np.floor(point/JOIN_M).astype(int))].append((i, j))

    def _next(self, i, point, axis, seen):
        origin = self.lines[i]
        x, y = np.floor(point/JOIN_M).astype(int)
        candidates = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j, end in self.ends.get((x+dx, y+dy), ()):
                    road = self.lines[j]
                    if j in seen or origin.spec.cls != road.spec.cls:
                        continue
                    start, direction = (road.arc[-1], -1) if end else (0., 1)
                    q, forward = _station(road, start, direction)
                    gap = float(dnp.norm(q - point))
                    if gap <= JOIN_M and dnp.dot(axis, forward) >= .88:
                        same_source = (origin.fid == road.fid or exitsigns._way_id(origin.fid) is not None
                                       and exitsigns._way_id(origin.fid) == exitsigns._way_id(road.fid))
                        candidates.append((not same_source, gap, j, start, direction))
        if candidates:
            ranked = sorted(candidates)
            if len(ranked) == 1 or ranked[0][0] != ranked[1][0]:
                return ranked[0][1:]
        return None

    def walk(self, i, at, direction, distance, *, ground=False):
        carried, permissions, seen = 0., 3, set()
        while len(seen) < 8:
            road = self.lines[i]
            if road.spec.oneway:
                permissions &= 1 if road.spec.dir == direction else 2
            end = road.arc[-1] if direction > 0 else 0.
            available = abs(end-at)
            if available >= distance and (not ground or not road.deck):
                station = at + direction*distance
                return i, *_station(road, station, direction), permissions, station, direction
            carried += available
            if carried > MAX_DECK_EXIT_M:
                return None
            seen.add(i)
            continuation = self._next(i, *_station(road, end, direction), seen)
            if continuation is None:
                return None
            gap, i, at, direction = continuation
            carried += gap
            distance = max(distance-available-gap, AFTER_DECK_M if ground and road.deck else 0.)
        return None


def _intersections(road, a, b, low, high):
    """Road stations where a mapped administrative segment crosses its centreline."""
    start, end = road.xy[:-1], road.xy[1:]
    spans = np.flatnonzero(((np.minimum(start, end) <= high.max(axis=0)) &
                            (np.maximum(start, end) >= low.min(axis=0))).all(axis=1))
    for j in spans:
        p, q = start[j], end[j]
        lo, hi = np.minimum(p, q), np.maximum(p, q)
        ix = np.flatnonzero(((low <= hi) & (high >= lo)).all(axis=1))
        if not len(ix):
            continue
        road_vec = q-p
        edge = b[ix] - a[ix]
        den = _cross(road_vec, edge)
        active = np.abs(den) > 1e-6
        safe = np.where(active, den, 1.)
        t = _cross(a[ix]-p, edge)/safe
        u = _cross(a[ix]-p, road_vec)/safe
        hit = active & (t >= -1e-7) & (t <= 1.+1e-7) & (u >= -1e-7) & (u <= 1.+1e-7)
        for segment, weight in zip(ix[hit], np.clip(t[hit], 0., 1.)):
            yield p+road_vec*weight, road.arc[j]+(road.arc[j+1]-road.arc[j])*weight, int(segment)


def _region_at(q, a, b, codes, reach=35.):
    edge = b-a
    rel = q-a
    length = np.maximum(np.sum(edge*edge, axis=1), 1e-12)
    t = np.clip(np.sum(rel*edge, axis=1)/length, 0., 1.)
    residual = rel-t[:, None]*edge
    distances = dnp.norm(residual, axis=1)
    nearest = distances.min()
    if not MIN_NUDGE_M <= nearest <= reach:
        return None
    # At a vertex both incident edges can be equally near. Accept only an
    # unambiguous side of the shared boundary, also at triple-region joints.
    side = _cross(edge, rel)/np.sqrt(length)
    labels = {codes[j][int(side[j] < 0.)] for j in np.flatnonzero(distances <= nearest+.05)
              if abs(side[j]) >= MIN_NUDGE_M}
    return next(iter(labels)) if len(labels) == 1 else None


def region_lookup(frame, box):
    """Classify proposed roadside supports against the nearby oriented borders."""
    catalogue = _catalogue()
    ids = catalogue.near(_lonlat(frame, _corners(box, HALO_M))) if catalogue is not None else []
    if not len(ids):
        return None
    a = exitsigns._xy(frame, catalogue.a[ids])
    b = exitsigns._xy(frame, catalogue.b[ids])
    codes = tuple(catalogue.codes[j] for j in ids)
    return lambda point: _region_at(point, a, b, codes, reach=HALO_M)


def records(frame, box, context, left_hand=False):
    """Regional welcome seeds on actual entering roads. The caller owns clearance and tile placement."""
    catalogue = _catalogue()
    if catalogue is None:
        return []
    bounds = _lonlat(frame, _corners(box, HALO_M))
    ids = catalogue.near(bounds)
    if not len(ids):
        return []
    a = exitsigns._xy(frame, catalogue.a[ids])
    b = exitsigns._xy(frame, catalogue.b[ids])
    codes = tuple(catalogue.codes[j] for j in ids)
    low, high = np.minimum(a, b), np.maximum(a, b)
    local = np.asarray(box)+np.array([-1., -1., 1., 1.])*HALO_M
    trace = Trace(_ribbons(frame, context, bounds, local, left_hand))
    crossings = [tuple(_intersections(road, a, b, low, high)) for road in trace.lines]
    rows, accepted = [], []
    for i, road in enumerate(trace.lines):
        for cross, at, candidate in crossings[i]:
            if np.any(cross < local[:2]) or np.any(cross >= local[2:]):
                continue
            upstream, downstream = (trace.walk(i, at, sign, PROBE_M) for sign in (-1, 1))
            if upstream is None or downstream is None:
                continue
            before = _region_at(upstream[1], a, b, codes)
            after = _region_at(downstream[1], a, b, codes)
            if before == after or {before, after} != set(codes[candidate]):
                continue
            for sign, origin, destination, entry, approach in ((1, before, after, downstream, upstream),
                                                                  (-1, after, before, upstream, downstream)):
                if not entry[3] & 1 or not approach[3] & 2:
                    continue
                seed = trace.walk(i, at, sign, SETBACK_M, ground=True)
                if seed is None or not seed[3] & 1:
                    continue
                j, q, direction, _, station, way_direction = seed
                if _region_at(q, a, b, codes, reach=MAX_DECK_EXIT_M+SETBACK_M) != destination:
                    continue
                if any(to == destination and dnp.norm(p-cross) < 2. and dnp.dot(heading, direction) > .9
                       for to, p, heading in accepted):
                    continue
                current = trace.lines[j]
                next_crossing = min((abs(candidate_at-station) for _, candidate_at, _ in crossings[j]
                                     if (candidate_at-station)*way_direction > .5), default=float('inf'))
                point, feature = _lonlat(frame, [q, cross]).tolist()
                accepted.append((destination, cross, direction))
                road_key = hashlib.blake2s(current.fid.encode(), digest_size=4).hexdigest()
                oid = f"region-{origin}-{destination}-{feature[0]:.5f}-{feature[1]:.5f}-{road_key}"
                row = dict(id=oid, kind='regional_welcome', name=catalogue.regions[destination], point=point,
                           feature_point=feature, travel=direction.tolist(), road_fid=current.fid,
                           region_codes=[origin, destination], source=[catalogue.source])
                if next_crossing != float('inf'):
                    row['max_advance_m'] = max(0., next_crossing-5.)
                rows.append(row)
    return rows

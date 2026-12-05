"""Footprint and terrain fit for the historic landmarks of Arques-la-Bataille."""

from dataclasses import dataclass, replace
import unicodedata

import numpy as np

import mapgeom


@dataclass(frozen=True)
class Site:
    kind: str
    ref: str
    name: str
    centre: tuple[float, float]
    heading: tuple[float, float]
    area: tuple[float, float]
    height: float
    margin: float


# POP PA00100545 and PA00100544. The church's positive axis points toward its
# east-southeast chancel, and the castle's toward its northern foregate.
CHURCH = Site('church', 'w32499204', 'eglise notre dame de l assomption',
              (49.8821801, 1.1281984), (.9314, -.3639), (1000., 1600.), 39., 45.)
CASTLE = Site('castle', 'r8514361', 'chateau d arques la bataille',
              (49.8774776, 1.1268073), (-.4640, .8858), (7700., 12300.), 26., 125.)
WALL_SAMPLE_M = 4.


@dataclass(frozen=True)
class Plan:
    kind: str
    height: float
    origin: tuple[float, float]
    along: tuple[float, float]
    across: tuple[float, float]
    walls: tuple[np.ndarray, ...] = ()
    wall_grade: tuple[np.ndarray, ...] = ()


@dataclass(frozen=True)
class Placement:
    plan: Plan
    ring: np.ndarray
    centre: tuple[float, float]
    replaced: frozenset[tuple[int, int]]


def _near(frame, bounds, site):
    if abs(frame.lat0 - site.centre[0]) > 1. or abs(frame.lon0 - site.centre[1]) > 2.:
        return None
    x, y, _ = frame.geodetic_to_enu(*site.centre, 0.)
    x0, y0, x1, y1 = bounds
    m = site.margin
    if x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m:
        return float(x), float(y)
    return None


def _name(value):
    raw = unicodedata.normalize('NFKD', str(value).replace('’', "'"))
    raw = raw.encode('ascii', 'ignore').decode('ascii').lower()
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in raw).split())


def _wall_samples(ring):
    edge = np.roll(ring, -1, axis=0) - ring
    counts = np.maximum(1, np.ceil(np.linalg.norm(edge, axis=1) / WALL_SAMPLE_M).astype(int))
    return np.concatenate([p + np.arange(n)[:, None] / n * d for p, d, n in zip(ring, edge, counts)])


def placements(frame, bounds, layers, skip):
    """Find intact source polygons from layers already needed by the building tile."""
    for site in (CHURCH, CASTLE):
        pin = _near(frame, bounds, site)
        if pin is not None and (found := _placement(frame, bounds, layers, skip, site, pin)) is not None:
            yield found


def _placement(frame, bounds, layers, skip, site, pin):
    import buildings

    tile_origin = np.asarray(bounds[:2])
    targets = set()
    best = None
    for layer in layers:
        if not isinstance(layer, mapgeom.Features) or not len(layer):
            continue
        cx, cy = layer.outer_centres(frame)
        attrs = layer.attrs
        src, names = attrs.get('src_record'), attrs.get('name')
        for i in np.flatnonzero((abs(cx - pin[0]) < 23.) & (abs(cy - pin[1]) < 24.)):
            if layer.kind[i] != mapgeom.POLYGON or layer.ids[i] in skip:
                continue
            if ('is_underground' in attrs and attrs['is_underground'][i]) or ('level' in attrs and attrs['level'][i] < 0):
                continue
            exact = src is not None and str(src[i]).partition('@')[0] == site.ref
            if not exact and (names is None or _name(names[i]) != site.name):
                continue
            parts = layer.parts(i)
            if len(parts) != 1 or not parts[0]:
                continue
            rings = []
            for raw in parts[0]:
                xy = np.column_stack(mapgeom.enu_xy(layer, frame, np.asarray(raw, np.float64))) - tile_origin
                ring = buildings.clean_ring(xy)
                if ring is not None:
                    rings.append(ring)
            if not rings or not (site.area[0] <= abs(buildings._area2(rings[0])) / 2 <= site.area[1]):
                continue
            if site.kind == 'castle' and sum(abs(buildings._area2(hole)) / 2 > 700. for hole in rings[1:]) < 2:
                continue   # A clipped footprint without its courtyards would fill the ruin again.
            rank = (exact, len(rings), len(rings[0]))
            targets.add((id(layer), int(i)))
            if best is None or rank > best[0]:
                best = rank, rings, (float(cx[i]), float(cy[i]))
    if best is None:
        return None
    _, rings, point = best
    origin, along, _, _ = buildings.oriented_box(rings[0])
    if np.dot(along, site.heading) < 0.:
        along = -along
    across = (-float(along[1]), float(along[0]))
    walls = tuple(_wall_samples(ring) for ring in rings[1:]) if site.kind == 'castle' else ()
    plan = Plan(site.kind, site.height, tuple(origin), tuple(along), across, walls)
    return Placement(plan, _wall_samples(rings[0]) if walls else rings[0], point, frozenset(targets))


def with_wall_grade(plan, frame, x0, y0, elev, fallback):
    """Sample wall bases with the same graded ground callback as building foundations."""
    xy = np.concatenate(plan.walls, axis=0)
    lat, lon, _ = frame.enu_to_geodetic(xy[:, 0] + x0, xy[:, 1] + y0, 0.)
    height = np.asarray(elev(lat, lon), np.float64)
    _, _, ground = frame.geodetic_to_enu(lat, lon, height)
    ground = np.where(np.isfinite(ground), ground, fallback)
    ends = np.cumsum([len(ring) for ring in plan.walls])[:-1]
    return replace(plan, wall_grade=tuple(np.split(np.asarray(ground, np.float64), ends)))

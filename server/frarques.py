"""Surveyed placement and terrain fit for the historic landmarks of Arques-la-Bataille."""

from dataclasses import dataclass, replace
from functools import lru_cache
import gzip
import json
from pathlib import Path
import unicodedata

import numpy as np

import fast
import mapgeom


@dataclass(frozen=True)
class Site:
    kind: str
    ref: str
    name: str
    heritage: str
    wikidata: str
    centre: tuple[float, float]
    heading: tuple[float, float]
    height: float
    margin: float


# POP PA00100545 and PA00100544. The church's positive axis points toward its
# east-southeast chancel, and the castle's toward its northern foregate.
CHURCH = Site('church', 'w32499204', 'eglise notre dame de l assomption',
              'PA00100545', 'Q21558945', (49.8821801, 1.1281984), (.9314, -.3639), 39., 45.)
CASTLE = Site('castle', 'r8514361', 'chateau d arques la bataille',
              'PA00100544', 'Q2968129', (49.8774776, 1.1268073), (-.4640, .8858), 26., 125.)
FOOTPRINTS = Path(__file__).with_name('data') / 'fr_arques_footprints.json.gz'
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


@lru_cache(maxsize=1)
def _footprints():
    # OSM w32499204@7 and r8514361@10. Keep every courtyard in the survey.
    with gzip.open(FOOTPRINTS, 'rt', encoding='utf-8') as raw:
        data = json.load(raw)
    return {site.kind: tuple(np.asarray(ring, np.float64) for ring in data[site.kind]['rings'])
            for site in (CHURCH, CASTLE)}


def placements(frame, bounds, layers, skip):
    """Use the surveyed footprints at every LOD, even on a partial map extract."""
    for site in (CHURCH, CASTLE):
        if (pin := _near(frame, bounds, site)) is not None:
            yield _placement(frame, bounds, layers, skip, site, pin)


def _same_building(survey, candidate):
    """Use the normal footprint-twin rule for rows without a preserved identity."""
    import buildings as b

    fast.require(266, 'footprint_twins')
    start = np.array([0, len(survey), len(survey) + len(candidate)], np.int64)
    xy = np.ascontiguousarray(np.vstack((survey, candidate)))
    return bool(fast._ef.footprint_twins(xy, start, np.array([1., 0.]), b.TWIN_SHARE, b.TWIN_STEP_M)[1])


def _identity(attrs, i, site):
    for key, expected in (('src_record', site.ref), ('ref:mhs', site.heritage), ('wikidata', site.wikidata)):
        if key in attrs and str(attrs[key][i]).partition('@')[0] == expected:
            return True
    return 'name' in attrs and _name(attrs['name'][i]) == site.name


def _replaced(frame, layers, skip, site, survey):
    lo, hi = survey.min(axis=0), survey.max(axis=0)
    targets = set()
    for layer in layers:
        if not isinstance(layer, mapgeom.Features) or not len(layer):
            continue
        attrs = layer.attrs
        box = layer.boxes(frame)
        nearby = (box[:, :2] < hi).all(axis=1) & (box[:, 2:] > lo).all(axis=1) & (layer.kind == mapgeom.POLYGON)
        for i in np.flatnonzero(nearby):
            if layer.ids[i] in skip:
                continue  # Already replaced by a different scenery layer.
            if ('is_underground' in attrs and attrs['is_underground'][i]) or ('level' in attrs and attrs['level'][i] < 0):
                continue
            if _identity(attrs, i, site):
                targets.add((id(layer), int(i)))
                continue
            # An unrelated small building within the site's envelope does not
            # match the full survey, and remains part of the ordinary scenery.
            parts = layer.parts(i)
            if len(parts) == 1 and parts[0] and len(parts[0][0]) >= 4:
                xy = np.column_stack(mapgeom.enu_xy(layer, frame, np.asarray(parts[0][0], np.float64)))
                if _same_building(survey, xy[:-1]):
                    targets.add((id(layer), int(i)))
    return frozenset(targets)


def _placement(frame, bounds, layers, skip, site, pin):
    import buildings

    survey = [np.column_stack(frame.geodetic_to_enu(*raw.T, 0.)[:2]) for raw in _footprints()[site.kind]]
    targets = _replaced(frame, layers, skip, site, survey[0][:-1])
    tile_origin = np.asarray(bounds[:2])
    rings = [buildings.clean_ring(raw - tile_origin) for raw in survey]
    origin, along, _, _ = buildings.oriented_box(rings[0])
    if np.dot(along, site.heading) < 0.:
        along = -along
    across = (-float(along[1]), float(along[0]))
    walls = tuple(_wall_samples(ring) for ring in rings[1:])
    plan = Plan(site.kind, site.height, tuple(origin), tuple(along), across, walls)
    return Placement(plan, _wall_samples(rings[0]) if walls else rings[0], pin, targets)


def with_wall_grade(plan, frame, x0, y0, elev, fallback):
    """Sample wall bases with the same graded ground callback as building foundations."""
    xy = np.concatenate(plan.walls, axis=0)
    lat, lon, _ = frame.enu_to_geodetic(xy[:, 0] + x0, xy[:, 1] + y0, 0.)
    height = np.asarray(elev(lat, lon), np.float64)
    _, _, ground = frame.geodetic_to_enu(lat, lon, height)
    ground = np.where(np.isfinite(ground), ground, fallback)
    ends = np.cumsum([len(ring) for ring in plan.walls])[:-1]
    return replace(plan, wall_grade=tuple(np.split(np.asarray(ground, np.float64), ends)))

"""Open-air masonry on mapped French castle-ruin footprints."""

from dataclasses import dataclass, replace
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import unicodedata

import numpy as np

import dmath
import dnp
import fast
from frchurches import _inside_rectangle, _rect


MAX_BOUNDARY_POINTS = 320
MAX_AREA_M2 = 40_000.
CATALOGUE_PATH = Path(__file__).with_name('data') / 'fr_castle_ruins.json.gz'
MATCH_RADIUS_M = 120.


@dataclass(frozen=True)
class Ruin:
    height: float
    points: np.ndarray
    triangles: np.ndarray
    walls: tuple[np.ndarray, ...]  # indexes of each wall loop into points
    crest: np.ndarray
    ground: np.ndarray | None = None


def catalogue_name(value):
    raw = unicodedata.normalize('NFKD', str(value or '')).encode('ascii', 'ignore').decode('ascii').lower()
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in raw).split())


@lru_cache(maxsize=1)
def version():
    try:
        return hashlib.sha256(CATALOGUE_PATH.read_bytes()).hexdigest()[:16]
    except FileNotFoundError:
        return 'none'


@lru_cache(maxsize=1)
def catalogue():
    try:
        with gzip.open(CATALOGUE_PATH, 'rt', encoding='utf-8') as source:
            rows = json.load(source)
    except FileNotFoundError:
        return {}, {}
    by_name, by_reference = {}, {}
    for reference, lat, lon, aliases in rows:
        position = (lat, lon)
        by_reference[reference] = position
        for alias in aliases:
            by_name.setdefault(alias, []).append(position)
    return by_name, by_reference


def catalogue_evidence(name, reference, lat, lon):
    """Require a named or referenced outline close to Mérimée's ruin record."""
    if lat is None or lon is None or not np.isfinite((lat, lon)).all():
        return False
    names, references = catalogue()
    if position := references.get(str(reference or '').strip().upper()):
        candidates = (position,)
    else:
        candidates = names.get(catalogue_name(name), ())
    east_m = 111_320.*dmath.cos(math.radians(lat))
    return any(math.hypot((y-lat)*111_320., (x-lon)*east_m) <= MATCH_RADIUS_M for y, x in candidates)


def plan(ring, holes, attrs, seed, length, half, area):
    """Retain mapped courts and infer one only where an open enclosure fits."""
    import buildings as b

    if (not 24. <= area <= MAX_AREA_M2 or length < 3. or half < .65
            or len(ring) + sum(len(hole) for hole in holes) > MAX_BOUNDARY_POINTS):
        return None
    centre, axis, _, _ = b.oriented_box(ring)
    across = np.array((-axis[1], axis[0]))
    if not holes and area >= 450. and half >= 7.:
        thickness = min(4., half*.19+1.1)
        for scale in (1., .85, .70):
            d, w = (length-thickness)*scale, (half-thickness)*scale
            if _inside_rectangle(ring, centre, axis, across, d, w):
                holes = (_rect(centre, axis, across, d, w)[::-1],)
                break

    loops = [ring, *holes]
    loops = [p if (b._area2(p) > 0.) == (i == 0) else p[::-1] for i, p in enumerate(loops)]
    edges = [np.roll(p, -1, axis=0)-p for p in loops]
    lengths = [dnp.hypot(d[:, 0], d[:, 1]) for d in edges]
    step = max(6., sum(float(d.sum()) for d in lengths)/(MAX_BOUNDARY_POINTS*.57))
    loops = [np.concatenate([p + np.arange(n)[:, None]*d/n for p, d, n in zip(
        ring_, edges_, np.maximum(1, np.ceil(lengths_/step).astype(int)))])
        for ring_, edges_, lengths_ in zip(loops, edges, lengths)]
    fast.require(177, 'triangulate_holes')
    points, triangles = fast._ef.triangulate_holes(loops[0], loops[1:])
    if not len(triangles):
        return None
    a, q, r = points[triangles].transpose(1, 0, 2)
    cap_area = abs(float(((q[:, 0]-a[:, 0])*(r[:, 1]-a[:, 1]) - (q[:, 1]-a[:, 1])*(r[:, 0]-a[:, 0])).sum()))/2
    wall_area = sum(b._area2(loop) for loop in loops)/2
    if wall_area <= 0. or abs(cap_area-wall_area) > .001*wall_area:
        return None  # Do not fill a mapped courtyard if its outline is unsound.
    indices = {tuple(p): i for i, p in enumerate(points)}
    if any(tuple(p) not in indices for loop in loops for p in loop):
        return None
    walls = tuple(np.asarray([indices[tuple(p)] for p in loop]) for loop in loops)

    height = float(np.clip(3.4+half*.42, 4.5, 19.))
    measured = attrs.get('height')
    if (measured is not None and attrs.get('height_src') not in b.ML_HEIGHT_SOURCES
            and np.isfinite(measured) and 1.8 <= measured <= 45.):
        height = float(measured)
    dx = dnp.matmul(points-centre, axis)
    dy = dnp.matmul(points-centre, across)
    surviving_end = (1. if seed < .5 else -1.)*length
    end_rise = np.maximum(0., 1.-abs(dx-surviving_end)/max(5., length*.66))
    roughness = [.10*dmath.sin(.29*x+.47*y+3.*seed)+.065*dmath.sin(.93*x-.59*y) for x, y in zip(dx, dy)]
    crest = .46+.42*end_rise+roughness
    return Ruin(height, points, triangles, walls, height*crest/crest.max())


def with_grade(ruin, frame, x0, y0, elev, fallback):
    lat, lon, _ = frame.enu_to_geodetic(ruin.points[:, 0]+x0, ruin.points[:, 1]+y0, 0.)
    height = np.asarray(elev(lat, lon), np.float64)
    _, _, ground = frame.geodetic_to_enu(lat, lon, height)
    return replace(ruin, ground=np.where(np.isfinite(ground), ground, fallback))


def draw(mesh, spec, gmin, gmax, looks, *, lite=False, collision=False):
    """Vary the surviving wall heights along the slope, leaving every court open."""
    import buildings as b

    ruin = spec.fr_ruin
    ground = ruin.ground if ruin.ground is not None else np.full(len(ruin.points), gmax)
    skirt = b.FOUNDATION_M if collision else b.SKIRT_LITE_M if lite else b.SKIRT_M
    top = ground+ruin.crest
    tint = (.76, .74, .68) if spec.fr_church in ('brittany', 'normandy', 'auvergne') else (.87, .82, .72)
    stone = looks[b.custom_look(b.STONE_RUBBLE, tint)]
    rubble = looks[b.custom_look(b.STONE_RUBBLE, (.69, .66, .60))]
    for loop in ruin.walls:
        for i, j in zip(loop, np.roll(loop, -1)):
            p, q = ruin.points[i], ruin.points[j]
            z, zz = ground[i]-skirt, ground[j]-skirt
            h, hh = top[i], top[j]
            u = float(dnp.hypot(*(q-p)))/b.SIDING_UV_M
            mesh.quad((*p, z), (*q, zz), (*q, hh), (*p, h), (0., z/b.SIDING_UV_M),
                      (u, zz/b.SIDING_UV_M), (u, hh/b.SIDING_UV_M), (0., h/b.SIDING_UV_M), stone)
    xyz = np.column_stack((ruin.points, top))
    uv = ruin.points/b.SIDING_UV_M
    for i, j, k in ruin.triangles:
        mesh.tri(xyz[i], xyz[j], xyz[k], uv[i], uv[j], uv[k], rubble)
    return True

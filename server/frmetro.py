"""Surface props at surveyed Paris Métro access points."""

from bisect import bisect_left, bisect_right
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

import frurbanfurniture
import furniture
import geotiles
import parking as parkingmod
import sidewalks
import signplacement
import streetfront
from frlocaldirections import barrier_context


VERSION = 'fr-metro-1'
DATA = Path(__file__).with_name('data') / 'fr_paris_metro.json'
ASSETS = (('fr_metro_stair', 1.07, 2.481), ('fr_metro_guimard', 1.35, 2.944),
          ('fr_metro_canopy', 1.32, 3.18))
HALO_M = 10.
CURB_PAD = .28
PASSAGE = 1.15


@lru_cache(maxsize=1)
def _inventory():
    doc = json.loads(DATA.read_text(encoding='utf-8'))
    entries = doc['entrances']
    return [entry[2] for entry in entries], entries


def _nearby(frame, box):
    low, high = np.asarray(box[:2]) - HALO_M, np.asarray(box[2:4]) + HALO_M
    lat, lon, _ = frame.enu_to_geodetic(np.array([low[0], low[0], high[0], high[0]]),
                                       np.array([low[1], high[1], low[1], high[1]]), np.zeros(4))
    if max(lon) < 2.222 or min(lon) > 2.470 or max(lat) < 48.799 or min(lat) > 48.920:
        return []
    longitudes, entries = _inventory()
    west, east = bisect_left(longitudes, min(lon)), bisect_right(longitudes, max(lon))
    nearby = [entry for entry in entries[west:east] if min(lat) <= entry[1] <= max(lat)]
    sites = []
    if nearby:
        ids, latitude, longitude, styles, bearings = zip(*nearby)
        x, y, _ = frame.geodetic_to_enu(latitude, longitude, np.zeros(len(nearby)))
        for ident, p, style, bearing in zip(ids, np.column_stack((x, y)), styles, bearings):
            if geotiles.box_owns(box, *p):
                sites.append((ident, p, style, bearing))
    return sorted(sites, key=lambda site: (-site[2], site[0]))


def relevant(frame, box):
    return bool(_nearby(frame, box))


def _corridors(roads, point):
    """The local visible street bearing when the stair itself has no surveyed direction."""
    best = None
    for _, spec, line, _ in roads:
        if len(line) < 2 or spec.cls in ('motorway', 'trunk', 'steps', 'track') or getattr(spec, 'tunnel', False):
            continue
        xy = np.asarray(line, dtype=float)[:, :2]
        if np.any(point < xy.min(axis=0)-30.) or np.any(point > xy.max(axis=0)+30.):
            continue
        starts, delta = xy[:-1], np.diff(xy, axis=0)
        length2 = np.einsum('ij,ij->i', delta, delta)
        usable = length2 > .04
        if not usable.any():
            continue
        starts, delta, length2 = starts[usable], delta[usable], length2[usable]
        t = np.clip(np.einsum('ij,ij->i', point-starts, delta) / length2, 0., 1.)
        closest = starts + t[:, None] * delta
        dist = np.linalg.norm(point-closest, axis=1)
        i = int(dist.argmin())
        if best is None or dist[i] < best[0]:
            best = float(dist[i]), closest[i], delta[i] / math.sqrt(length2[i])
    if best is None or best[0] > 30.:
        return ()
    _, closest, along = best
    away = point - closest
    side = np.array([-along[1], along[0]])
    if side @ away < 0.:
        side = -side
    # Try alignment along a pavement run before a stair perpendicular to it.
    return along, -along, side, -side


def _rectangle(p, across, inward, left, right, front, back):
    return p + np.asarray([left*across + front*inward, right*across + front*inward,
                           right*across + back*inward, left*across + back*inward])


def _contains(p, positions, radius, across, inward, half, reach):
    d = positions-p
    return np.any((np.abs(d @ across) < half + radius) & (d @ inward > -reach-radius) &
                  (d @ inward < 3.99+radius))


def _walk_planes(walks):
    for walk in walks or ():
        if (len(walk.get('pts', ())) < 2 or 'corner' in walk or walk.get('median') or walk.get('roundabout_curb')
                or walk.get('fid') == 'island'):
            continue
        curb, back = sidewalks._slab_edges(walk)
        if (ring := signplacement.ring_of(np.vstack((curb, back[::-1])))) is not None:
            yield ring, float(walk.get('height', walk.get('h', sidewalks.CURB_H)))


def rows(frame, box, roads, walks, ground, pavement, obstacles, props, *, signs=(), crossings=(),
         guardrails=(), parking=(), mapped=None):
    """Return prop rows and their clearance polygons, owned by the mapped mouth's tile."""
    sites = _nearby(frame, box)
    if not sites or obstacles is None:
        return [], []
    layers = tuple(mapped() or ()) if callable(mapped) else (mapped or ())
    edges = streetfront.barrier_lines(frame, layers, box)
    boundary = signplacement.pavement([(0.18, line) for line in edges], frurbanfurniture._crossing_rings(crossings))
    rails = barrier_context(guardrails)
    walk_planes = tuple(_walk_planes(walks))
    positions = np.asarray([row[1:3] for row in props if isinstance(row[0], str)] + list(signs), float).reshape(-1, 2)
    radius = .44
    default_bay = math.hypot(parkingmod.SPOT_W_M, parkingmod.SPOT_LEN_M)/2.
    bays = np.asarray([(*bay[:2], math.hypot(*bay[5:7])/2. if len(bay) >= 7 else default_bay)
                       for bay in parking], float).reshape(-1, 3)
    results, footprints = [], []
    for _, origin, style, bearing in sites:
        group, half, height = ASSETS[style]
        if bearing is None:
            axes = _corridors(roads, origin)
        else:
            theta = math.radians(bearing)
            axes = (np.array([math.sin(theta), math.cos(theta)]),)
        placed = False
        for inward in axes:
            across = np.array([inward[1], -inward[0]])
            for offset in (0., .55, -.55, 1.1, -1.1):
                point = origin + offset*across
                footprint = _rectangle(point, across, inward, -half, half, -.45, 3.99)
                approach = _rectangle(point, across, inward, -half, half, -1.43, 3.99)
                nearby_entrances = signplacement.Context(footprints)
                contexts = (pavement, obstacles, rails, boundary, nearby_entrances)
                if not all(ctx.clear_polygon(approach, CURB_PAD) for ctx in contexts):
                    continue
                if _contains(point, positions, radius, across, inward, half, 1.43):
                    continue
                if _contains(point, bays[:, :2], bays[:, 2], across, inward, half, .45):
                    continue
                # Leave a clear route around at least one side, including at constrained sidewalk sites.
                side_clear = False
                for edge in (-1., 1.):
                    a, b = sorted((edge*half, edge*(half+PASSAGE)))
                    path = _rectangle(point, across, inward, a, b, -.7, 3.95)
                    if (all(ctx.clear_polygon(path, .12) for ctx in contexts) and
                            not _contains(point+edge*across*(half+PASSAGE/2), positions, radius, across, inward,
                                          PASSAGE/2, .7)):
                        side_clear = True
                        break
                if not side_clear:
                    continue
                z = np.asarray(ground(np.vstack((point, footprint, point+2.*inward))), float)
                if not np.isfinite(z).all() or np.ptp(z) > .26:
                    continue
                lift = max((height for ring, height in walk_planes if signplacement.inside(point, ring)), default=0.)
                results.append([group, *np.round(point, 3).tolist(), round(float(np.median(z)+lift), 3),
                                round(furniture._yaw(*across), 2) % 360., 1., height, .16])
                footprints.append(footprint)
                placed = True
                break
            if placed:
                break
    return results, footprints

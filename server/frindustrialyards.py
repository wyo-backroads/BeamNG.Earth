"""Parked equipment and storage along buildings in active French industrial yards."""

import math

import numpy as np

import geotiles
import signplacement


VERSION = 'fr-industrial-yards-1'
LAND = frozenset({'industrial', 'warehouse', 'depot', 'storage', 'logistics'})
MODELS = (
    ('fr_yard_forklift', 2.375, (1.84, .60)),
    ('fr_yard_freight', 1.25, (1.18, .50)),
    ('fr_yard_reels', 1.36, (1.27, .60)),
    ('fr_yard_totes', 2.18, (1.18, .49)),
)
COLLISION_BOXES = {group: (height, ((-x, -y, 0., x, y, height),)) for group, height, (x, y) in MODELS}
SITE_MIN_M2 = 500.
TILE_LIMIT = 8
BUILDING_REACH_M = 23.


def _building_edges(buildings):
    """Nearby warehouse frontage evidence, restricted to full building outlines."""
    points, offsets = buildings
    rings = [points[a:b] for a, b in zip(offsets, offsets[1:]) if b-a >= 3]
    if not rings:
        empty = np.empty((0, 2))
        return empty, empty
    return np.concatenate(rings), np.concatenate([np.roll(ring, -1, axis=0) for ring in rings])


def _frontage(point, starts, ends):
    close = np.all(np.minimum(starts, ends) - BUILDING_REACH_M <= point, axis=1)
    close &= np.all(np.maximum(starts, ends) + BUILDING_REACH_M >= point, axis=1)
    a, b = starts[close], ends[close]
    if len(a) == 0:
        return None
    delta = b - a
    lengths = (delta * delta).sum(axis=1)
    progress = ((point - a) * delta).sum(axis=1) / np.maximum(lengths, .001)
    nearest = a + delta * np.clip(progress, 0., 1.)[:, None]
    distances = np.linalg.norm(nearest - point, axis=1)
    index = int(np.argmin(np.where(lengths >= 1., distances, np.inf)))
    if lengths[index] >= 1. and 4. <= distances[index] <= BUILDING_REACH_M:
        return delta[index] / math.sqrt(lengths[index])
    return None


def rows(frame, box, elev, sites, *, segment, buildings, surface, obstacles, occupied, clearance=None):
    import areaprops
    import countrybounds

    starts, ends = _building_edges(buildings)
    if not len(starts):
        return []
    used_rows = [(row[1], row[2], 6.5 if row[0] in ('container', 'stack') else 2.) for row in occupied
                 if isinstance(row[0], str) and row[0] not in ('lampglow', 'lamplens')]
    used = np.asarray(used_rows, float).reshape(-1, 3)
    road_edges = segment.copy()
    road_edges[:, 4] += 2.4
    candidates = []
    for fid, pts, off, bounds, _ in sites:
        if not areaprops._meets(box, bounds) or areaprops._area(pts, off) < SITE_MIN_M2:
            continue
        # A conservative square slot stays inside industrial land even if the prop turns to match the building.
        slots = areaprops._grid(pts, off, math.nan, (4.3, 4.3), (10.5, 9.0), (3, 2), (11., 8.),
                                1.4, road_edges, buildings, 2., box)
        for x, y, _, i, j in slots:
            priority = areaprops._h01(fid, int(i), int(j), 'industrial')
            if priority < .28 and geotiles.box_owns(box, x, y):
                candidates.append((priority, fid, int(i), int(j), x, y))
    result = []
    if not candidates:
        return result
    countries_at = countrybounds.bundled().codes_at
    for _, fid, i, j, x, y in sorted(candidates):
        point = np.array([x, y])
        axis = _frontage(point, starts, ends)
        if axis is None or any(math.hypot(*(point - row[1:3])) < 7. for row in result):
            continue
        if areaprops._h01(fid, i, j, 'direction') < .5:
            axis = -axis
        group, height, half = MODELS[int(areaprops._h01(fid, i, j, 'equipment') * len(MODELS))]
        along = axis * half[0]
        across = np.array([-axis[1], axis[0]]) * half[1]
        footprint = np.asarray([point-along-across, point+along-across, point+along+across, point-along+across])
        if (np.any(np.linalg.norm(used[:, :2] - point, axis=1) < used[:, 2] + max(half))
                or not surface.clear_polygon(footprint, 1.)
                or not obstacles.clear_polygon(footprint, 1.)):
            continue
        probes = np.vstack((footprint, point))
        lat, lon, _ = frame.enu_to_geodetic(*probes.T, np.zeros(len(probes)))
        if any(code != 'FR' for code in countries_at(np.column_stack((lat, lon)))):
            continue
        z = areaprops._z(frame, elev, *probes.T)
        if not np.isfinite(z).all() or np.ptp(z) > .28:
            continue
        yaw = math.degrees(math.atan2(axis[1], axis[0])) % 360.
        row = [group, round(x, 2), round(y, 2), round(float(z.min()), 2), round(yaw, 1) % 360., 1., height, .10]
        if clearance is not None and not clearance.clear(row):
            continue
        result.append(row)
        if len(result) >= TILE_LIMIT:
            break
    return result

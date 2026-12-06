"""Seat freestanding post boxes on the surfaces drawn beneath their feet."""

import copy
import math

import numpy as np


GROUPS = frozenset(('postbox_us', 'postbox_eu', 'fr_postbox'))
BASE_HALF = np.array([.21, .18])   # plinth of the French asset and footing allowance for stock boxes
BODY_HALF = np.array([.36, .29])  # full cabinet overhang, including the crown
PROBES = np.array([(x, y) for x in (-1., 0., 1.) for y in (-1., 0., 1.)])
CORNERS = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
MAX_SLAB_LIFT_M = .45          # ignore a walk on an unrelated upper storey
MAX_BASE_SPAN_M = .20          # discard a site that would bury much of the plinth


def _walk_bounds(walk, default_width):
    if 'disc' in walk:         # planting islands are scenery, not walking slabs
        return None
    if 'town' in walk:
        xy = np.asarray(walk['town']['pts'])[:, :2]
        pad = 0.
    elif 'corner' in walk:
        xy = np.vstack((walk['corner']['arc'], walk['corner']['outer']))[:, :2]
        pad = .25
    else:
        xy = np.asarray(walk['pts'])[:, :2]
        width = walk.get('w', default_width)
        pad = 2 * max(width, max((w for _, w in walk.get('front_widths', ())), default=0.)) + .25
    return (xy.min(0) - pad, xy.max(0) + pad) if len(xy) else None


def _slab_heights(probes, ground, builder):
    """Sample the same triangles as the visible slab, including corner and ramp profiles."""
    vertices, faces, _, _ = builder.arrays()
    triangles = np.asarray(vertices, np.float64)[faces] + builder.origin
    low, high = triangles.min(1), triangles.max(1)
    a = triangles[:, 1, :2] - triangles[:, 0, :2]
    b = triangles[:, 2, :2] - triangles[:, 0, :2]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    result = ground.copy()
    for j, (x, y) in enumerate(probes):
        hit = ((low[:, 0] <= x) & (high[:, 0] >= x) & (low[:, 1] <= y) & (high[:, 1] >= y)
               & (np.abs(det) > 1e-9))
        delta = [x, y] - triangles[hit, 0, :2]
        u = (delta[:, 0] * b[hit, 1] - delta[:, 1] * b[hit, 0]) / det[hit]
        v = (a[hit, 0] * delta[:, 1] - a[hit, 1] * delta[:, 0]) / det[hit]
        weights = np.column_stack((1 - u - v, u, v))
        height = np.sum(weights * triangles[hit, :, 2], axis=1)
        valid = height[(weights >= -1e-6).all(1) & (height <= ground[j] + MAX_SLAB_LIFT_M)]
        if len(valid):
            result[j] = max(result[j], valid.max())
    return result


def ground_rows(rows, walks, ground, *, pavement=None, drape=None):
    """Ground mailbox rows once their draped walks and the finished pavement are known.

    ground(x, y) samples the same terrain lattice as the walk mesh. The optional
    drape(walks) first puts raw geotile walk records on that lattice in place.
    Pass no walks when sidewalks are disabled.
    """
    if not rows or not any(row[0] in GROUPS for row in rows):
        return rows

    import roads
    import sidewalks

    width = roads.SIDEWALK['w']
    candidates = [(walk, bounds) for walk in walks or ()
                  if (bounds := _walk_bounds(walk, width)) is not None]
    result = []
    for row in rows:
        if row[0] not in GROUPS:
            result.append(row)
            continue
        point = np.asarray(row[1:3], np.float64)
        size = np.clip(row[6] / (1.56 if row[0] == 'postbox_us' else 1.60), .3, 2.5)
        angle = math.radians(row[4])
        c, s = math.cos(angle), math.sin(angle)
        axes = np.array([[c, s], [-s, c]])
        footprint = (size * BODY_HALF * CORNERS) @ axes + point
        if pavement is not None and not pavement.clear_polygon(footprint, .05):
            continue
        probes = (size * BASE_HALF * PROBES) @ axes + point
        z = np.asarray(ground(*probes.T), np.float64)
        if not np.isfinite(z).all():
            continue
        low, high = probes.min(0), probes.max(0)
        local = [walk for walk, (lo, hi) in candidates if (lo <= high).all() and (hi >= low).all()]
        if local:
            if drape is not None:
                local = copy.deepcopy(local)
                drape(local)
            builder = sidewalks.Builder((*point, 0.), ground=ground)
            for walk in local:
                builder.add_walk(walk, width)
            if not builder.empty():
                z = _slab_heights(probes, z, builder)
        if np.ptp(z) > MAX_BASE_SPAN_M:
            continue
        fixed = list(row)
        fixed[3] = round(float(z.min()), 2)
        result.append(fixed)
    return result

"""Find the terrain or sidewalk that supports a ground-mounted prop."""

import numpy as np


MAX_SLAB_LIFT_M = .45          # ignore an unrelated overpass or upper storey


def walk_bounds(walk, default_width):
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


def slab_heights(probes, ground, builder):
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


def heights(points, fallback, ground, walks=()):
    """Sample the visible support at the same centimetre coordinates as the prop rows."""
    if ground is None or not len(points):
        return np.asarray(fallback, dtype=float)
    xy = np.round(np.asarray(points, dtype=float), 2)
    z = np.broadcast_to(np.asarray(ground(*xy.T), dtype=float), (len(xy),)).copy()
    valid = np.isfinite(z)
    if walks and valid.any():
        import sidewalks

        terrain = z.copy()
        for walk in walks:
            if 'pts' in walk and 'caps' not in walk:
                continue
            bounds = walk_bounds(walk, 2.5)
            if bounds is None:
                continue
            lo, hi = bounds
            hits = np.flatnonzero(valid & ((lo <= xy) & (xy <= hi)).all(axis=1))
            if not len(hits):
                continue
            builder = sidewalks.Builder((xy[hits[0], 0], xy[hits[0], 1], 0.), ground=ground)
            builder.add_walk(walk, 2.5)
            if not builder.empty():
                z[hits] = np.maximum(z[hits], slab_heights(xy[hits], terrain[hits], builder))
    return np.where(valid, z, fallback)


def seat(rows, ground, walks=()):
    """Update the base of rows whose producer declares them ground-mounted."""
    if ground is not None and rows:
        zs = heights([r[1:3] for r in rows], [r[3] for r in rows], ground, walks)
        for row, z in zip(rows, zs):
            row[3] = round(float(z), 2)

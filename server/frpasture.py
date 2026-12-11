"""Small herds of static cow sprites on suitable mapped French pasture."""

import math

import numpy as np

import dmath
import dnp
import frcrops


GROUP = 'fr_cow'
HEIGHT = 1.43
CACHE_KEY = '-fr-pasture1'
CELL_MAX = 24
MIN_AREA_M2 = 3000.
EDGE_M = 4.
FIRST = np.zeros(1, np.uint64)

relevant = frcrops.relevant


def _herd(frame_ring, holes, key, sec):
    """Pick a field-wide herd location independently of the requesting cell."""
    from polygon import Path
    import vegetation as v

    bounds_min, bounds_max = frame_ring.min(axis=0), frame_ring.max(axis=0)
    if np.any(bounds_max-bounds_min < 22.*sec):
        return None
    plot = Path(frame_ring)
    voids = [Path(np.column_stack(v._to3857(r[:, 0], r[:, 1])))
             for ring in holes if len(r := np.asarray(ring)) >= 3]
    indexes = np.arange(24, dtype=np.uint64)
    candidates = bounds_min + (bounds_max-bounds_min) * np.column_stack(
        (v._hash01(key, indexes, 101), v._hash01(key, indexes, 102)))
    clear = np.ones(len(candidates), bool)
    for dx, dy in ((-14., -14.), (-14., 14.), (14., -14.), (14., 14.), (0., 0.)):
        points = candidates + np.array([dx, dy])*sec
        clear &= plot.contains_points(points)
        for void in voids:
            clear &= ~void.contains_points(points)
    chosen = np.flatnonzero(clear)
    if not len(chosen):
        return None
    centre = candidates[chosen[0]]
    # These offsets leave room between silhouettes. Rotate the herd and jitter
    # individual cattle without introducing streaming-time movement.
    offsets = np.array([[-8., 3.], [2., 6.], [8., -3.], [-1., -5.], [-7., -7.], [7., 8.]])
    theta = float(v._hash01(key, FIRST, 103)[0])*math.tau
    c, s = dmath.cos(theta), dmath.sin(theta)
    offsets += 2.*np.column_stack((v._hash01(key, indexes[:6], 104), v._hash01(key, indexes[:6], 105)))-1.
    count = 3 + int(4.*float(v._hash01(key, FIRST, 106)[0]))
    cattle = centre + dnp.matmul(offsets[:count], np.array([[c, s], [-s, c]]))*sec
    clear = np.ones(count, bool)
    for dx, dy in ((-EDGE_M, -EDGE_M), (-EDGE_M, EDGE_M), (EDGE_M, -EDGE_M), (EDGE_M, EDGE_M)):
        points = cattle + np.array([dx, dy])*sec
        clear &= plot.contains_points(points)
        for void in voids:
            clear &= ~void.contains_points(points)
    return centre, cattle[clear], indexes[:count][clear]


def items(fields, chm, blocked, canopy, cover, bounds, existing, *, group, skip=frozenset()):
    import countrybounds
    import vegetation as v

    if not relevant(bounds) or fields is None or not len(fields) or cover is None:
        return v._empty()
    classes = fields.attrs.get('class')
    if classes is None or not np.isin(classes, ('pasture', 'meadow')).any():
        return v._empty()
    w, s, e, n = bounds
    x0, y0 = v._to3857(w, s)
    x1, y1 = v._to3857(e, n)
    law = countrybounds.bundled()
    props = np.column_stack(v._to3857(existing.lon, existing.lat))
    plants = []
    total = 0
    for kind in ('pasture', 'meadow'):
        for fid, ring, holes, area in v._field_rings(fields, kind, MIN_AREA_M2):
            if str(fid) in skip:
                continue
            mean = ring.mean(axis=0)
            lon, lat = map(float, v._to4326(*mean))
            sec = 1./max(.25, dmath.cos(math.radians(lat)))
            key = np.array([v._fid_key(fid)], np.uint64)
            if area < MIN_AREA_M2*sec*sec or law.at(lat, lon) != 'FR':
                continue
            if kind == 'meadow' and v._hash01(key, FIRST, 107)[0] >= .50:
                continue
            herd = _herd(ring, holes, key, sec)
            if herd is None:
                continue
            centre, cattle, seeds = herd
            # The centre owns the herd. A small apron keeps every sprite in
            # that cell and prevents a second herd when a field crosses a seam.
            margin = 16.*sec
            if not (x0+margin <= centre[0] < x1-margin and y0+margin < centre[1] <= y1-margin):
                continue
            if len(cattle) < 2:
                continue
            probes = np.array([(0., 0.), (-2., 0.), (2., 0.), (0., -2.), (0., 2.)])*sec
            samples = cattle[:, None, :]+probes
            col = np.floor((samples[..., 0]-chm.x0)/chm.dx).astype(np.int64)
            row = np.floor((chm.y0-samples[..., 1])/chm.dy).astype(np.int64)
            inside = (row >= 0) & (row < blocked.shape[0]) & (col >= 0) & (col < blocked.shape[1])
            open_ground = np.zeros_like(inside)
            r, c = row[inside], col[inside]
            open_ground[inside] = ~blocked[r, c] & (canopy[r, c] < 1.2)
            lo, la = v._to4326(samples[..., 0].ravel(), samples[..., 1].ravel())
            grass = np.asarray(cover.sample(lo, la)).reshape(inside.shape) == v.WC['grass']
            safe = (open_ground & grass).all(axis=1)
            for i in np.flatnonzero(safe):
                shift = props-cattle[i]
                if np.any(np.sum(shift*shift, axis=1) < 16.*sec*sec):
                    safe[i] = False
            cattle, seeds = cattle[safe][:CELL_MAX-total], seeds[safe][:CELL_MAX-total]
            if len(cattle) < 2:
                continue
            count = len(cattle)
            lo, la = v._to4326(cattle[:, 0], cattle[:, 1])
            yaw = (v._hash01(key, seeds, 108)*360.).astype(np.float32)
            scale = (.86 + .21*v._hash01(key, seeds, 109)).astype(np.float32)
            plants.append(v.Items(lo, la, np.full(count, HEIGHT, np.float32), np.ones(count, np.float32),
                                  np.full(count, v.KIND_BUSH, np.uint8), np.full(count, group, np.uint8),
                                  np.full(count, .12, np.float32), yaw, scale))
            total += count
            if total >= CELL_MAX-1:
                return v._concat_all(plants)
    return v._concat_all(plants) if plants else v._empty()

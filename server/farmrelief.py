"""Shallow field ridges on the existing terrain lattice."""
import hashlib
import math

import numpy as np

import dmath
import dnp
import farmmask
import fast


RIDGE_HEIGHT_M = .17
AMPLITUDE_M = .21     # maximum displacement, at the bottom of a groove
PITCH_MIN_M = 7.4
PITCH_SPREAD_M = 1.2
FADE_M = 8.
_HALF_RELIEF_M = (RIDGE_HEIGHT_M + AMPLITUDE_M) * .5
_PROFILE_BIAS_M = (RIDGE_HEIGHT_M - AMPLITUDE_M) * .5
FARMLAND = frozenset(("farmland",))
PROTECTED = farmmask.SETTLEMENT_CLASSES | {"lake", "pond", "reservoir", "river", "water", "wetland"}
UNSUITABLE_COVER = (10, 50, 70, 80, 90, 95)  # tree cover, built-up, snow, water and wetlands
_UNSUITABLE = np.isin(np.arange(256, dtype=np.uint8), UNSUITABLE_COVER)


def _grid(frame, lat, lon, origin, square):
    if origin is not None and square is not None:
        return float(origin[0]), float(origin[1]), float(square)
    x, y, _ = frame.geodetic_to_enu(lat[0, 0], lon[0, 0], 0.)
    if square is None:
        # Normal inputs are integer-metre ENU lattices. Their lat/lon are sampled at ENU up = 0.
        if lat.shape[1] > 1:
            other, _, _ = frame.geodetic_to_enu(lat[0, -1], lon[0, -1], 0.)
            square = round((other - x) / (lat.shape[1] - 1))
        else:
            _, other, _ = frame.geodetic_to_enu(lat[-1, 0], lon[-1, 0], 0.)
            square = round((other - y) / max(1, lat.shape[0] - 1))
        if square <= 0:
            raise ValueError("farm relief requires a south-to-north metre lattice")
    if origin is None:
        origin = round(x / square) * square, round(y / square) * square
    return float(origin[0]), float(origin[1]), float(square)


def _tiles(frame, land, x0, y0, square, shape, include_coarse):
    """Rasterize field identifiers, retaining real holes and letting developed land take priority."""
    h, w = shape
    candidates = []
    for feats, i, part in farmmask.parts(land, FARMLAND):
        coarse = farmmask.coarse(feats, i)
        if include_coarse or not coarse:
            fid = str(feats.ids[i])
            clipped = feats.clipped is not None and feats.clipped[i]
            candidates.append((coarse, fid, bool(clipped), part))
    if not candidates:
        return None, None, None

    rings, ends, polygons, values = [], [0], [0], []
    fields = {}
    styles = [(0., 0., 0., False)]
    lower, upper = np.array((w, h)), np.zeros(2, np.intp)

    def to_xy(ring):
        ring = np.asarray(ring, np.float64)
        x, y, _ = frame.geodetic_to_enu(ring[:, 1], ring[:, 0], 0.)
        # Binary sub-millimetre snapping makes rebased raster edges agree on exact sample coordinates.
        return np.rint(np.column_stack((x, y)) * 1024.) / 1024.

    def append(part, ring, value):
        if not len(ring):
            return
        converted = [ring, *(to_xy(hole) for hole in part[1:] if len(hole) >= 3)]
        for xy in converted:
            rings.append((xy - (x0, y0)) / square + .5)
            ends.append(ends[-1] + len(xy))
        polygons.append(len(rings))
        values.append(value)

    def intersects(ring):
        xmin, ymin = ring.min(axis=0)
        xmax, ymax = ring.max(axis=0)
        return xmax >= x0 and ymax >= y0 and xmin <= x0 + (w-1)*square and ymin <= y0 + (h-1)*square

    # A precise field takes precedence over a coarse regional outline. The feature id orders shared overlaps.
    for coarse, fid, clipped, part in sorted(candidates, key=lambda f: (not f[0], f[1])):
        ring = to_xy(part[0])
        if not intersects(ring):
            continue
        lower = np.minimum(lower, np.floor((ring.min(axis=0)-(x0, y0))/square).astype(np.intp))
        upper = np.maximum(upper, np.ceil((ring.max(axis=0)-(x0, y0))/square).astype(np.intp)+1)
        key = coarse, fid
        value = fields.get(key)
        if value is None:
            seed = int.from_bytes(hashlib.blake2b(fid.encode(), digest_size=8).digest(), "little")
            phase = seed / 2.**64
            if clipped or coarse:
                # A tile-cut exterior is artificial. Fragments of the same source agree across the cut.
                angle = phase * math.pi
                ax, ay = dmath.cos(angle), dmath.sin(angle)
            else:
                ax, ay = fast._ef.edge_axis(np.ascontiguousarray(ring), 8.)
            value = fields[key] = len(styles)
            styles.append((ax, ay, phase, coarse))
        append(part, ring, value)
    if not values:
        return None, None, None
    for _, _, part in farmmask.parts(land, PROTECTED):
        ring = to_xy(part[0])
        if intersects(ring):
            append(part, ring, 0)

    c0, r0 = np.maximum(lower, 0)
    c1, r1 = np.minimum(upper, (w, h))
    labels = np.zeros((r1-r0, c1-c0), np.uint32)
    xy = np.concatenate(rings) - (c0, r0)
    fast._ef.gg_fill_polys(labels, xy, np.asarray(ends, np.int64),
                         np.asarray(polygons, np.int64), np.asarray(values, np.uint32))
    return labels, np.asarray(styles, np.float64), (slice(r0, r1), slice(c0, c1))


def _headland(labels, levels):
    """Distance in lattice steps to a crop edge or protected sample, limited to the short headland."""
    weights = np.zeros(labels.shape, np.uint8)
    active = labels != 0
    same_x = labels[:, 1:] == labels[:, :-1]
    same_y = labels[1:, :] == labels[:-1, :]
    incoming = np.zeros_like(active)
    for step in range(1, levels+1):
        inside = incoming[1:-1, 1:-1]
        inside[:] = active[1:-1, 1:-1]
        inside &= active[1:-1, :-2] & same_x[1:-1, :-1]
        inside &= active[1:-1, 2:] & same_x[1:-1, 1:]
        inside &= active[:-2, 1:-1] & same_y[:-1, 1:-1]
        inside &= active[2:, 1:-1] & same_y[1:, 1:-1]
        if not inside.any():
            break
        weights[incoming] = step
        incoming, active = active, incoming
        incoming[0] = incoming[-1] = False
        incoming[:, 0] = incoming[:, -1] = False
    return weights


def offset(frame, lat, lon, land, classes=None, blocked=None, *, origin=None, square=None):
    """Field elevations in metres, or None on a block with no safe relief.

    The origin is the ENU location of sample [0,0]. Arrays have south-to-north rows. Shared samples must have
    at least FADE_M metres of halo (in land, land cover and blockers) before callers trim the returned grid.
    """
    if not land or (blocked is not None and blocked.all()):
        return None
    land = tuple(land)
    x0, y0, square = _grid(frame, lat, lon, origin, square)
    labels, styles, region = _tiles(frame, land, x0, y0, square, lat.shape, classes is not None)
    if labels is None:
        return None
    if classes is not None:
        cover = classes[region].astype(np.uint8, copy=False)
        coarse = styles[:, 3].astype(bool)
        excluded = _UNSUITABLE[cover]
        if coarse.any():
            excluded |= (cover != 40) & coarse[labels]
        labels[excluded] = 0
    if blocked is not None:
        labels[blocked[region]] = 0
    if not labels.any():
        return None

    steps = max(1, int(math.ceil(FADE_M/square)))
    weights = _headland(labels, steps)
    if not weights.any():
        return None
    out = np.zeros(lat.shape, np.float32)
    selected = out[region]
    row0, col0 = region[0].start, region[1].start
    for start in range(0, len(selected), 128):
        rows = slice(start, start+128)
        r, c = np.nonzero(weights[rows])
        if not len(r):
            continue
        r += start
        ax, ay, phase, _ = styles[1] if len(styles) == 2 else styles[labels[r, c]].T
        x, y = x0 + square*(c+col0), y0 + square*(r+row0)
        along = x*ax + y*ay
        across = y*ax - x*ay
        bend = .095*dnp.sin(math.tau * (along/72. + phase))
        wave = across/(PITCH_MIN_M + PITCH_SPREAD_M*phase) + phase + bend
        profile = dnp.sin(math.tau * wave)
        # Round the ridge crown and keep a deeper trough with no extra mesh samples.
        profile *= _HALF_RELIEF_M + _PROFILE_BIAS_M * profile
        t = weights[r, c] / steps
        selected[r, c] = t*t*(3. - 2.*t) * profile
    return out

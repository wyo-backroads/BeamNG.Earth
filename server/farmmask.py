"""Mapped crop land and the developed land that takes precedence over it."""
import json

import numpy as np

import fast

CROP_CLASSES = frozenset(("farmland", "plant_nursery", "farm"))
SETTLEMENT_CLASSES = frozenset(("residential", "commercial", "industrial", "retail"))


def parts(features, classes, select=None):
    """Yield polygon rows and their individual parts, with the exterior first and then any holes."""
    for f in features:
        if f is None or not len(f):
            continue
        cls = f.attrs.get("class")
        if cls is None:
            continue
        candidates = np.isin(cls, tuple(classes)) & (np.asarray(f.kind) == 3)
        for i in np.flatnonzero(candidates):
            if select is not None and not select(f, i):
                continue
            for part in f.parts(i):
                if part and len(part[0]) >= 3:
                    yield f, i, part


def bounds(ring):
    return ring[:, 0].min(), ring[:, 1].min(), ring[:, 0].max(), ring[:, 1].max()


def coarse(f, i):
    """CORINE imports describe broad land cover, which contains many actual fields and boundaries."""
    tags = f.attrs.get("tags")
    if tags is None:
        return False
    try:
        data = json.loads(tags[i])
    except (TypeError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    return ("corine land cover" in str(data.get("source", "")).lower()
            or bool(data.get("CLC:id") and data.get("CLC:code")))


def raster(features, to_px, shape, *, extra_crops=()):
    """Rasterize crop (1), additional crop labels, and developed land (2) in priority order."""
    h, w = shape
    rings, ring_ends, poly_ends, labels = [], [0], [0], []
    layers = ((CROP_CLASSES, 1, None), *extra_crops, (SETTLEMENT_CLASSES, 2, None))
    for classes, label, select in layers:
        for _, _, part in parts(features, classes, select):
            p = np.asarray(part[0], np.float64)
            c, r = to_px(p[:, 0], p[:, 1])
            if c.max() < 0 or c.min() >= w or r.max() < 0 or r.min() >= h:
                continue
            # The affine coordinates use integer sample locations. The native raster samples at pixel centers.
            rings.append(np.column_stack((c, r)) + 0.5)
            ring_ends.append(ring_ends[-1] + len(p))
            for hole in part[1:]:
                if len(hole) < 3:
                    continue
                ring = np.asarray(hole, np.float64)
                c, r = to_px(ring[:, 0], ring[:, 1])
                rings.append(np.column_stack((c, r)) + 0.5)
                ring_ends.append(ring_ends[-1] + len(ring))
            poly_ends.append(len(rings))
            labels.append(label)
    if not labels:
        return None
    mask = np.zeros(shape, np.uint32)
    fast._ef.gg_fill_polys(mask, np.concatenate(rings), np.array(ring_ends, np.int64),
                          np.array(poly_ends, np.int64), np.array(labels, np.uint32))
    return mask

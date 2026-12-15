"""Mapped crop land and the developed land that takes precedence over it."""
import hashlib
import json
import math

import numpy as np

import dmath
import fast

CROP_CLASSES = frozenset(("farmland", "plant_nursery", "farm"))
SETTLEMENT_CLASSES = frozenset(("residential", "commercial", "industrial", "retail"))
# More precise open uses inside regional agricultural outlines. They can have
# their own terrain material or a closely draped playing surface.
MANAGED_OPEN = frozenset(("pitch", "track", "playground", "schoolyard", "golf_course",
                          "grass", "meadow", "pasture", "garden", "park"))
# Specialized crops have their own planting, soil and exclusions.
PERENNIALS = frozenset(("orchard", "vineyard"))
NON_ARABLE = MANAGED_OPEN | PERENNIALS
LAVENDER_CLASSES = CROP_CLASSES | {"farmyard", "meadow"}
LAVENDER_NAMES = frozenset(("lavender", "lavandin", "lavande", "lavandula",
                            "lavandula angustifolia", "lavandula x intermedia", "lavandula × intermedia"))
CEREAL_NAMES = frozenset(("barley", "cereal", "cereals", "grain", "oats", "rye", "spelt", "triticale", "wheat"))
SPECIALIZED_SUBTYPES = frozenset(("orchard", "vineyard", "plant_nursery", "market_garden", "pasture", "meadow"))


def crop_tags(feats, i):
    """Decode the mapped attributes the terrain and vegetation crop rules share."""
    data = feats.attrs.get("tags")
    if data is None:
        return {}
    raw = data[i]
    try:
        tags = raw if isinstance(raw, dict) else json.loads(raw)
    except (TypeError, ValueError, UnicodeError):
        return {}
    return tags if isinstance(tags, dict) else {}


def other_cultivation(feats, i, tags):
    subtype = feats.attrs.get("subtype")
    return ((subtype is not None and subtype[i] in SPECIALIZED_SUBTYPES)
            or bool(tags.get("trees") or tags.get("orchard")))


def _crop_tokens(names):
    return {token.strip().lower() for token in str(names).replace(",", ";").split(";") if token.strip()}


def managed_field(feats, i):
    """Specific land use on a generic farmland record also owns the ground."""
    subtype = feats.attrs.get("subtype")
    if subtype is not None and subtype[i] in NON_ARABLE:
        return not lavender(feats, i)
    tags = crop_tags(feats, i)
    return (str(tags.get("landuse")) in NON_ARABLE or str(tags.get("farmland")) in NON_ARABLE
            or any(str(tags.get(k) or "").strip().lower() not in ("", "false", "0", "no", "none")
                   for k in ("orchard", "trees")))


def managed_soil(feats, i):
    # A surveyed arable parcel with vines or trees can still have tilled soil.
    # Leave it in the generic French soil band while excluding cereal, annual
    # planting and furrow relief. A separate orchard polygon owns its cover.
    subtype = feats.attrs.get("subtype")
    return ((subtype is None or subtype[i] not in PERENNIALS) and managed_field(feats, i))


def lavender(feats, i):
    tags = crop_tags(feats, i)
    subtype = feats.attrs.get("subtype")
    if subtype is not None and subtype[i] in ("orchard", "vineyard"):
        return False
    if any(str(tags.get(key, "")).strip().lower() not in ("", "no", "none", "false", "0")
           for key in ("trees", "orchard")):
        return False
    return any(_crop_tokens(tags.get(key, "")) & LAVENDER_NAMES for key in ("crop", "produce"))


def cereal(feats, i):
    tags = crop_tags(feats, i)
    if other_cultivation(feats, i, tags) or _coarse_tags(tags):
        return False
    choices = _crop_tokens(tags.get("crop") or tags.get("produce") or "")
    return bool(choices and choices <= CEREAL_NAMES and
                not (_crop_tokens(tags.get("produce", "")) & LAVENDER_NAMES))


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
    return _coarse_tags(crop_tags(f, i))


def _coarse_tags(data):
    return ("corine land cover" in str(data.get("source", "")).lower()
            or bool(data.get("CLC:id") and data.get("CLC:code")))


def phase(fid):
    seed = int.from_bytes(hashlib.blake2b(str(fid).encode(), digest_size=8).digest(), "little")
    return seed / 2.**64


def clipped_axis(phase, regional):
    """A shared bearing for all parts, independent of the direction of any artificial cut."""
    if regional:
        return (1., 0.) if phase < .5 else (0., 1.)
    angle = phase * math.pi
    return dmath.cos(angle), dmath.sin(angle)


def raster(features, to_px, shape, *, extra_crops=(), parcels_only=False):
    """Rasterize crop (1), additional crop labels, and developed land (2) in priority order."""
    h, w = shape
    rings, ring_ends, poly_ends, labels = [], [0], [0], []
    select_crop = (lambda f, i: not coarse(f, i)) if parcels_only else None
    exclusions = ((NON_ARABLE, 5, lambda f, i: not lavender(f, i)),
                  (CROP_CLASSES, 5, managed_soil)) if parcels_only else ()
    layers = ((CROP_CLASSES, 1, select_crop), *extra_crops, *exclusions, (SETTLEMENT_CLASSES, 2, None))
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

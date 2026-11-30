"""Deterministic crop stands for open French farmland with no mapped crop identity."""
import json
import math

import numpy as np

import dmath
import dnp
import franceroads


GROUPS = ('fr_crop_cereal', 'fr_crop_maize', 'fr_crop_sunflower')
HEIGHTS = (.9, 1.7, 1.3)
CACHE_KEY = '-fr-crops1'
ALONG_M = 17.8
ACROSS_M = 10.65
HALF_ALONG_M = 8.3
HALF_ACROSS_M = 5.1
CELL_MAX = 840
REGION_BOX = (-5.6, 41., 10., 51.5)


def enabled():
    return franceroads.ON


def relevant(bounds):
    if not enabled():
        return False
    w, s, e, n = bounds
    x0, y0, x1, y1 = REGION_BOX
    return w <= x1 and e >= x0 and s <= y1 and n >= y0


def _tagged(raw):
    try:
        tags = json.loads(str(raw))
    except ValueError:
        return False
    return isinstance(tags, dict) and any(tags.get(key) for key in ('crop', 'produce', 'trees', 'orchard'))


def _kind(lon, lat, value):
    if lat >= 48.7:
        cereal, maize = .81, .17
    elif lat >= 45.2 and lon < 2.:
        cereal, maize = .45, .51
    elif lat < 46.4:
        cereal, maize = .44, .29
    else:
        cereal, maize = .68, .24
    return 0 if value < cereal else 1 if value < cereal+maize else 2


def _clear(rect, chm, mask):
    x0, y0, x1, y1 = rect
    a = int(math.floor((x0-chm.x0)/chm.dx))
    b = 1+int(math.ceil((x1-chm.x0)/chm.dx))
    i = int(math.floor((chm.y0-y1)/chm.dy))
    j = 1+int(math.ceil((chm.y0-y0)/chm.dy))
    return 0 <= a < b <= mask.shape[1] and 0 <= i < j <= mask.shape[0] and not mask[i:j, a:b].any()


def _block_props(mask, chm, existing):
    import vegetation as v

    x, y = v._to3857(existing.lon, existing.lat)
    for px, py in zip(x, y):
        c = int(math.floor((px-chm.x0)/chm.dx))
        r = int(math.floor((chm.y0-py)/chm.dy))
        a, b = max(0, r-2), min(mask.shape[0], r+3)
        p, q = max(0, c-2), min(mask.shape[1], c+3)
        if a < b and p < q:
            mask[a:b, p:q] = True


def items(feats, chm, blocked, canopy, bounds, existing, *, groups):
    """Crop placements plus generic farmland IDs whose synthetic shrub filler can be skipped."""
    import countrybounds
    from polygon import Path
    import vegetation as v

    if not relevant(bounds) or feats is None or not len(feats):
        return v._empty(), frozenset()
    attrs = feats.attrs
    cls = attrs.get('class')
    if cls is None:
        return v._empty(), frozenset()
    farm = (feats.kind == 3) & (cls == 'farmland')
    if not farm.any():
        return v._empty(), frozenset()
    tagged = attrs.get('tags')
    subtype = attrs.get('subtype')
    known = np.zeros(len(feats), bool)
    for i in np.flatnonzero(farm):
        known[i] = ((tagged is not None and _tagged(tagged[i])) or
                    (subtype is not None and subtype[i] in ('orchard', 'vineyard', 'plant_nursery', 'market_garden')))
    if not (farm & ~known).any():
        return v._empty(), frozenset()
    mask = blocked | (canopy >= 1.2)
    if known.any():
        v._mask_polys(feats, mask, chm, 0., select=known)
    _block_props(mask, chm, existing)
    laws = countrybounds.bundled()
    w, s, e, n = bounds
    x0, y0 = v._to3857(w, s)
    x1, y1 = v._to3857(e, n)
    removed, batches = set(), []
    ids = {str(feats.ids[i]) for i in np.flatnonzero(farm & ~known)}
    for fid, ring, holes, _ in v._field_rings(feats, 'farmland', 4300.):
        if str(fid) not in ids:
            continue
        centre = ring.mean(axis=0)
        lon, lat = map(float, v._to4326(centre[0], centre[1]))
        if laws.at(lat, lon) != 'FR':
            continue
        sec = 1./max(.25, dmath.cos(math.radians(lat)))
        axis = v._orchard_axis(ring)
        turn = np.array([-axis[1], axis[0]])
        key = np.uint64(v._fid_key(fid))
        seeds = v._hash01(np.repeat(key, 3), np.arange(3, dtype=np.uint64), 63)
        along, across = ALONG_M*sec, ACROSS_M*sec
        points = v._lattice(ring, holes, axis, along, across, along*seeds[0], across*seeds[1], max_steps=350)
        if points is None or not len(points):
            continue
        own = ((points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] <= y1))
        points = points[own]
        if not len(points):
            continue
        a, b = HALF_ALONG_M*sec*axis, HALF_ACROSS_M*sec*turn
        path = Path(ring)
        excluded = [Path(np.column_stack(v._to3857(h[:, 0], h[:, 1]))) for h in map(np.asarray, holes) if len(h) >= 3]
        clear = np.ones(len(points), bool)
        for u, t in ((-1, -1), (-1, 1), (1, -1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)):
            p = points+u*a+t*b
            clear &= path.contains_points(p)
            for hole in excluded:
                clear &= ~hole.contains_points(p)
        points = points[clear]
        pad = abs(a)+abs(b)+.35*sec
        clear = [_clear((*(pt-pad), *(pt+pad)), chm, mask) for pt in points]
        points = points[clear]
        if not len(points):
            continue
        kind = _kind(lon, lat, seeds[2])
        bearing = math.degrees(dmath.atan2(float(axis[1]), float(axis[0])))
        xy = np.floor(points).astype(np.int64).astype(np.uint64)
        rank = .24*v._hash01(xy[:, 0]^key, xy[:, 1], 64)
        count = len(points)
        lo, la = v._to4326(points[:, 0], points[:, 1])
        batches.append(v.Items(lo, la, np.full(count, HEIGHTS[kind], np.float32), np.full(count, 1., np.float32),
                               np.full(count, v.KIND_BUSH, np.uint8), np.full(count, groups[kind], np.uint8),
                               rank.astype(np.float32), np.full(count, bearing, np.float32), np.ones(count, np.float32)))
        removed.add(str(fid))
    if not batches:
        return v._empty(), frozenset()
    plants = v._concat_all(batches)
    if len(plants) > CELL_MAX:
        keep = np.sort(np.argsort(plants.rank, kind='stable')[:CELL_MAX])
        plants = plants.take(keep)
    return plants, frozenset(removed)

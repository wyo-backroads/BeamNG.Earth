"""Deterministic crop stands for open French farmland with no mapped crop identity."""
import json
import math

import numpy as np

import dmath
import dnp
import franceroads


GROUPS = ('fr_crop_cereal', 'fr_crop_maize', 'fr_crop_sunflower')
HEIGHTS = (.9, 1.7, 1.3)
CACHE_KEY = '-fr-crops3'
ALONG_M = 35.0
ACROSS_M = 20.0
HALF_ALONG_M = 17.4
HALF_ACROSS_M = 9.8
FRINGE_SCALE = .62
# Forest items scale from the transmitted height, rounded to a decimetre.
FRINGE_HEIGHTS = tuple(round(height*FRINGE_SCALE, 1) for height in HEIGHTS)
CELL_MAX = 840
REGION_BOX = (-5.6, 41., 10., 51.5)
FIELD_COLOURS = np.array([(161, 130, 65), (91, 120, 60), (113, 129, 64)], dtype=np.uint16)
_VALUES = np.arange(256, dtype=np.uint16)
_TINTS = np.empty((len(FIELD_COLOURS)+1, 3, 256), dtype=np.uint8)
_TINTS[0] = _VALUES
_TINTS[1:] = (3*_VALUES + FIELD_COLOURS[:, :, None]) // 4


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


def open_fields(feats):
    """Generic farmland, and mapped horticulture/crops to leave to their existing treatment."""
    attrs = feats.attrs
    cls = attrs.get('class')
    farm = (feats.kind == 3) & (cls == 'farmland')
    tagged, subtype = attrs.get('tags'), attrs.get('subtype')
    known = (feats.kind == 3) & np.isin(cls, ('pasture', 'meadow'))
    for i in np.flatnonzero(farm):
        known[i] = ((tagged is not None and _tagged(tagged[i])) or
                    (subtype is not None and subtype[i] in ('orchard', 'vineyard', 'plant_nursery', 'market_garden')))
    return farm & ~known, known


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


def _field_choice(fid, ring, laws):
    import vegetation as v

    lon, lat = map(float, v._to4326(*ring.mean(axis=0)))
    if laws.at(lat, lon) != 'FR':
        return None
    key = np.uint64(v._fid_key(fid))
    seeds = v._hash01(np.repeat(key, 3), np.arange(3, dtype=np.uint64), 63)
    return _kind(lon, lat, seeds[2]), lat, key, seeds


def ground_colour(feats, row, laws):
    """One-based crop palette entry, zero for land outside France or without a usable field."""
    import vegetation as v

    parts = feats.parts(row)
    if not parts or not parts[0] or len(parts[0][0]) < 3:
        return 0
    ring = np.asarray(parts[0][0], np.float64)
    if len(ring) >= 2 and np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]
    ring = np.column_stack(v._to3857(ring[:, 0], ring[:, 1]))
    choice = _field_choice(feats.ids[row], ring, laws)
    return 1 + choice[0] if choice is not None else 0


def tint_ground(rgb, kinds, polygons, styles, crop_class):
    """Preserve source detail under the selected crop tint, blending in bounded row chunks."""
    palette = np.asarray([0, *styles], dtype=np.uint8)
    if not palette.any():
        return rgb
    out = rgb.copy()
    for start in range(0, rgb.shape[0], 128):
        rows = slice(start, start+128)
        style = palette[polygons[rows]]
        style[kinds[rows] != crop_class] = 0
        if not style.any():
            continue
        for channel in range(3):
            texels = out[rows, :, channel]
            texels[:] = _TINTS[style, channel, texels]
    return out


def _clear(points, axis, turn, half_along, half_across, chm, mask):
    """Test oriented bounds against raster pixels in bounded batches."""
    pixel = np.array([chm.dx, chm.dy])
    offsets = (abs(axis)*half_along + abs(turn)*half_across)/pixel
    uv = (points-np.array([chm.x0, chm.y0]))/np.array([chm.dx, -chm.dy])
    lo = np.floor(uv-offsets).astype(np.intp)
    hi = np.ceil(uv+offsets).astype(np.intp)
    limits = np.array(mask.shape[::-1])
    clear = ((lo >= 0) & (hi <= limits)).all(axis=1)
    valid = np.flatnonzero(clear)
    if not len(valid):
        return clear
    centre = np.floor(uv[valid]).astype(np.intp)
    clear[valid] = ~mask[centre[:, 1], centre[:, 0]]
    valid = valid[clear[valid]]
    if not len(valid):
        return clear
    side_a = .5*(chm.dx*abs(axis[0])+chm.dy*abs(axis[1]))
    side_b = .5*(chm.dx*abs(turn[0])+chm.dy*abs(turn[1]))
    width, height = (hi[valid]-lo[valid]).max(axis=0)
    # Windows differ by a pixel as the same-sized footprint moves over the
    # raster. Shorter rows/columns are masked without exceeding array bounds.
    for start in range(0, len(valid), 96):
        take = valid[start:start+96]
        columns = lo[take, 0, None]+np.arange(width)
        rows = lo[take, 1, None]+np.arange(height)
        flags = mask[np.minimum(rows, limits[1]-1)[:, :, None], np.minimum(columns, limits[0]-1)[:, None, :]]
        flags &= (rows < hi[take, 1, None])[:, :, None] & (columns < hi[take, 0, None])[:, None, :]
        p, r, c = np.nonzero(flags)
        dx = (columns[p, c]+.5-uv[take[p], 0])*chm.dx
        dy = (uv[take[p], 1]-rows[p, r]-.5)*chm.dy
        along = abs(dx*axis[0]+dy*axis[1])
        across = abs(dx*turn[0]+dy*turn[1])
        inside = (along <= half_along+side_a) & (across <= half_across+side_b)
        clear[take[p[inside]]] = False
    return clear


def _staggered(ring, holes, axis, along, across, seeds):
    import vegetation as v

    # Alternate swaths start half a stand farther along the growing direction.
    # Absolute field phases keep adjoining vegetation cells in the same pattern.
    parts = [v._lattice(ring, holes, axis, along, 2.*across, along*(seeds[0]+.5*i),
                       across*(seeds[1]+i), max_steps=350) for i in (0, 1)]
    return np.concatenate(parts) if all(part is not None for part in parts) else None


def _plantable(points, path, holes, axis, turn, sec, scale, chm, mask):
    half_along, half_across = HALF_ALONG_M*sec*scale, HALF_ACROSS_M*sec*scale
    a, b = axis*half_along, turn*half_across
    footprint = np.array((-a-b, -a+b, a-b, a+b, -b, b, -a, a))
    probes = (points[:, None, :]+footprint[None]).reshape(-1, 2)
    keep = path.contains_points(probes).reshape(-1, len(footprint)).all(axis=1)
    for hole in holes:
        keep &= ~hole.contains_points(probes).reshape(-1, len(footprint)).any(axis=1)
    margin = .35*sec
    keep[keep] = _clear(points[keep], axis, turn, half_along+margin, half_across+margin, chm, mask)
    return keep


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


def _budget(batches):
    """Share the object cap by field and retain long continuous swaths."""
    counts = np.array([len(batch[0]) for batch in batches], dtype=np.int64)
    total = int(counts.sum())
    if total <= CELL_MAX:
        return batches
    shares, remainder = np.divmod(counts * CELL_MAX, total)
    shares[np.argsort(-remainder, kind='stable')[:CELL_MAX - int(shares.sum())]] += 1
    kept = []
    for (points, fid, key, axis, kind, scales), count in zip(batches, shares):
        if not count:
            continue
        dx, dy = (points-points.mean(axis=0)).T
        along = abs(dx*axis[0]+dy*axis[1])
        across = abs(-dx*axis[1]+dy*axis[0])
        indices = np.sort(np.lexsort((along, np.round(across, 5), -scales))[:count])
        kept.append((points[indices], fid, key, axis, kind, scales[indices]))
    return kept


def items(feats, chm, blocked, canopy, bounds, existing, *, groups, harvested=()):
    """Crop placements plus generic farmland IDs whose synthetic shrub filler can be skipped."""
    import countrybounds
    from polygon import Path
    import vegetation as v

    if not relevant(bounds) or feats is None or not len(feats):
        return v._empty(), frozenset()
    generic, known = open_fields(feats)
    if harvested:
        harvested_rows = np.isin(feats.ids.astype(str), tuple(harvested))
        generic &= ~harvested_rows
        known |= harvested_rows
    if not generic.any():
        return v._empty(), frozenset()
    mask = blocked | (canopy >= 1.2)
    if known.any():
        v._mask_polys(feats, mask, chm, 0., select=known)
    _block_props(mask, chm, existing)
    laws = countrybounds.bundled()
    w, s, e, n = bounds
    x0, y0 = v._to3857(w, s)
    x1, y1 = v._to3857(e, n)
    fields = []
    ids = {str(feats.ids[i]) for i in np.flatnonzero(generic)}
    for fid, ring, holes, _ in v._field_rings(feats, 'farmland', 4300.):
        if str(fid) not in ids:
            continue
        choice = _field_choice(fid, ring, laws)
        if choice is None:
            continue
        kind, lat, key, seeds = choice
        sec = 1./max(.25, dmath.cos(math.radians(lat)))
        axis = v._orchard_axis(ring)
        turn = np.array([-axis[1], axis[0]])
        along, across = ALONG_M*sec, ACROSS_M*sec
        points = _staggered(ring, holes, axis, along, across, seeds)
        if points is None or not len(points):
            continue
        own = ((points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] <= y1))
        points = points[own]
        if not len(points):
            continue
        path = Path(ring)
        excluded = [Path(np.column_stack(v._to3857(h[:, 0], h[:, 1]))) for h in map(np.asarray, holes) if len(h) >= 3]
        full = _plantable(points, path, excluded, axis, turn, sec, 1., chm, mask)
        fringe = points[~full]
        fringe_scale = FRINGE_HEIGHTS[kind]/HEIGHTS[kind]
        if len(fringe):
            fringe = fringe[_plantable(fringe, path, excluded, axis, turn, sec, fringe_scale, chm, mask)]
        if full.any() or len(fringe):
            patches = np.concatenate((points[full], fringe))
            scales = np.repeat((1., fringe_scale), (int(full.sum()), len(fringe)))
            fields.append((patches, fid, key, axis, kind, scales))
    if not fields:
        return v._empty(), frozenset()
    removed, batches = set(), []
    for points, fid, key, axis, kind, scales in _budget(fields):
        bearing = math.degrees(dmath.atan2(float(axis[1]), float(axis[0])))
        xy = np.floor(points).astype(np.int64).astype(np.uint64)
        rank = .24*v._hash01(xy[:, 0]^key, xy[:, 1], 64)
        count = len(points)
        lo, la = v._to4326(points[:, 0], points[:, 1])
        batches.append(v.Items(lo, la, np.asarray(HEIGHTS[kind]*scales, np.float32), np.full(count, 1., np.float32),
                               np.full(count, v.KIND_BUSH, np.uint8), np.full(count, groups[kind], np.uint8),
                               rank.astype(np.float32), np.full(count, bearing, np.float32), np.ones(count, np.float32)))
        removed.add(str(fid))
    return v._concat_all(batches), frozenset(removed)

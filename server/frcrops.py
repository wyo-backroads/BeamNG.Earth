"""Deterministic crop stands for open French farmland with no mapped crop identity."""
import json
import math

import numpy as np
from PIL import Image, ImageFilter

import dmath
import dnp
import farmmask
import franceroads


GROUPS = ('fr_crop_cereal', 'fr_crop_maize', 'fr_crop_sunflower')
HEIGHTS = (.9, 1.7, 1.3)
CACHE_KEY = '-fr-crops5'
# Overlap the mature rows slightly along their ends. The footprints only
# shrink at field boundaries and around obstacles.
ALONG_M = 33.0
ACROSS_M = 19.3
HALF_ALONG_M = 17.4
HALF_ACROSS_M = 9.8
FRINGE_SCALE = .62
# Forest items scale from the transmitted height, rounded to a decimetre.
FRINGE_HEIGHTS = tuple(round(height*FRINGE_SCALE, 1) for height in HEIGHTS)
CLIPPED_PITCH = 1.49  # a shared Mercator pitch across clipped parts. Scale stands to fit it at different latitudes.
MASK_BLOCK = 16
CELL_MAX = 3200  # near-tile distance and vegetation caps still bound the visible stands
MAX_GRADE = .40  # approximately 22 degrees over any sampled interval of a growing stand
PITCH_SAMPLES = np.linspace(-1., 1., 5)
REGION_BOX = (-5.6, 41., 10., 51.5)
FIELD_COLOURS = np.array([(161, 130, 65), (91, 120, 60), (113, 129, 64)], dtype=np.uint16)
TINT_HEADLAND_M = 5.0
_TINT_PALETTE = [0, 0, 0, *FIELD_COLOURS.ravel().tolist()]
_CROP_COVERAGE = [0] + [255] * 255
_TINT_RAMP = np.clip((np.arange(256, dtype=np.int32)-128) * 255 // 127, 0, 255).tolist()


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


def tint_ground(rgb, kinds, polygons, styles, crop_class, texel):
    """Fade field tint within the crop mask. The ground renderer supplies a halo before trimming."""
    palette = np.asarray([0, *styles], dtype=np.uint8)
    if not palette.any():
        return rgb
    style = palette[polygons]
    style[kinds != crop_class] = 0
    if not style.any():
        return rgb
    coverage = Image.fromarray(style).point(_CROP_COVERAGE)
    faded = coverage.filter(ImageFilter.BoxBlur(TINT_HEADLAND_M / texel)).point(_TINT_RAMP)
    mask = np.array(faded)
    mask[style == 0] = 0
    out = rgb.copy()
    for start in range(0, rgb.shape[0], 128):
        rows = slice(start, start+128)
        if not mask[rows].any():
            continue
        src = Image.fromarray(rgb[rows])
        tint = Image.fromarray(style[rows].copy())
        tint.putpalette(_TINT_PALETTE)
        combined = Image.blend(src, tint.convert('RGB'), .25)
        out[rows] = np.asarray(Image.composite(combined, src, Image.fromarray(mask[rows])))
    return out


def _clear(points, axis, turn, half_along, half_across, chm, mask, *, summary=None):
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
    if summary is not None and len(valid):
        a, b = lo[valid] // MASK_BLOCK, (hi[valid]-1) // MASK_BLOCK
        width, height = (b-a+1).max(axis=0)
        x, y = a[:, 0, None] + np.arange(width), a[:, 1, None] + np.arange(height)
        blocked = summary[np.minimum(y, summary.shape[0]-1)[:, :, None], np.minimum(x, summary.shape[1]-1)[:, None, :]]
        blocked &= (y <= b[:, 1, None])[:, :, None] & (x <= b[:, 0, None])[:, None, :]
        valid = valid[blocked.any(axis=(1, 2))]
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


def _boundary(path, holes, basis, clip):
    """Real ring segments in row coordinates, ignoring exact cuts made at the map-cell boundary."""
    segments = []
    for shape in (path, *holes):
        start, end = shape.vertices, np.roll(shape.vertices, -1, axis=0)
        keep = np.any(start != end, axis=1)
        if clip is not None:
            for i, side in enumerate(clip):
                col = i % 2
                keep &= (abs(start[:, col] - side) > .002) | (abs(end[:, col] - side) > .002)
        segments.append(np.stack((start[keep], end[keep]), axis=1))
    p, q = dnp.matmul(np.concatenate(segments), basis).transpose(1, 0, 2)
    mid = (p + q) * .5
    span = (q - p) * .5
    normal = np.column_stack((-span[:, 1], span[:, 0]))
    return mid, abs(span), normal


def _inside_boundary(points, edges, half_along, half_across):
    """An oriented stand fits iff its centre is inside and no real boundary intersects its footprint."""
    mid, span, normal = edges
    keep = np.ones(len(points), bool)
    for start in range(0, len(points), 48):
        chunk = slice(start, start+48)
        da = points[chunk, 0, None] - mid[:, 0]
        db = points[chunk, 1, None] - mid[:, 1]
        a, b = half_along[chunk], half_across[chunk]
        row, edge = np.nonzero((abs(da) <= a[:, None] + span[:, 0]) & (abs(db) <= b[:, None] + span[:, 1]))
        nx, ny = normal[edge].T
        hits = abs(da[row, edge] * nx + db[row, edge] * ny) <= a[row] * abs(nx) + b[row] * abs(ny)
        keep[start + row[hits]] = False
    return keep


def _crop_land(points, axis, turn, half_along, half_across, cover):
    """Require the independent land-cover raster to corroborate open crop on coarse country-wide polygons."""
    import vegetation as v

    a, b = axis * half_along * .8, turn * half_across * .8
    probe = np.array((np.zeros(2), a, -a, b, -b, a+b, a-b, -a+b, -a-b))
    lon, lat = v._to4326(*(points[:, None, :] + probe).reshape(-1, 2).T)
    lc = cover.sample(lon, lat).reshape(-1, len(probe))
    open_land = (lc == v.WC['crop']) | (lc == v.WC['grass'])
    # A grassy or fallow field may have crop use. Accept its open pixels while
    # the final terrain check keeps the stands off steep or uneven ground.
    protected = (lc == v.WC['built']) | (lc == v.WC['water'])
    return open_land[:, 0] & (np.count_nonzero(open_land, axis=1) >= 5) & ~protected.any(axis=1)


def _plantable(points, path, holes, axis, turn, sec, scale, chm, mask, *, headland=0., edges=None, cover=None,
               summary=None):
    half_along, half_across = HALF_ALONG_M*sec*scale, HALF_ACROSS_M*sec*scale
    basis = np.column_stack((axis, turn))
    edges = _boundary(path, holes, basis, None) if edges is None else edges
    keep = path.contains_points(points)
    for hole in holes:
        keep &= ~hole.contains_points(points)
    extra = np.broadcast_to(headland, len(points))[keep]
    keep[keep] = _inside_boundary(dnp.matmul(points[keep], basis), edges, half_along + extra, half_across + extra)
    if cover is not None:
        keep[keep] = _crop_land(points[keep], axis, turn, half_along, half_across, cover)
    margin = .35*sec
    keep[keep] = _clear(points[keep], axis, turn, half_along+margin, half_across+margin, chm, mask, summary=summary)
    return keep


def _headland(points, axis, turn, sec, seeds):
    """An irregular 1–3 m turn space. Use world coordinates so different cells agree."""
    along = dnp.matmul(points, axis) / (37. * sec) + seeds[0]
    across = dnp.matmul(points, turn) / (29. * sec) + seeds[1]
    return sec * (2. + .59 * dnp.sin(along * math.tau) + .41 * dnp.sin(across * math.tau))


def _stand_heights(height, sec, pitch):
    # Match the shared pitch across clipped cells. The Forest protocol rounds
    # the height to a decimetre. Round down so the small designed overlap stays bounded.
    full = math.floor(10. * height * pitch / sec + 1e-8) / 10.
    return tuple(dict.fromkeys(round(full * scale, 1) for scale in (1., .84, .73, FRINGE_SCALE)))


def fit_ground(frame, east, north, yaw, scale, elev):
    """Return usable footprints, base heights and angles from the same terrain the player sees."""
    yaw = np.radians(yaw)
    co, si = dnp.cos(yaw)[:, None, None], dnp.sin(yaw)[:, None, None]
    half_a, half_b = HALF_ALONG_M * scale, HALF_ACROSS_M * scale
    a = half_a[:, None, None] * PITCH_SAMPLES[None, :, None]
    b = half_b[:, None, None] * PITCH_SAMPLES[None, None, :]
    x = east[:, None, None] + a * co - b * si
    y = north[:, None, None] + a * si + b * co
    lat, lon, _ = frame.enu_to_geodetic(x.ravel(), y.ravel(), 0.)
    _, _, ground = frame.geodetic_to_enu(lat, lon, elev(lat, lon))
    ground = np.asarray(ground, np.float64).reshape(x.shape)
    grade_a = np.diff(ground, axis=1) / (half_a[:, None, None] / 2.)
    grade_b = np.diff(ground, axis=2) / (half_b[:, None, None] / 2.)
    steep = dnp.hypot(np.abs(grade_a).max(axis=(1, 2)), np.abs(grade_b).max(axis=(1, 2))) > MAX_GRADE
    along = (ground[:, -1].mean(axis=1) - ground[:, 0].mean(axis=1)) / (2. * half_a)
    across = (ground[:, :, -1].mean(axis=1) - ground[:, :, 0].mean(axis=1)) / (2. * half_b)
    residual = ground - along[:, None, None] * a - across[:, None, None] * b
    base = np.median(residual, axis=(1, 2))
    # A steep bank at the edge can hide in the average grade. The rigid rows
    # also need to follow a nearly planar patch so the plants stay planted.
    even = np.abs(residual - base[:, None, None]).max(axis=(1, 2)) <= .75 * scale
    angles = np.degrees(dnp.arctan2(np.stack((along, across)), 1.))
    return ~steep & even, base, angles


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


def _mask_summary(mask):
    h, w = mask.shape
    pad_h, pad_w = (-h) % MASK_BLOCK, (-w) % MASK_BLOCK
    if pad_h or pad_w:
        mask = np.pad(mask, ((0, pad_h), (0, pad_w)))
    return mask.reshape((h + pad_h) // MASK_BLOCK, MASK_BLOCK,
                        (w + pad_w) // MASK_BLOCK, MASK_BLOCK).any(axis=1).any(axis=2)


def _proportional(counts, cap):
    shares, remainder = np.divmod(counts * cap, int(counts.sum()))
    shares[np.argsort(-remainder, kind='stable')[:cap - int(shares.sum())]] += 1
    return shares


def _select_swaths(points, axis, scales, count, *, join_edges=False):
    dx, dy = (points-points.mean(axis=0)).T
    along = dx*axis[0]+dy*axis[1]
    across = -dx*axis[1]+dy*axis[0]
    ordered = np.lexsort((abs(along), np.round(abs(across), 5)))
    edge = ordered[scales[ordered] < scales.max()]
    edge = edge[:max(1, count // 5)]
    if len(edge) and join_edges:
        # Attach the full rows to their shorter ends so a capped patch still reads as a connected crop.
        da = (along[ordered, None] - along[edge]) / ALONG_M
        db = (across[ordered, None] - across[edge]) / ACROSS_M
        ordered = ordered[np.argsort((da * da + db * db).min(axis=1), kind='stable')]
    remaining = np.ones(len(points), bool)
    remaining[edge] = False
    return np.concatenate((edge, ordered[remaining[ordered]][:count - len(edge)]))


def _budget(batches, broad=()):
    """Share the cap by field while keeping the field edges and continuous swaths."""
    counts = np.array([len(batch[0]) for batch in batches], dtype=np.int64)
    total = int(counts.sum())
    if total <= CELL_MAX:
        return batches
    shares = _proportional(counts, CELL_MAX)
    kept = []
    for (points, fid, key, axis, kind, scales), count in zip(batches, shares):
        if not count:
            continue
        if str(fid) in broad:
            # Regional land cover can span many unrelated fields. Allocate across it so a cell cap doesn't draw
            # one large central rectangle and discard every stand along the road or village edge.
            tiles = np.floor(points / 240.).astype(np.int32)
            _, group, counts = np.unique(tiles, axis=0, return_inverse=True, return_counts=True)
            # Small open pockets near a settlement get enough consecutive stands to read as part of a crop.
            base = np.minimum(counts, count // (2 * len(counts)))
            quotas = base + _proportional(counts - base, count - int(base.sum()))
            selected = []
            for i, quota in enumerate(quotas):
                if quota:
                    rows = np.flatnonzero(group == i)
                    selected.append(rows[_select_swaths(points[rows], axis, scales[rows], quota, join_edges=True)])
            indices = np.sort(np.concatenate(selected))
        else:
            indices = np.sort(_select_swaths(points, axis, scales, count))
        kept.append((points[indices], fid, key, axis, kind, scales[indices]))
    return kept


def items(feats, chm, blocked, canopy, bounds, existing, *, groups, harvested=(), landcover=None):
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
    summary = _mask_summary(mask)
    settlements = [Path(np.column_stack(v._to3857(part[0][:, 0], part[0][:, 1])))
                   for _, _, part in farmmask.parts((feats,), farmmask.SETTLEMENT_CLASSES)]
    laws = countrybounds.bundled()
    w, s, e, n = bounds
    x0, y0 = v._to3857(w, s)
    x1, y1 = v._to3857(e, n)
    fields, removed = [], set()
    indices = {str(feats.ids[i]): i for i in np.flatnonzero(generic)}
    for fid, ring, holes, _ in v._field_rings(feats, 'farmland', 4300.):
        index = indices.get(str(fid))
        if index is None:
            continue
        choice = _field_choice(fid, ring, laws)
        if choice is None:
            continue
        kind, lat, key, seeds = choice
        coarse = farmmask.coarse(feats, index)
        if coarse:
            # A wide land-cover polygon can line up crops where the raster agrees, but must never turn into shrubs.
            removed.add(str(fid))
            if landcover is None:
                continue
        clipped = feats.clipped is not None and feats.clipped[index]
        sec = 1./max(.25, dmath.cos(math.radians(lat)))
        if clipped:
            # Each map tile sees only its part of the same source feature. Use the shared id, not the clip rectangle.
            angle = (seeds[0] - .5) * math.pi
            if coarse:
                # The regional mask has no field-row bearing. Keep stands aligned on one stable axis.
                axis = np.array([1., 0.]) if abs(angle) < math.pi/4 else np.array([0., 1.])
            else:
                axis = np.array([dmath.cos(angle), dmath.sin(angle)])
        else:
            axis = v._orchard_axis(ring)
        turn = np.array([-axis[1], axis[0]])
        pitch = CLIPPED_PITCH if clipped else sec
        along, across = ALONG_M*pitch, ACROSS_M*pitch
        points = _staggered(ring, holes, axis, along, across, seeds)
        if points is None or not len(points):
            continue
        own = ((points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] <= y1))
        points = points[own]
        if not len(points):
            continue
        path = Path(ring)
        excluded = [Path(np.column_stack(v._to3857(h[:, 0], h[:, 1]))) for h in map(np.asarray, holes) if len(h) >= 3]
        excluded.extend(settlements)
        edges = _boundary(path, excluded, np.column_stack((axis, turn)), (x0, y0, x1, y1) if clipped else None)
        headland = _headland(points, axis, turn, pitch, seeds)
        scales = np.zeros(len(points), np.float64)
        for height in _stand_heights(HEIGHTS[kind], sec, pitch):
            pending = scales == 0.
            if not pending.any():
                break
            scale = height / HEIGHTS[kind]
            fits = _plantable(points[pending], path, excluded, axis, turn, sec, scale, chm, mask,
                              headland=headland[pending], edges=edges, cover=landcover if coarse else None,
                              summary=summary)
            scales[np.flatnonzero(pending)[fits]] = scale
        kept = scales > 0.
        if kept.any():
            fields.append((points[kept], fid, key, axis, kind, scales[kept]))
    if not fields:
        return v._empty(), frozenset(removed)
    batches = []
    for points, fid, key, axis, kind, scales in _budget(fields, removed):
        bearing = math.degrees(dmath.atan2(float(axis[1]), float(axis[0])))
        xy = np.floor(points).astype(np.int64).astype(np.uint64)
        # Crop stands are the repeating blocks of a field. Keep them together
        # through the near vegetation rings even on the lowest density setting.
        rank = .16*v._hash01(xy[:, 0]^key, xy[:, 1], 64)
        count = len(points)
        lo, la = v._to4326(points[:, 0], points[:, 1])
        batches.append(v.Items(lo, la, np.asarray(HEIGHTS[kind]*scales, np.float32), np.full(count, 1., np.float32),
                               np.full(count, v.KIND_BUSH, np.uint8), np.full(count, groups[kind], np.uint8),
                               rank.astype(np.float32), np.full(count, bearing, np.float32), np.ones(count, np.float32)))
        removed.add(str(fid))
    return v._concat_all(batches), frozenset(removed)

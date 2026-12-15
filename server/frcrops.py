"""Deterministic crop stands for open French farmland with no mapped crop identity."""
import json
import math

import numpy as np
from PIL import Image, ImageFilter

import dmath
import dnp
import farmmask
import franceroads
import vegoverhaul


GROUPS = ('fr_crop_cereal', 'fr_crop_maize', 'fr_crop_sunflower')
HEIGHTS = (.9, 1.7, 1.3)
CACHE_KEY = '-fr-crops9'
# Overlap the mature rows slightly along their ends. The footprints only
# shrink at field boundaries and around obstacles.
ALONG_M = 33.0
ACROSS_M = 19.3
HALF_ALONG_M = 17.4
HALF_ACROSS_M = 9.8
CLIPPED_PITCH = 1.49  # Shared Mercator pitch for clipped fields without a reliable source centre.
CROP_SCALE_OFFSET = 2.  # Exact crop scale in the existing Forest row. Older rows sent 1 and scaled by height.
CORNER_M = 4.
HALO_MERCATOR_M = 62.
MASK_BLOCK = 16
CELL_MAX = 4600  # a full source cell's coarse grid plus a margin for smaller perimeter stands
MAX_GRADE = .40  # approximately 22 degrees over any sampled interval of a growing stand
PITCH_SAMPLES = np.linspace(-1., 1., 5)
REGION_BOX = (-5.6, 41., 10., 51.5)
FIELD_COLOURS = np.array([(175, 143, 77), (99, 130, 66), (123, 140, 70)], dtype=np.uint16)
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
    known = (feats.kind == 3) & np.isin(cls, tuple(farmmask.NON_ARABLE))
    for i in np.flatnonzero(farm):
        if farmmask.managed_field(feats, i):
            known[i] = True
        elif vegoverhaul.ON:
            tags = farmmask.crop_tags(feats, i)
            known[i] = bool(tags.get("crop") or tags.get("produce") or farmmask.other_cultivation(feats, i, tags))
        else:
            known[i] = ((tagged is not None and _tagged(tagged[i])) or
                        (subtype is not None and subtype[i] in ('orchard', 'vineyard', 'plant_nursery', 'market_garden')))
    return farm & ~known, known


def needs_halo(feats, bounds):
    """Only crop cells with fields near an exported edge need neighbouring canopy strips."""
    import vegetation as v

    if feats is None or not len(feats):
        return False
    generic, _ = open_fields(feats)
    if not generic.any():
        return False
    boxes = feats.lonlat_boxes()[generic]
    x, y = v._to3857(boxes[:, (0, 2)], boxes[:, (1, 3)])
    w, s, e, n = bounds
    x0, y0 = v._to3857(w, s)
    x1, y1 = v._to3857(e, n)
    return bool(np.any((x[:, 0] < x0 + HALO_MERCATOR_M) | (x[:, 1] > x1 - HALO_MERCATOR_M) |
                       (y[:, 0] < y0 + HALO_MERCATOR_M) | (y[:, 1] > y1 - HALO_MERCATOR_M)))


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


def _field_choice(fid, ring, laws, centre=None):
    import vegetation as v

    lon, lat = centre if centre is not None else map(float, v._to4326(*ring.mean(axis=0)))
    if laws.at(lat, lon) != 'FR':
        return None
    key = np.uint64(v._fid_key(fid))
    seeds = v._hash01(np.repeat(key, 3), np.arange(3, dtype=np.uint64), 63)
    return _kind(lon, lat, seeds[2]), lat, key, seeds


def ground_colour(feats, row, laws):
    """One-based crop palette entry, zero for land outside France or without a usable field."""
    import vegetation as v

    # Preserve the source photo on a regional import spanning many actual
    # parcels. One inferred crop colour would tint bare and harvested areas.
    if farmmask.coarse(feats, row):
        return 0
    parts = feats.parts(row)
    if not parts or not parts[0] or len(parts[0][0]) < 3:
        return 0
    ring = np.asarray(parts[0][0], np.float64)
    if len(ring) >= 2 and np.array_equal(ring[0], ring[-1]):
        ring = ring[:-1]
    ring = np.column_stack(v._to3857(ring[:, 0], ring[:, 1]))
    choice = _field_choice(feats.ids[row], ring, laws, _source_centre(feats, row))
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


def _crop_lattice(ring, axis, along, across, seeds):
    import vegetation as v

    return v._lattice(ring, (), axis, along, across, along*seeds[0], across*seeds[1], max_steps=350)


def _source_centre(feats, row):
    """A bbox centre. Vector-tile fragments can have different centres for the same source ID."""
    lon, lat = feats.attrs.get("cx"), feats.attrs.get("cy")
    if lon is None or lat is None or not np.isfinite((lon[row], lat[row])).all():
        return None
    return float(lon[row]), float(lat[row])


def _raster_scale(scales, heights, group):
    exact = np.round(scales, 3) - CROP_SCALE_OFFSET
    return np.where(exact > .20, exact, np.round(heights.astype(np.float64), 1) / np.asarray(HEIGHTS)[group])


def _stand_height(height, footprints):
    """The canopy matches the narrower authored meshes used by the Forest client."""
    width = np.where(footprints < .375, .25, np.where(footprints < .75, .5, 1.))
    return height * footprints / width


def _round_corners(ring, corner, clip=None):
    """Inset sharp convex perimeter vertices without changing concave corners or cell cuts."""
    original = np.asarray(ring, np.float64)
    if len(original) > 3 and np.array_equal(original[0], original[-1]):
        original = original[:-1]
    a, b = np.roll(original, 1, axis=0) - original, np.roll(original, -1, axis=0) - original
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    det = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    xy = original - original[0]
    signed_area = np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))
    convex = (det * signed_area < 0.) & (np.abs(det) > .35 * na * nb)
    if clip is not None:
        for i, side in enumerate(clip):
            convex &= abs(original[:, i % 2] - side) > corner
    keep = np.flatnonzero(convex)
    if not len(keep):
        return original
    reach = np.minimum(corner, .30 * np.minimum(na[keep], nb[keep]))
    q = original[keep]
    start = q + (reach / na[keep])[:, None] * a[keep]
    stop = q + (reach / nb[keep])[:, None] * b[keep]
    t = np.linspace(0., 1., 5)[None, :, None]
    curves = (1.-t)**2 * start[:, None] + 2.*t*(1.-t)*q[:, None] + t*t*stop[:, None]
    offsets = np.r_[0, np.cumsum(convex[:-1])]*4 + np.arange(len(original))
    rounded = np.zeros((len(original) + 4 * len(keep), 2))
    rounded[offsets[~convex]] = original[~convex]
    rounded[(offsets[keep, None] + np.arange(5)).ravel()] = curves.reshape(-1, 2)
    return rounded


class _Field:
    """The pieces of one parcel, with holes evaluated inside the part that owns them."""

    def __init__(self, parts):
        self.parts = parts

    def contains_points(self, points):
        keep = np.zeros(len(points), bool)
        for path, holes, _ in self.parts:
            inside = path.contains_points(points)
            for hole in holes:
                inside &= ~hole.contains_points(points)
            keep |= inside
        return keep


def _field_parts(feats, row, clip, corner):
    from polygon import Path
    import vegetation as v

    result = []
    for part in feats.parts(row):
        if not part or len(part[0]) < 3:
            continue
        rings = [np.column_stack(v._to3857(r[:, 0], r[:, 1])) for r in part if len(r) >= 3]
        path = Path(_round_corners(rings[0], corner, clip))
        result.append((path, [Path(r) for r in rings[1:]], clip))
    return result


def _field_edges(parts, basis):
    """Keep perimeter sections, removing only matching intervals between two pieces of the same field."""
    edges, sides = [], {}
    for shape, holes, clip in parts:
        for path in (shape, *holes):
            a, b = path.vertices, np.roll(path.vertices, -1, axis=0)
            keep = np.any(a != b, axis=1)
            for i, line in enumerate(clip or ()):
                col = i % 2
                border = np.flatnonzero(keep & (abs(a[:, col]-line) <= .002) & (abs(b[:, col]-line) <= .002))
                for j in border:
                    p, q = sorted((a[j, 1-col], b[j, 1-col]))
                    sides.setdefault((col, line, i // 2), []).append((p, q))
                keep[border] = False
            edges.append(np.stack((a[keep], b[keep]), axis=1))
    for (col, line, side), intervals in sides.items():
        opposite = sorted(sides.get((col, line, 1-side), ()))
        remainder = []
        for p, q in intervals:
            for a, b in opposite:
                if b <= p or a >= q:
                    continue
                if a > p:
                    remainder.append((p, a))
                p = max(p, b)
            if q > p:
                remainder.append((p, q))
        if remainder:
            seg = np.zeros((len(remainder), 2, 2))
            seg[:, :, col] = line
            seg[:, :, 1-col] = remainder
            edges.append(seg)
    return _edge_coords(np.concatenate(edges), basis)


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
    return _edge_coords(np.concatenate(segments), basis)


def _edge_coords(segments, basis):
    p, q = dnp.matmul(segments, basis).transpose(1, 0, 2)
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
    # Grass at the margins is plausible, but pasture alone is insufficient
    # evidence to seed a mature stand inside a regional land-use import.
    protected = (lc == v.WC['built']) | (lc == v.WC['water'])
    return (lc[:, 0] == v.WC['crop']) & (np.count_nonzero(open_land, axis=1) >= 5) & ~protected.any(axis=1)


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


def fit_ground(frame, east, north, yaw, scale, elev):
    """Return usable footprints, base heights and angles from the same terrain the player sees."""
    yaw = np.radians(yaw)
    co, si = dnp.cos(yaw)[:, None, None], dnp.sin(yaw)[:, None, None]
    half_a, half_b = HALF_ALONG_M * scale, HALF_ACROSS_M * scale
    a = half_a[:, None, None] * PITCH_SAMPLES[None, :, None]
    b = half_b[:, None, None] * PITCH_SAMPLES[None, None, :]
    x = east[:, None, None] + a * co - b * si
    y = north[:, None, None] + a * si + b * co
    # A full stand spans almost 35 m. Probe between its longitudinal
    # samples too (4.35 m nominal spacing, comparable to 4.9 m across).
    # Keep the short modules cheap and batch everything in one DEM call.
    full = scale >= .75
    xs, ys = x.ravel(), y.ravel()
    if full.any():
        xs = np.concatenate((xs, (.5 * (x[full, 1:] + x[full, :-1])).ravel()))
        ys = np.concatenate((ys, (.5 * (y[full, 1:] + y[full, :-1])).ravel()))
    lat, lon, _ = frame.enu_to_geodetic(xs, ys, 0.)
    _, _, ground = frame.geodetic_to_enu(lat, lon, elev(lat, lon))
    probes = np.asarray(ground, np.float64)
    ground = probes[:x.size].reshape(x.shape)
    grade_a = np.diff(ground, axis=1) / (half_a[:, None, None] / 2.)
    grade_b = np.diff(ground, axis=2) / (half_b[:, None, None] / 2.)
    steep = dnp.hypot(np.abs(grade_a).max(axis=(1, 2)), np.abs(grade_b).max(axis=(1, 2))) > MAX_GRADE
    along = (ground[:, -1].mean(axis=1) - ground[:, 0].mean(axis=1)) / (2. * half_a)
    across = (ground[:, :, -1].mean(axis=1) - ground[:, :, 0].mean(axis=1)) / (2. * half_b)
    residual = ground - along[:, None, None] * a - across[:, None, None] * b
    base = np.median(residual, axis=(1, 2))
    # A steep bank at the edge can hide in the average grade. The rigid rows
    # also need to follow a nearly planar patch so the plants stay planted.
    # The ribbons extend 75 cm below the nominal root. Leave clearance
    # for the unsampled tillage ridges and the quantised pitch/roll. Shift
    # the base only if necessary, without burying the shortest cereal heads.
    top, bottom = residual.max(axis=(1, 2)), residual.min(axis=(1, 2))
    if full.any():
        mid = probes[x.size:].reshape(-1, 4, 5)
        am = .5 * (a[full, 1:] + a[full, :-1])
        extra = mid - along[full, None, None] * am - across[full, None, None] * b[full]
        top[full] = np.maximum(top[full], extra.max(axis=(1, 2)))
        bottom[full] = np.minimum(bottom[full], extra.min(axis=(1, 2)))
    low = top - .56 * scale
    high = bottom + np.where(full, .35, .58) * scale
    even = (low <= high) & (np.maximum(top - base, base - bottom) <= .75 * scale)
    base = np.clip(base, low, high)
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


def items(feats, chm, blocked, canopy, bounds, existing, *, groups, harvested=(), landcover=None, neighbours=()):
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
    box = (x0, y0, x1, y1)
    fields, removed = [], set()
    for index in np.flatnonzero(generic):
        fid = feats.ids[index]
        source = feats.parts(index)
        if not source or not source[0] or len(source[0][0]) < 3:
            continue
        ring = np.column_stack(v._to3857(*np.asarray(source[0][0]).T))
        clipped = feats.clipped is not None and bool(feats.clipped[index])
        source_centre = _source_centre(feats, index)
        choice = _field_choice(fid, ring, laws, source_centre)
        if choice is None:
            continue
        kind, lat, key, seeds = choice
        coarse = farmmask.coarse(feats, index)
        if coarse:
            # A wide land-cover polygon can line up crops where the raster agrees, but must never turn into shrubs.
            removed.add(str(fid))
            if landcover is None:
                continue
        sec = 1./max(.25, dmath.cos(math.radians(lat)))
        # A tiny change of latitude shifts a lattice projected from the
        # Mercator origin by many rows. Use a shared pitch on regional
        # outlines or when adjacent fragments disagree about their centre.
        shared = []
        if clipped:
            for bounds2, neighbour in neighbours:
                index2 = neighbour.index(fid)
                if index2 >= 0:
                    shared.append((bounds2, neighbour, index2))
        fallback = clipped and (coarse or source_centre is None or
                                any(_source_centre(f, i) != source_centre for _, f, i in shared))
        pitch = CLIPPED_PITCH if fallback else sec
        parts = _field_parts(feats, index, box if clipped else None, CORNER_M * pitch)
        for (nw, ns, ne, nn), neighbour, index2 in shared:
            sx, sy = v._to3857(nw, ns)
            ex, ey = v._to3857(ne, nn)
            parts.extend(_field_parts(neighbour, index2, (sx, sy, ex, ey), CORNER_M * pitch))
        area = 0.
        for pth, _holes, _clip in parts:
            xy = pth.vertices - pth.vertices[0]
            area += .5 * abs(float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))))
        if area < 4300.:
            continue
        if clipped or coarse:
            axis = np.asarray(farmmask.clipped_axis(farmmask.phase(fid), coarse))
        else:
            axis = v._edge_axis(ring)
        turn = np.array([-axis[1], axis[0]])
        along, across = ALONG_M*pitch, ACROSS_M*pitch
        halo = np.abs(axis) * along/2. + np.abs(turn) * across/2.
        xy = np.concatenate([p.vertices for p, _h, _c in parts])
        lo = np.maximum(np.array((x0, y0)), xy.min(axis=0)) - halo
        hi = np.minimum(np.array((x1, y1)), xy.max(axis=0)) + halo
        rectangle = np.array(((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])))
        points = _crop_lattice(rectangle, axis, along, across, seeds)
        if points is None or not len(points):
            continue
        path = _Field(parts)
        obstacles = [(p, (), None) for p in settlements]
        edges = _field_edges([*parts, *obstacles], np.column_stack((axis, turn)))
        centres, scales = [], []
        offsets = np.array([a*along*axis + b*across*turn for a in (-.25, .25) for b in (-.25, .25)])
        for split in (1., .5, .25):
            scale = round(split * pitch / sec, 3)
            headland = _headland(points, axis, turn, pitch, seeds)
            fits = _plantable(points, path, settlements, axis, turn, sec, scale, chm, mask,
                              headland=headland, edges=edges, cover=landcover if coarse else None, summary=summary)
            own = ((points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] <= y1))
            if (fits & own).any():
                centres.append(points[fits & own])
                scales.append(np.full(np.count_nonzero(fits & own), scale))
            if fits.all() or split == .25:
                break
            missing = points[~fits]
            # Only subdivide cells that are close enough to meet a real perimeter or obstacle.
            children = (missing[:, None] + offsets * split).reshape(-1, 2)
            points = children[path.contains_points(children)]
            if not len(points):
                break
        if centres:
            fields.append((np.concatenate(centres), fid, key, axis, kind, np.concatenate(scales)))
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
        batches.append(v.Items(lo, la, np.asarray(_stand_height(HEIGHTS[kind], scales), np.float32), np.full(count, 1., np.float32),
                               np.full(count, v.KIND_BUSH, np.uint8), np.full(count, groups[kind], np.uint8),
                               rank.astype(np.float32), np.full(count, bearing, np.float32),
                               np.asarray(CROP_SCALE_OFFSET + scales, np.float32)))
        removed.add(str(fid))
    return v._concat_all(batches), frozenset(removed)

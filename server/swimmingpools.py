"""Excavation, liner and native-water footprints for mapped outdoor pools."""

import numpy as np

import fast
import plazas
import polygon


COPING = 'bne_pool_coping'
LINER = 'bne_pool_liner'
COPING_M = .26
FREEBOARD_M = .16
DEPTH_M = 1.55
GROUND_CLEARANCE_M = .07
MIN_AREA_M2 = 2.
MAX_RELIEF_M = 1.65


def excavation_margin(square):
    return np.sqrt(2.) * square + .65


def _area(ring):
    xy = ring - ring[0]
    end = np.roll(xy, -1, axis=0)
    return .5 * float(np.sum(xy[:, 0] * end[:, 1] - xy[:, 1] * end[:, 0]))


def _clean(source, *, clockwise=False):
    points = np.asarray(source, np.float64).reshape(-1, 2)
    if len(points) < 3 or not np.isfinite(points).all():
        return None
    fast.require(76, 'clean_ring_core')
    cleaned = fast._ef.clean_ring_core(np.ascontiguousarray(points), .025, 160)
    if cleaned is None:
        return None
    area = _area(cleaned)
    if abs(area) < .04:
        return None
    return cleaned if (area < 0.) == clockwise else cleaned[::-1]


def _fill(rings):
    fast.require(177, 'triangulate_holes')
    outer, *holes = map(np.ascontiguousarray, rings)
    xy, faces = fast._ef.triangulate_holes(outer, holes)
    expected = sum(_area(ring) for ring in rings)
    if not len(faces) or expected <= 0.:
        return None
    vectors = np.diff(xy[faces], axis=1)
    area = .5 * np.sum(vectors[:, 0, 0] * vectors[:, 1, 1] - vectors[:, 0, 1] * vectors[:, 1, 0])
    # Reject malformed or intersecting rings instead of fanning water across their holes.
    if abs(area - expected) > max(.001, expected * .0001):
        return None
    return xy, faces


def _insets(rings, step):
    from roads import offset_polyline

    result = []
    for r in rings:
        wrapped = np.vstack((r[-1], r, r[0]))
        result.append(offset_polyline(wrapped, step)[1:-1])
    outside, *holes = result
    # Sample each shifted edge as well as its endpoints. An inset crossing a narrow neck
    # or the next ring is retried at a narrower coping width.
    def edge_samples(ring):
        return np.vstack((ring, (ring + np.roll(ring, -1, axis=0)) * .5))

    if not polygon.contains_points(rings[0], edge_samples(outside)).all():
        return None
    for i, (before, hole) in enumerate(zip(rings[1:], holes)):
        if not polygon.contains_points(hole, before).all():
            return None
        if not polygon.contains_points(outside, edge_samples(hole)).all():
            return None
        if any(polygon.contains_points(other, hole).any() for j, other in enumerate(holes) if i != j):
            return None
    return result


def _piece(xyz, faces, uv, name):
    return xyz, faces, uv, [name], np.zeros(len(faces), np.int64)


def _skin(a, b, a_up, b_up, *, reverse=False):
    """Connect two corresponding closed rings. The third coordinate can vary around either ring."""
    index = np.arange(len(a))
    next_ = np.roll(index, -1)
    across = index + len(a)
    across_next = next_ + len(a)
    tris = np.vstack((np.c_[index, next_, across_next], np.c_[index, across_next, across]))
    if reverse:
        tris = tris[:, ::-1]
    return np.column_stack((np.vstack((a, b)), np.r_[a_up, b_up])), tris


def basins(parts, ground, *, blocked=()):
    """Full polygons and rim elevations shared by excavation and the road skin."""
    from roads import densify
    from signplacement import Context

    avoid = blocked if hasattr(blocked, 'clear_polygon') else Context(blocked)
    for part in parts:
        if not len(part):
            continue
        outer = _clean(part[0])
        if outer is None or _area(outer) < MIN_AREA_M2 or not avoid.clear_polygon(outer, .04):
            continue
        rings = [outer] + [h for p in part[1:] if (h := _clean(p, clockwise=True)) is not None]
        filled = _fill(rings)
        if filled is None:
            continue
        samples, _ = plazas._subdivide(*filled, 2.)
        edges = [densify(np.vstack((ring, ring[:1])), spacing=1.) for ring in rings]
        z = np.asarray(ground(np.vstack((samples, *edges))), np.float64)
        if not np.isfinite(z).all() or np.ptp(z) > MAX_RELIEF_M:
            continue
        for width in (COPING_M, .14, .065):
            inner = _insets(rings, width)
            if inner is not None and (floor := _fill(inner)) is not None:
                yield rings, inner, floor, float(np.median(z)) + .08
                break


def _basin(rings, inner, filled, rim, ground, square):
    from roads import densify, offset_polyline

    xy, faces = filled
    bottom = rim - FREEBOARD_M - DEPTH_M
    centre = rings[0][0]
    out = [_piece(np.c_[xy, np.full(len(xy), bottom)], faces, (xy - centre) / .65, LINER)]
    for index, (outer, edge) in enumerate(zip(rings, inner)):
        xyz, faces = _skin(outer, edge, np.full(len(outer), rim), np.full(len(edge), rim))
        out.append(_piece(xyz, faces, (xyz[:, :2] - centre) / 1.2, COPING))
        xyz, faces = _skin(edge, edge, np.full(len(edge), bottom), np.full(len(edge), rim), reverse=True)
        lengths = np.cumsum(np.r_[0., np.linalg.norm(np.diff(edge, axis=0), axis=1)])
        out.append(_piece(xyz, faces, np.c_[np.tile(lengths, 2), xyz[:, 2]] / .65, LINER))

        if index:
            # The island's deck is supported by the same solid mesh as the apron.
            # A small island can fit between lattice nodes, so leaving it to the DEM
            # gives it no top when the surrounding pool is excavated.
            if (island := _fill([outer[::-1]])) is not None:
                land, faces = island
                out.append(_piece(np.c_[land, np.full(len(land), rim)], faces, (land - centre) / 1.2, COPING))
            continue

        # A short coping apron covers the transition down to the excavated grid.
        # Densify both joined rings together so its outside follows the original ground.
        outer = densify(np.vstack((outer, outer[:1])), spacing=1.)
        wrap = np.vstack((outer[-2], outer, outer[1]))
        apron = offset_polyline(wrap, -excavation_margin(square))[1:-2]
        outer = outer[:-1]
        if abs(_area(apron)) <= .04 or np.sign(_area(apron)) != np.sign(_area(outer)):
            continue
        gz = np.asarray(ground(apron), np.float64)
        if not np.isfinite(gz).all():
            continue
        xyz, faces = _skin(apron, outer, gz + .025, np.full(len(outer), rim))
        out.append(_piece(xyz, faces, (xyz[:, :2] - centre) / 1.2, COPING))
    return plazas.merge_many(out)


def mesh(parts, box, ground, origin, *, blocked=(), quad=None, square=1.):
    """Coping, liner walls and bottom in absolute ENU, clipped to the road tile."""

    xmin, ymin, xmax, ymax = box
    if quad is None:
        quad = ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax))
    merged = plazas.merge_many(_basin(*basin, ground, square) for basin in basins(parts, ground, blocked=blocked))
    if merged is None:
        return None
    xyz, faces, uv, names, ids = merged
    fast.require(0, 'clip_tris_convex')
    p, uv, t, source = fast._ef.clip_tris_convex(np.ascontiguousarray(xyz), np.ascontiguousarray(uv),
                                                np.ascontiguousarray(faces), np.ascontiguousarray(quad, np.float64),
                                                True)
    delta = np.diff(p[t], axis=1)
    solid = np.linalg.norm(np.cross(delta[:, 0], delta[:, 1]), axis=1) > 1.e-9
    t, source = t[solid], source[solid]
    if not len(t):
        return None
    used, remap = np.unique(t, return_inverse=True)
    return p[used] - np.asarray(origin), remap.reshape(-1, 3), uv[used], names, ids[source]


def excavation(basins):
    """Compact JSON-ready excavation records for terrain cache hits."""
    return [[rim - FREEBOARD_M - DEPTH_M - GROUND_CLEARANCE_M, [r.tolist() for r in rings]]
            for rings, _inner, _floor, rim in basins]


def _distance(points, rings):
    distance = np.full(len(points), np.inf)
    for ring in rings:
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            d = b - a
            delta = points - a
            t = np.clip((delta * d).sum(1) / max(float(d @ d), 1.e-12), 0., 1.)
            distance = np.minimum(distance, ((delta - t[:, None] * d) ** 2).sum(1))
    return np.sqrt(distance)


def carve(grid, cuts, cx, cy, square):
    """Lower only the pool and the samples supporting its edge, on the block lattice."""
    n = len(grid)
    origin = np.array((cx, cy)) - n * square / 2.
    support = np.sqrt(2.) * square
    margin = excavation_margin(square)
    for bottom, rings in cuts:
        rings = tuple(np.asarray(r, np.float64) for r in rings)
        low = np.floor((rings[0].min(0) - margin - origin) / square).astype(int)
        high = np.ceil((rings[0].max(0) + margin - origin) / square).astype(int) + 1
        x0, y0 = np.clip(low, 0, n)
        x1, y1 = np.clip(high, 0, n)
        if x1 <= x0 or y1 <= y0:
            continue
        ix, iy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        points = origin + np.c_[ix.ravel(), iy.ravel()] * square
        inside = polygon.contains_points(rings[0], points)
        island = np.zeros(len(points), bool)
        for hole in rings[1:]:
            island |= polygon.contains_points(hole, points)
        distance = _distance(points, rings)
        blend = np.clip((margin - distance) / (margin - support), 0., 1.)
        blend[inside & ~island] = 1.
        blend = blend * blend * (3. - 2. * blend)
        patch = grid[y0:y1, x0:x1]
        patch -= blend.reshape(patch.shape) * np.maximum(patch - bottom, 0.)
        draw_below_island = bottom + DEPTH_M + FREEBOARD_M + GROUND_CLEARANCE_M - .025
        island = island.reshape(patch.shape)
        patch[island] = np.minimum(patch[island], draw_below_island)
    return grid


def _intervals(rings, y):
    crosses = []
    for ring in rings:
        ends = np.roll(ring, -1, axis=0)
        take = (ring[:, 1] > y) != (ends[:, 1] > y)
        a, b = ring[take], ends[take]
        crosses.extend(a[:, 0] + (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1]))
    xs = sorted(crosses)
    return list(zip(xs[::2], xs[1::2]))


def _overlap(a, b):
    return [(lo, hi) for l, r in a for s, t in b if (hi := min(r, t)) - (lo := max(l, s)) > .10]


def _water_rectangles(inner):
    """Inscribed strips in the pool's longest-edge frame. A rectangle needs one block."""
    e = np.roll(inner[0], -1, axis=0) - inner[0]
    axis = e[np.argmax((e * e).sum(1))]
    axis = axis / np.linalg.norm(axis)
    basis = np.array((axis, [-axis[1], axis[0]]))
    origin = inner[0][0]
    rings = [(p - origin) @ basis.T for p in inner]
    ys = np.concatenate([r[:, 1] for r in rings])
    ymin, ymax = ys.min(), ys.max()
    if ymax - ymin <= .12:
        return
    ends = (float(ymin + .012), float(ymax - .012))
    level = np.unique(np.round(ys[(ys > ends[0]) & (ys < ends[1])], 5))

    def bands(a, b):
        epsilon = min(.0004, (b - a) / 4.)
        intervals = _intervals(rings, a + epsilon)
        for y in (*level[(level > a) & (level < b)], b):
            intervals = _overlap(intervals, _intervals(rings, y - epsilon))
            if y < b:
                intervals = _overlap(intervals, _intervals(rings, y + epsilon))
        return intervals

    entire = bands(*ends)
    area = sum(_area(r) for r in inner)
    if len(entire) == 1 and (entire[0][1] - entire[0][0]) * (ends[1] - ends[0]) > .95 * area:
        strips = [(ends[0], ends[1], entire[0])]
    else:
        # At most twenty longitudinal strips even for a large freeform basin.
        grid = np.linspace(*ends, min(20, max(2, int(np.ceil(ymax - ymin)))) + 1)
        strips = [(a, b, span) for a, b in zip(grid[:-1], grid[1:]) for span in bands(a, b)]

    for y0, y1, (x0, x1) in strips:
        centre = origin + np.array(((x0 + x1) / 2., (y0 + y1) / 2.)) @ basis
        yield float(centre[0]), float(centre[1]), float(x1 - x0 - .024), float(y1 - y0), float(np.arctan2(axis[1], axis[0]))


def native_water(basins):
    """BeamNG WaterBlock centre, surface height, dimensions, yaw and depth."""
    return [[round(v, 5) for v in (x, y, rim - FREEBOARD_M, w, h, yaw, DEPTH_M)]
            for _rings, inner, _floor, rim in basins for x, y, w, h, yaw in _water_rectangles(inner)]


def collider_boxes(mesh, origin):
    """Short boxes near the actual apron or liner, for safe streamed collision activation."""
    if mesh is None:
        return []
    points, tris = mesh[:2]
    faces = points[tris] + np.asarray(origin)
    bins = np.floor(faces.mean(1)[:, :2] / 12.).astype(int)
    _, ids = np.unique(bins, axis=0, return_inverse=True)
    boxes = []
    for i in np.unique(ids):
        patch = faces[ids == i].reshape(-1, 3)
        boxes.append(np.round(np.r_[patch.min(0) - .1, patch.max(0) + .08], 3).tolist())
    return boxes

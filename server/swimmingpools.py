"""Render mapped pool basins at their surveyed outlines."""

import numpy as np

import fast
import plazas
import polygon


WATER = 'bne_pool_water'
COPING = 'bne_pool_coping'
LINER = 'bne_pool_liner'
WATER_REPEAT_M = 3.8
COPING_M = .26
FREEBOARD_M = .13
MIN_AREA_M2 = 2.
MAX_RELIEF_M = 1.65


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


def _basin(rings, ground, filled):
    from roads import densify

    footprint, footprint_faces = filled
    samples, _ = plazas._subdivide(footprint, footprint_faces, 1.5)
    wall_rings = [densify(np.vstack((ring, ring[:1])), spacing=.75)[:-1] for ring in rings]
    z = np.asarray(ground(np.vstack((samples, *wall_rings))), np.float64)
    if not np.isfinite(z).all() or np.ptp(z) > MAX_RELIEF_M:
        return None
    water_z = float(z.max()) + .06
    top = water_z + FREEBOARD_M
    centre = footprint[0]

    # Inset the water so the coping stays inside the mapped basin, including along islands.
    inner, water = rings, filled
    for width in (COPING_M, .14, .065):
        cut = _insets(rings, width)
        if cut is not None and (fit := _fill(cut)) is not None:
            inner, water = cut, fit
            break
    xy, faces = water
    out = [_piece(np.c_[xy, np.full(len(xy), water_z)], faces, (xy - centre) / WATER_REPEAT_M, WATER)]
    if inner is rings:
        return out[0]
    offset = len(samples)
    for orig, edge, wall in zip(rings, inner, wall_rings):
        xyz, faces = _skin(orig, edge, np.full(len(orig), top), np.full(len(edge), top))
        out.append(_piece(xyz, faces, (xyz[:, :2] - centre) / 1.2, COPING))
        xyz, faces = _skin(edge, edge, np.full(len(edge), water_z - .015), np.full(len(edge), top), reverse=True)
        out.append(_piece(xyz, faces, xyz[:, (0, 2)] / .32, LINER))
        ground_edge = z[offset:offset + len(wall)] - .08
        offset += len(wall)
        xyz, faces = _skin(wall, wall, ground_edge, np.full(len(wall), top))
        out.append(_piece(xyz, faces, xyz[:, (0, 2)] / 1.2, COPING))
    return plazas.merge_many(out)


def mesh(parts, box, ground, origin, *, blocked=(), quad=None):
    """Flat basin meshes from full ENU polygon parts, clipped to the visible tile.

    Each part is an outer ring followed by its holes. Ground samples absolute ENU
    heights, including across tile boundaries. Positions are relative to origin.
    """
    from signplacement import Context

    xmin, ymin, xmax, ymax = box
    if quad is None:
        quad = ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax))
    avoid = blocked if hasattr(blocked, 'clear_polygon') else Context(blocked)
    out = []
    for part in parts:
        if not len(part):
            continue
        outer = _clean(part[0])
        if outer is None or _area(outer) < MIN_AREA_M2:
            continue
        lo, hi = outer.min(0), outer.max(0)
        if (hi < (xmin, ymin)).any() or (lo > (xmax, ymax)).any() or not avoid.clear_polygon(outer, .04):
            continue
        rings = [outer] + [h for p in part[1:] if (h := _clean(p, clockwise=True)) is not None]
        filled = _fill(rings)
        if filled is not None:
            out.append(_basin(rings, ground, filled))
    merged = plazas.merge_many(out)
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

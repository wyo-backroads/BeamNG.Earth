"""Raised outer kerbs along connected French split approaches."""

import numpy as np

import dnp
import furniture
import islands
import sidewalks


STEP_M = .55
SETBACK_M = .18
JOIN_REACH_M = 4.5
MIN_RUN_M = 1.4


def _vertices(half, count):
    if np.ndim(half) == 0:
        return np.full(count, half, float)
    return np.asarray(half, float)


def _quads(line, side, width, height):
    """The same mitred curb face as the mesh, out to its buried back toe."""
    from roads import WALK_V2_TOE_M

    curb, outward = sidewalks.run_geometry(line, side, width)
    extension = max(WALK_V2_TOE_M, sidewalks.BACK_RUN * (height + width * sidewalks.CROSS_SLOPE + sidewalks.SINK))
    front = curb[:, :2]
    toe = front + outward * (width + extension)
    return sidewalks._slab_quads(front, toe)


def _runs(line, side, width, height, coverage, closed=False):
    """Trim whole strips, including each end's recalculated half-angle geometry."""
    good = np.asarray([not coverage.overlaps_any(q) for q in _quads(line, side, width, height)])
    if good.all():
        return [line]
    if closed and good.any():
        start = int(np.flatnonzero(~good)[0])
        line = np.roll(line[:-1], -start, axis=0)
        line = np.vstack((line, line[:1]))
        good = np.roll(good, -start)
    result = []
    for lo, hi in np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2):
        part = line[lo:hi + 1]
        # The trim itself changes the exposed end normals. Keep only a fit
        # made with those new mitres, before any clip to the owning tile.
        for _ in range(2):
            if len(part) < 2:
                break
            quads = _quads(part, side, width, height)
            a, b = coverage.overlaps_any(quads[0]), coverage.overlaps_any(quads[-1])
            if not a and not b:
                if islands._length(part) >= MIN_RUN_M:
                    result.append(part)
                break
            part = part[int(a):len(part) - int(b)]
    return result


def _turn(a, b, surface, width, height):
    """A short tangent join between two already fitted sides of the same path."""
    start, end = a[-1], b[0]
    delta = end - start
    length = float(dnp.norm(delta[:2]))
    if length > JOIN_REACH_M:
        return None
    ta, tb = a[-1] - a[-2], b[1] - b[0]
    ta, tb = ta / max(dnp.norm(ta[:2]), 1e-6), tb / max(dnp.norm(tb[:2]), 1e-6)
    if dnp.dot(ta[:2], tb[:2]) < -.1:
        return None
    if length < .08:
        combined = np.vstack((a, b[1:]))
        test = np.vstack((a[-2:], b[1:2]))
    else:
        heading = delta[:2] / length
        if min(dnp.dot(ta[:2], heading), dnp.dot(tb[:2], heading)) < .10:
            return None
        t = np.linspace(0., 1., max(4, int(np.ceil(length / STEP_M)) + 1))[:, None]
        u = 1. - t
        c0, c1 = start + ta * (length / 3.), end - tb * (length / 3.)
        curve = u * u * u * start + 3. * u * u * t * c0 + 3. * u * t * t * c1 + t * t * t * end
        combined = np.vstack((a, curve[1:-1], b))
        test = np.vstack((a[-2:], curve[1:-1], b[:2]))
    return combined if all(not surface.overlaps_any(q) for q in _quads(test, -1, width, height)) else None


def _connect(parts, surface, width, height):
    """Weld only reciprocal, nearby kerb ends that turn clear of the road."""
    pairs = sorted((float(dnp.norm(a[-1, :2] - b[0, :2])), i, j)
                   for i, a in enumerate(parts) for j, b in enumerate(parts) if i != j
                   and dnp.norm(a[-1, :2] - b[0, :2]) <= JOIN_REACH_M)
    chain_of = list(range(len(parts)))
    tails = list(range(len(parts)))
    heads = list(range(len(parts)))
    for _, i, j in pairs:
        a, b = chain_of[i], chain_of[j]
        if a == b or parts[a] is None or parts[b] is None or tails[a] != i or heads[b] != j:
            continue
        welded = None
        # Offset edges of adjacent ribbons can overlap at a shared mouth.
        # Back up by a short sample on each side before giving up the seam.
        for end, start in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (1, 2)):
            left = parts[a][:len(parts[a]) - end]
            right = parts[b][start:]
            if len(left) < 2 or len(right) < 2:
                continue
            welded = _turn(left, right, surface, width, height)
            if welded is not None:
                break
        if welded is not None:
            parts[a], parts[b] = welded, None
            tails[a] = tails[b]
            chain_of[j] = chain_of[tails[b]] = a
    return [p for p in parts if p is not None]


def _wider(half, widths):
    # The default painted road also pads each segment at its mean width.
    # At a taper break, cover both that adjacent edge and the rendered mitre.
    if len(half) < 2:
        return half + widths
    average = (half[:-1] + half[1:]) * .5
    return np.maximum(half, np.maximum(np.r_[average[0], average], np.r_[average, average[-1]])) + widths


def _reserve(surface, line, half, bounds):
    from signroads import cross

    xy = line[:, :2]
    normals = cross(line)
    shift = normals * np.asarray(half).reshape(-1, 1)
    quads = sidewalks._slab_quads(xy + shift, xy - shift)
    keep = np.all(quads.max(axis=1) >= bounds[:2], axis=1) & np.all(quads.min(axis=1) <= bounds[2:], axis=1)
    for quad in quads[keep]:
        surface.reserve(quad)


def _arm_pairs(found, roads_list, box):
    import frsplitters

    for left, lh, enters, right, rh, leaves in frsplitters._pairs(frsplitters._arms(roads_list, [found], box)):
        length = furniture._arclen(enters)[-1]
        _, _, _, gap, same_grade = frsplitters._gap_samples(enters, leaves, lh, rh, length * np.array([.3, .5, .7]))
        if int(np.sum(same_grade & (gap + lh + rh > .5))) >= 2:
            yield left, enters, right, leaves


def plan(found, roads_list, joins, town_ids, width, height, half_widths=None, reserved=()):
    """Return exterior sweeps, the road exclusion and the affected approach IDs."""
    from frontage_geometry import Coverage
    from roads import densify, offset_polyline
    from roundabouts import OUTER_NEAR_M

    if not found.get('round'):
        return [], None, set()
    ring_ids = found['inner']
    centreline = np.asarray(found['poly'], np.float64)
    if len(centreline) < 6:
        return [], None, set()
    reach = max(OUTER_NEAR_M, 90.)
    bounds = np.r_[centreline.min(0) - reach, centreline.max(0) + reach]
    near = [(f, sp, line, lon) for f, sp, line, lon in roads_list if sp.kind in ('paved', 'cobble') and len(line) >= 2
            and np.all(line[:, :2].min(0) <= bounds[2:]) and np.all(line[:, :2].max(0) >= bounds[:2])]
    if not any(f not in ring_ids and (sp.urban or f in town_ids) for f, sp, _, _ in near):
        return [], None, set()
    by_id = {}
    for fid, spec, line, _ in near:
        half = _vertices((half_widths or {}).get(id(line), spec.width / 2.), len(line))
        by_id.setdefault(fid, []).append((line, half))

    ring_rows = [row for fid in ring_ids for row in by_id.get(fid, ())]
    if not ring_rows:
        return [], None, set()
    ring_points = np.concatenate([line for line, _ in ring_rows])
    ring_widths = np.concatenate([half for _, half in ring_rows])
    delta = ring_points[None, :, :2] - centreline[:, None, :]
    choice = np.argmin(dnp.sq(delta).sum(axis=2), axis=1)
    half = ring_widths[choice]
    z = ring_points[choice, 2]
    verge = width / 2. + SETBACK_M
    closed = np.vstack((centreline[-1:], centreline, centreline[:2]))
    edge = offset_polyline(closed, -np.r_[half[-1], half, half[0], half[1]] - verge)[1:-1]
    ring_line = np.column_stack((edge, np.r_[z, z[0]]))

    paved, surface = Coverage(bounds), Coverage(bounds)
    for group in by_id.values():
        for line, half in group:
            _reserve(paved, line, _wider(half, 0.), bounds)
            _reserve(surface, line, _wider(half, .035), bounds)
    for corner in joins:
        if corner.get('ring_fid') in ring_ids:
            paved.reserve(corner['fill'])
            surface.reserve(corner['fill'])
    for line, path_width in reserved:
        if len(line) >= 2 and np.all(line[:, :2].min(0) <= bounds[2:]) and np.all(line[:, :2].max(0) >= bounds[:2]):
            _reserve(surface, line, path_width / 2., bounds)

    paths = [(ring_line, True)]
    for corner in joins:
        if corner.get('ring_fid') not in ring_ids:
            continue
        arc, outward = np.array(corner['arc']), np.asarray(corner['inward'])
        tangent = arc[-1, :2] - arc[0, :2]
        if tangent[0] * outward[len(arc)//2, 1] - tangent[1] * outward[len(arc)//2, 0] > 0.:
            arc, outward = arc[::-1], outward[::-1]
        arc[:, :2] += outward * verge
        paths.append((arc, False))

    affected = set()
    forks = []
    for a, enters, b, leaves in _arm_pairs(found, near, bounds):
        affected.update((a, b))
        forks.append(enters[0])
        for fid, travel in ((a, enters), (b, leaves)):
            for line, half in by_id[fid]:
                if len(travel) != len(line):
                    continue
                if np.array_equal(travel, line):
                    paths.append((offset_polyline(travel, -half - verge), False))
                    break
                if np.array_equal(travel, line[::-1]):
                    paths.append((offset_polyline(travel, -half[::-1] - verge), False))
                    break
    for fid, _, line, _ in near:
        if fid not in ring_ids and any(dnp.norm(end[:2] - fork[:2]) < islands.JOIN_M and abs(end[2]-fork[2]) < .75
                                       for end in line[[0, -1]] for fork in forks):
            affected.add(fid)
    parts = [part for line, closed in paths
             for part in _runs(densify(line, spacing=STEP_M), -1, width, height, surface, closed)]
    return _connect(parts, surface, width, height), paved, affected


def safe_ordinary(run, surface):
    """Clip an inferred ordinary walk near the same split without changing mapped paths."""
    from roads import densify

    line = densify(run['pts'], spacing=STEP_M)
    parts = _runs(line, run['side'], run['w'], sidewalks.CURB_H, surface)
    if len(parts) == 1 and parts[0] is line:
        return [run]
    out = []
    for piece in parts:
        first = np.array_equal(piece[0], line[0])
        last = np.array_equal(piece[-1], line[-1])
        out.append(dict(run, pts=piece, j=(run['j'][0] and first, run['j'][1] and last),
                        open=(run['open'][0] and first, run['open'][1] and last)))
    return out


def records(paths, box, width, height):
    """Retain the fitted endpoint mitres when ownership cuts a curved run."""
    from roads import _on_box, clip_polyline

    for whole in paths:
        n = sidewalks.normals_2d(whole[:, :2])
        closed = np.array_equal(whole[0], whole[-1])
        for line in clip_polyline(whole, *box):
            if len(line) < 2:
                continue
            caps = tuple(not closed and np.array_equal(q, original) and not _on_box(q, box)
                         for q, original in zip(line[[0, -1]], whole[[0, -1]]))
            ends = []
            for q in line[[0, -1], :2]:
                same = np.flatnonzero(dnp.norm(whole[:, :2] - q, axis=1) < 1e-6)
                ends.append((q.copy(), n[same[0]]) if len(same) else None)
            yield dict(pts=line, side=-1, w=width, h=height, caps=caps, ramps=[], fid='ringcurb',
                       end_n=tuple(ends), roundabout_curb=True)

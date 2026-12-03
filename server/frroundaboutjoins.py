"""Small paved fillets at the exterior of connected French roundabouts."""

from types import SimpleNamespace

import numpy as np

import dnp
import franceroads
import islands
import junctions


MAX_REACH_M = 14.
MAX_AREA_M2 = 24.
MOUTH_Z_M = .75
ROAD_CLASSES = {'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street'}


def _fits(points, bounds, margin=0.):
    return bounds is None or (np.all(points[:, :2].max(0) >= np.asarray(bounds[:2]) - margin)
                              and np.all(points[:, :2].min(0) <= np.asarray(bounds[2:]) + margin))


def _french(spec):
    return spec.kind == 'paved' and spec.france and spec.cls in ROAD_CLASSES


def _mouths(rows, by_id, ring_by_id):
    """Keep real arm endpoints on the same road level as their ring vertex."""
    rings = {}
    for fid, found in ring_by_id.items():
        rings.setdefault(id(found), []).extend(p for _, p in by_id[fid])
    rings = {k: np.concatenate(parts) for k, parts in rings.items()}
    near = islands.JOIN_APPROACH_M
    ring_bounds = {k: (p[:, :2].min(0) - near, p[:, :2].max(0) + near) for k, p in rings.items()}
    for fid, spec, line, _ in rows:
        if fid in ring_by_id or not _french(spec) or len(line) < 2:
            continue
        for end in (0, -1):
            q = line[end]
            touch = None
            for ring, points in rings.items():
                lo, hi = ring_bounds[ring]
                if q[0] < lo[0] or q[0] > hi[0] or q[1] < lo[1] or q[1] > hi[1]:
                    continue
                sep = dnp.hypot(*(points[:, :2] - q[:2]).T)
                if np.any((sep < near) & (abs(points[:, 2] - q[2]) < MOUTH_Z_M)):
                    if touch is not None:
                        touch = None
                        break
                    touch = ring
            if touch is not None:
                yield fid, spec, line, end, touch


def _facing_splitter(arm, ring, side, mouths, tangent):
    """Do not round across the interior between a mapped inlet and outlet."""
    fid, spec, line, end, _ = arm
    if not spec.oneway or not spec.dir:
        return False
    other_end = -1 if end == 0 else 0
    edge = np.array([-tangent[1], tangent[0]]) * side * (1 if end == 0 else -1)
    enters = (spec.dir > 0) == (end == -1)
    for afid, asp, aline, at, aring in mouths:
        if (aring != ring or afid == fid or not asp.oneway or not asp.dir
                or ((asp.dir > 0) == (at == -1)) == enters):
            continue
        outer = -1 if at == 0 else 0
        if (dnp.hypot(*(aline[outer, :2] - line[other_end, :2])) < islands.JOIN_M
                and abs(aline[outer, 2] - line[other_end, 2]) < MOUTH_Z_M
                and dnp.dot(aline[at, :2] - line[end, :2], edge) > .25):
            return True
    return False


def _supported_ground(fill, parts):
    """Keep the entire small fan on the existing carriageway grading."""
    from grading import shoulder
    from roundabouts import _dist_to_line

    xy = fill[:, :2]
    probes = np.vstack([xy, (xy + np.roll(xy, -1, axis=0)) * .5, xy.mean(0)])
    supported = np.zeros(len(probes), dtype=bool)
    for spec, line in parts:
        width = spec.width / 2 + max(0., shoulder(spec) - .25)
        supported |= _dist_to_line(probes, line[:, :2]) <= width
    return supported.all()


def plan(rows, found=None, bounds=None):
    """(protected ring IDs, standard corner dicts) from same-grade source geometry."""
    import roundabouts

    if not franceroads.ON or not rows or not roundabouts.enabled() or not any(_french(sp) for _, sp, _, _ in rows):
        return set(), []
    active = islands.find(rows) if found is None else found
    by_id = {}
    for fid, spec, line, _ in rows:
        by_id.setdefault(fid, []).append((spec, line))
    ring_by_id = {}
    for ring in active:
        if (ring.get('round') and _fits(ring['poly'], bounds, MAX_REACH_M * 2)
                and all(fid in by_id and all(_french(sp) for sp, _ in by_id[fid]) for fid in ring['inner'])):
            ring_by_id.update((fid, ring) for fid in ring['inner'])
    if not ring_by_id:
        return set(), []
    protected = set(ring_by_id)
    mouths = list(_mouths(rows, by_id, ring_by_id))
    if not mouths:
        return protected, []
    by_mouth = {}
    for arm in mouths:
        by_mouth.setdefault(arm[0], []).append(arm)

    # Prevent the native corner solver from treating a short ring sector as an
    # ordinary connector and combining the mouths at either end of that sector.
    nearby = []
    for fid, spec, line, lon in rows:
        if not _fits(line, bounds, 65.):
            continue
        if fid in protected or (fid in by_mouth and islands._length(line) < islands.APPROACH_NO_WALK_M):
            spec = spec._replace(urban=False, median=None, street=None)
        if fid in protected:
            spec = SimpleNamespace(**spec._asdict(), roundabout=True)
        nearby.append((fid, spec, line, lon))
    corners = junctions.find(nearby, _french, 0., pavement=True, pavement_bounds=bounds)[0]
    out = []
    for corner in corners:
        if corner.get('fill') is None:
            continue
        sides = corner['road_sides']
        ring_side = [i for i, (fid, _) in enumerate(sides) if fid in protected]
        if len(ring_side) != 1:
            continue
        i = ring_side[0]
        ring_fid, side = sides[i]
        ring = ring_by_id[ring_fid]
        if side == ring['inner'][ring_fid]:
            continue                      # exterior only, including multi-lane rings
        fid, side = sides[1 - i]
        at, tangent, _ = corner['edge_cuts'][1 - i]
        arms = [arm for arm in by_mouth.get(fid, ()) if arm[-1] == id(ring)
                and dnp.hypot(*(arm[2][arm[3], :2] - at)) < .55]
        if len(arms) != 1 or _facing_splitter(arms[0], id(ring), side, mouths, tangent):
            continue
        fill = np.asarray(corner['fill'], np.float64)
        _, spec, line, _, _ = arms[0]
        if (max(cut[2] for cut in corner['edge_cuts']) > MAX_REACH_M
                or not .12 <= abs(islands._area(fill[:, :2])) <= MAX_AREA_M2
                or any(islands._inside(ring['poly'], q[:2]) for q in fill)
                or not _supported_ground(fill, [*by_id[ring_fid], (spec, line)])):
            continue
        out.append(dict(corner, ring_fid=ring_fid, approach_fid=fid))
    return protected, out

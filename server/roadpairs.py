"""Evidence for a shared reserve. The native median planner still checks each module."""
import numpy as np

import dnp
import furniture
import rampmerges


def opposing_spacing(paths, *, max_spacing, left_hand=False, min_run=15., max_step=1.4):
    """Minimum axis distance on sustained, same-level, median-facing one-way pairs.

    Callers supply functional peers and unaltered centre lines. Use travel direction
    for the signed lateral offset, including when the source line runs backwards.
    Bounds and sparse probes limit native projections on long curved ramps.
    """
    links = [(fid, sp, p, p[:, :2].min(0), p[:, :2].max(0))
             for fid, sp, p, *_ in paths if sp.oneway and sp.dir in (-1, 1) and len(p) >= 2]
    found = {}
    for fid, sp, p, lo, hi in links:
        sample = None
        for oid, other, q, qlo, qhi in links:
            if fid == oid or (qlo > hi+max_spacing).any() or (qhi < lo-max_spacing).any():
                continue
            a, b = getattr(sp, 'layer_id', None), getattr(other, 'layer_id', None)
            if a is not None and b is not None and a != b:
                continue
            if sample is None:
                stations = np.arange(0., furniture._arclen(p)[-1], 5.)
                sample, tangent = furniture._at(p, stations)
            at, foot, direction, _, distance = rampmerges.project(q, sample)
            offset = foot[:, :2] - sample[:, :2]
            side = (tangent[:, 0] * offset[:, 1] - tangent[:, 1] * offset[:, 0]) * sp.dir
            ok = ((distance <= max_spacing) & (at >= 0.) & (at <= furniture._arclen(q)[-1])
                  & ((side < 0.) if left_hand else (side > 0.))
                  & (dnp.vecdot(tangent, direction) * sp.dir * other.dir < -.93))
            if sample.shape[1] >= 3 and foot.shape[1] >= 3:
                ok &= np.abs(foot[:, 2] - sample[:, 2]) < max_step
            for start, end in np.flatnonzero(np.diff(np.r_[False, ok, False])).reshape(-1, 2):
                if stations[end-1] - stations[start] >= min_run:
                    width = float(distance[start:end].min())
                    for key in (fid, oid):
                        found[key] = min(found.get(key, max_spacing), width)
    return found


def reserve_offset(width, lanes, forward, reserved, left_hand=False):
    """Signed distance left of geometry. Reverse source or driving side to mirror it."""
    return (-1. if left_hand else 1.) * (forward - .5 * lanes) * (width - reserved) / lanes


def spine_ends(runs):
    """Connect the physical separator ends, including reversed geometry and ground/deck seams."""
    from collections import defaultdict
    bins = defaultdict(list)
    joins = defaultdict(set)
    for i, (fid, sp, line, deck) in enumerate(runs):
        for end in (0, -1):
            p = line[end]
            axis = line[1 if not end else -2, :2] - p[:2]
            axis = axis / max(1e-8, dnp.norm(axis))
            x, y = np.floor(p[:2]).astype(int)
            for u in range(x-1, x+2):
                for v in range(y-1, y+2):
                    for k, side, q, tangent in bins.get((u, v), ()):
                        if i == k or dnp.norm(q[:2]-p[:2]) >= .4 or dnp.vecdot(axis, tangent) > -.88:
                            continue
                        key, other, _, raised = runs[k]
                        if fid != key and not getattr(sp, 'end_nodes', set()).intersection(getattr(other, 'end_nodes', ())):
                            continue
                        # Same-source abutments can change support from raw
                        # terrain to the final deck at the same exact station.
                        if (fid != key or deck == raised) and abs(p[2]-q[2]) > .6:
                            continue
                        joins[i, end].add(key)
                        joins[k, side].add(fid)
            bins[x, y].append((i, end, p, axis))
    return joins


def access_hits(probes, obstacles, margin):
    """Check a module's ends and centre at the actual crossing height, even on sloping decks."""
    hits = np.zeros(len(probes), bool)
    lo, hi = probes[:, :2].min(0), probes[:, :2].max(0)
    for path, radius in obstacles:
        radius += margin
        if (len(path) < 2 or (path[:, :2].max(0) < lo-radius).any()
                or (path[:, :2].min(0) > hi+radius).any()):
            continue
        along, _, _, _, distance = rampmerges.project(path[:, :2], probes[:, :2])
        dz = dnp.interp(along, furniture._arclen(path), path[:, 2]) - probes[:, 2]
        hits |= (distance <= radius) & (np.abs(dz) < 2.)
    return hits.reshape(-1, 3).any(1)

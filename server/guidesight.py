"""Continuous approach visibility for guide panels.

Metres, ENU. Screen each complete rectangle from each approaching lane.
This is a conservative placement test, not a font or cab simulation.
A short source with no obstruction remains eligible but is explicitly
distinguished from a verified reading window.
"""
import numpy as np

import dnp
import fast
import furniture


def rectangles(sign, thickness=0.):
    if not all(k in sign for k in ('travel', 'centre', 'bottom')):
        return []
    x, y = sign['travel']
    right = np.array([y, -x])
    centre = np.asarray(sign['centre'][:2])
    bottom = float(sign['bottom'])
    spans = []
    for p in sign.get('panels') or [sign]:
        if not p.get('width') or not p.get('height'):
            continue
        mid = centre + right * p.get('offset', 0.)
        half = right * (.5 * p['width'])
        spans.append([*(mid-half), *(mid+half), thickness, bottom, bottom+p['height']])
    return spans


def _obstacles(chunks, previous, sign, xy, road_z):
    solids, kinds = [], []
    lo = np.minimum(xy.min(axis=0), sign['centre'][:2])-15.
    hi = np.maximum(xy.max(axis=0), sign['centre'][:2])+15.
    for chunk in chunks:
        for pier in chunk.get('sight_piers', ()):
            if np.all(lo <= pier[:2]) and np.all(hi >= pier[:2]):
                solids.append(pier)
                kinds.append('pier')
        if not chunk.get('deck'):
            continue
        bounds = chunk.get('_sign_bounds')
        if bounds and (lo[0] > bounds[2] or lo[1] > bounds[3] or hi[0] < bounds[0] or hi[1] < bounds[1]):
            continue
        # Raw sign-stream ribbons come from a projection at sea level.
        # Never mistake that datum for a solved overpass altitude.
        raw = 'bridge_road' in chunk and not chunk.get('sight_profiles')
        ribbons = chunk.get('sight_profiles') or ((chunk['n'], chunk['w']),)
        for points, width in ribbons:
            line = np.asarray(points, float)
            half = .5*width + .35
            a, b = line[:-1], line[1:]
            hit = (np.all(np.minimum(a[:, :2], b[:, :2]) <= hi+half, axis=1)
                   & np.all(np.maximum(a[:, :2], b[:, :2]) >= lo-half, axis=1))
            for i in np.flatnonzero(hit):
                p, q = a[i], b[i]
                vec = q[:2]-p[:2]
                length = dnp.norm(vec)
                if length < .01 or (length < 1. and width < 1.):
                    continue
                if (sign.get('fr_deck') and abs(dnp.dot(vec, sign['travel'])) >= .82*length
                        and len(p) >= 3 and min(p[2], q[2])-4. < road_z < max(p[2], q[2])+4.):
                    continue
                if raw or len(p) < 3:
                    if abs(dnp.dot(vec, sign['travel'])) >= .92*length:
                        continue
                    # Screening envelope for a crossing with no height
                    # solve. Retain its lower confidence in diagnostics.
                    z0, z1 = road_z+4.2, road_z+9.5
                    kind = 'unprofiled crossing'
                else:
                    z0, z1 = min(p[2], q[2])-1.8, max(p[2], q[2])+1.35
                    kind = 'deck'
                solids.append([*p[:2], *q[:2], half, z0, z1])
                kinds.append(kind)
    for other in previous:
        if other.get('fr_unplaced') or 'centre' not in other:
            continue
        point = other['centre'][:2]
        if np.any(lo > point) or np.any(hi < point):
            continue
        for panel in rectangles(other, .23):
            solids.append(panel)
            kinds.append('sign')
    return solids, kinds


def readable(frame, elev, sign, path, at, speed, lanes, lead, chunks, previous=(), *, trace=None):
    """Test 1.2 m car eyes every quarter second. A two-second uninterrupted
    view must finish at least two seconds before the diverge. These times
    are simulator thresholds. Geometric blockers use the full face pyramid.
    """
    faces = rectangles(sign)
    if not faces or path is None or len(path) < 2:
        sign['fr_sight'] = dict(status='missing geometry', seconds=0.)
        return False
    speed = np.clip(float(speed or 110.), 30., 130.) / 3.6
    lanes = max(1, min(8, int(lanes or 2)))
    near = max(22., speed*2. - lead)
    far = min(float(at), min(190., max(85., speed*5.5)))
    if far <= near:
        sign['fr_sight'] = dict(status='short approach', seconds=0.)
        return True
    step = speed*.25
    distances = np.arange(near, far+.001, step)
    xy, heading = furniture._at(np.asarray(path)[:, :2], at-distances)
    if sign.get('fr_deck'):
        # Do not sample valley terrain for a deck-borne driver.
        heights = np.full(len(xy), sign['centre'][2])
    else:
        import frsignshoulder
        heights = frsignshoulder._heights(frame, elev, xy)
    if not np.isfinite(heights).all():
        sign['fr_sight'] = dict(status='invalid elevation', seconds=0.)
        return False
    offsets = (np.arange(lanes)-.5*(lanes-1))*3.5
    right = np.column_stack((heading[:, 1], -heading[:, 0]))
    eyes = np.empty((len(xy), lanes, 5))
    eyes[:, :, :2] = xy[:, None, :] + offsets[None, :, None]*right[:, None, :]
    eyes[:, :, 2] = heights[:, None]+1.2
    eyes[:, :, 3:] = heading[:, None, :]
    solids, kinds = _obstacles(chunks, previous, sign, xy, sign['centre'][2])
    # Transverse sections of the sampled approach catch crests above
    # the eye-to-panel line without filling the valley under an overpass.
    slope = heights-np.minimum.accumulate(heights[::-1])[::-1]
    for i in np.flatnonzero(slope > .75):
        d = right[i]*(1.75*lanes+.5)
        solids.append([*(xy[i]-d), *(xy[i]+d), step*.45, heights[i]-50., heights[i]+.12])
        kinds.append('crest')
    blocked = np.array(fast._ef.guide_sight(eyes.reshape(-1, 5).tolist(), faces, solids)).reshape(-1, lanes)
    clear = ~np.any(blocked, axis=1)
    edges = np.diff(np.r_[False, clear, False].astype(np.int8))
    runs = np.flatnonzero(edges == -1)-np.flatnonzero(edges == 1)
    seconds = max(0., (int(runs.max(initial=0))-1)*.25)
    blockers = ['off-axis' if code == 1 else kinds[code-2] for code in np.unique(blocked) if code]
    short = not blockers and seconds < 2.
    sign['fr_sight'] = dict(status='short approach' if short else 'clear' if seconds >= 2. else 'blocked',
                            seconds=seconds, lanes=lanes, obstructions=sorted(set(blockers)))
    if trace is not None:
        trace.extend((float(d), row.tolist()) for d, row in zip(distances, blocked))
    return short or seconds >= 2.

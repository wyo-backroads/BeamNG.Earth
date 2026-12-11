"""Terrain clearance for exposed pavement leading into shallow underpasses."""

import math

import numpy as np


MAX_COVER_M = 180.
FULL_APPROACH_M = 52.
END_BLEND_M = 12.
SIDE_BLEND_M = 2.5
LEVEL_SEPARATION_M = 2.
PORTAL_JOIN_M = 1.5
SUPPORT_END_M = 5.
VEHICLE_ROADS = frozenset(('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'residential', 'unclassified',
                           'living_street', 'service', 'motorway_link', 'trunk_link', 'primary_link',
                           'secondary_link', 'tertiary_link'))


def _arc(line):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))]


def _continued(p, into, rows):
    for line in rows:
        if np.linalg.norm(line[-1, :2] - p) < np.linalg.norm(line[0, :2] - p):
            line = line[::-1]
        direction = line[1, :2] - line[0, :2]
        if (np.linalg.norm(line[0, :2] - p) <= PORTAL_JOIN_M
                and np.dot(direction, into) > .65 * np.linalg.norm(direction) * np.linalg.norm(into)):
            yield line


def approach_profiles(frame, cells, tunnels, parts, box, elevate, *, upper=False, motorway_portals=False):
    """Use a covered bore's own continuation to hold only its exposed approach at the paved profile."""
    from mapgeom import enu_xy
    from roadmesh import TUNNEL_H
    from roads import _tunnel_road, clip_polyline, densify, ground_parts, road_specs

    reach = FULL_APPROACH_M + END_BLEND_M
    lo, hi = np.asarray(box[:2]) - reach - 8., np.asarray(box[2:]) + reach + 8.
    mouths = []
    for fid, spec, xy, z, _ in parts:
        full_portal = motorway_portals and spec.cls == "motorway"
        if (spec.cls not in VEHICLE_ROADS or len(xy) < 2 or not np.isfinite(z).all()
                or (not full_portal and (tunnels.heights.get(fid, TUNNEL_H) >= TUNNEL_H - .05
                                         or _arc(xy)[-1] > MAX_COVER_M))):
            continue
        for i, is_mouth in zip((0, -1), tunnels.mouths.get(fid, (True, True))):
            if is_mouth and np.all(lo <= xy[i]) and np.all(xy[i] <= hi):
                near_i = 1 if i == 0 else -2
                mouths.append((_tunnel_road(fid), spec, xy[i], xy[i] - xy[near_i], z[i]))
    if not mouths:
        return [], []
    vicinity = np.array([p for _, _, p, _, _ in mouths])
    local_lo, local_hi = np.maximum(lo, vicinity.min(0) - reach - 12.), np.minimum(hi, vicinity.max(0) + reach + 12.)
    opened = {}
    for fid, spec, xy, z, _ in tunnels.open_parts(cells, (*local_lo, *local_hi)):
        if len(xy) >= 2 and np.isfinite(z).all():
            opened.setdefault(_tunnel_road(fid), []).append(np.column_stack((xy, z)))

    mapped = {}
    for feats in cells:
        if feats is None or not len(feats):
            continue
        boxes = feats.boxes(frame)
        near = np.flatnonzero(((boxes[:, :2] <= local_hi) & (boxes[:, 2:] >= local_lo)).all(axis=1))
        specs = road_specs(feats)
        for i in near:
            fid, spec = str(feats.ids[i]), specs[i]
            if fid in mapped or spec is None or spec.cls not in VEHICLE_ROADS:
                continue
            lines = [np.column_stack(enu_xy(feats, frame, line)) for line in ground_parts(feats, i) if len(line) >= 2]
            if lines:
                mapped[fid] = (spec, lines)

    def sample(line):
        line = densify(np.column_stack((line[:, :2], np.zeros(len(line)))), spacing=2.)
        lat, lon, _ = frame.enu_to_geodetic(*line[:, :2].T, 0.)
        line[:, 2] = frame.geodetic_to_enu(lat, lon, elevate(lat, lon))[2]
        return line

    found, own = [], set()
    for fid, spec, p, direction, z in mouths:
        start = np.r_[p, z][None]
        continuation = next(_continued(p, direction, opened.get(fid, ())), None)
        if continuation is not None:
            start = np.vstack((start, continuation[1:]))
            direction = continuation[-1, :2] - continuation[-2, :2]
            p = continuation[-1, :2]
        source = mapped.get(fid)
        same_road = list(_continued(p, direction, source[1] if source is not None else ()))
        # A separate ground feature can continue the bore when it has the same road class, joins its exact end,
        # and has independently graded pavement at the tunnel floor.
        candidates = [(fid, line) for line in same_road]
        if not candidates:
            candidates = [(other, line) for other, (sp, lines) in mapped.items() if sp.cls == spec.cls
                          for line in _continued(p, direction, lines)]
        for other, line in candidates:
            sampled = sample(line)
            if abs(sampled[0, 2] - start[-1, 2]) > .75:
                continue
            axis = np.vstack((start, sampled[1:]))
            station = _arc(axis)
            last = min(reach, station[-1])
            if last < 3.:
                continue
            use = station < last
            end = np.array([np.interp(last, station, axis[:, i]) for i in range(3)])
            found.append((spec.width / 2., np.vstack((axis[use], end))))
            own.update((fid, other))
            break
    if not found or not upper:
        return found, []
    axes = np.concatenate([axis[:, :2] for _, axis in found])
    margin = max(half for half, _ in found) + 8.
    lo, hi = axes.min(0) - margin, axes.max(0) + margin
    near_roads = [(spec, piece) for fid, (spec, lines) in mapped.items() if fid not in own for line in lines
                  for piece in clip_polyline(line, *(lo - spec.width / 2.), *(hi + spec.width / 2.))]
    higher = [(spec, densify(np.column_stack((p, np.zeros(len(p)))), spacing=2.)) for spec, p in near_roads]
    if higher:
        xy = np.concatenate([p for _, p in higher])[:, :2]
        lat, lon, _ = frame.enu_to_geodetic(*xy.T, 0.)
        z = np.asarray(frame.geodetic_to_enu(lat, lon, elevate(lat, lon))[2])
        at = 0
        for _, line in higher:
            line[:, 2] = z[at:at + len(line)]
            at += len(line)
    return found, higher


def project(line, xy, *, signed=False):
    """Closest sampled station, offset and height; station extends past the sweep's real ends."""
    a, b = line[:-1], line[1:]
    ab = b[:, :2] - a[:, :2]
    squared = np.maximum((ab * ab).sum(1), 1e-12)
    p = np.asarray(xy)[:, None, :2] - a[:, :2]
    raw = (p * ab).sum(2) / squared
    limits = np.clip(raw, 0., 1.)
    d2 = ((p - limits[..., None] * ab) ** 2).sum(2)
    i = np.arange(len(xy))
    j = d2.argmin(axis=1)
    t = limits[i, j]
    along = np.where(((j == 0) & (raw[i, j] < 0.)) | ((j == len(a)-1) & (raw[i, j] > 1.)), raw[i, j], t)
    s = _arc(line)
    distance = np.sqrt(d2[i, j])
    if signed:
        distance *= np.sign(ab[j, 0] * p[i, j, 1] - ab[j, 1] * p[i, j, 0])
    return s[j] + along * np.diff(s)[j], distance, a[j, 2] + t * (b[j, 2] - a[j, 2])


def clear_ground(x, y, heights, approaches, square, guarded=()):
    """Keep every terrain triangle supporting the lower pavement close to its longitudinal profile."""
    original = result = np.asarray(heights, np.float64)
    for half, line in approaches:
        flat = half + math.sqrt(2.) * square + .05
        reach = flat + SIDE_BLEND_M
        lower, upper = line[:, :2].min(0) - reach, line[:, :2].max(0) + reach
        idx = np.flatnonzero((x >= lower[0]) & (x <= upper[0]) & (y >= lower[1]) & (y <= upper[1]))
        if not len(idx):
            continue
        xy = np.column_stack((x[idx], y[idx]))
        station, distance, pavement = project(line, xy)
        end = _arc(line)[-1]
        t = np.clip((end - station) / min(END_BLEND_M, end / 2.), 0., 1.)
        side = np.clip((reach - distance) / SIDE_BLEND_M, 0., 1.)
        strength = t * t * (3. - 2. * t) * side * side * (3. - 2. * side)
        strength[station < 0.] = 0.              # Keep the covered roof and the tunnel's own inner mouth.
        drop = np.maximum(0., original[idx] - pavement - .015 - .55 * np.maximum(0., distance - flat))
        for width, other in guarded:
            lo, hi = other[:, :2].min(0) - width, other[:, :2].max(0) + width
            local = np.flatnonzero((strength * drop > 0.) & (xy >= lo).all(axis=1) & (xy <= hi).all(axis=1))
            if len(local):
                _, offset, upper_z = project(other, xy[local])
                protect = (offset < width) & (upper_z - pavement[local] >= LEVEL_SEPARATION_M)
                strength[local[protect]] = 0.     # An unmodeled upper crossing still needs its own existing ground.
        if np.any(strength * drop > 0.):
            if result is original:
                result = result.copy()
            result[idx] = np.minimum(result[idx], original[idx] - strength * drop)
    return result


def is_crossing(axis, left, right):
    """A strip spanning opposite sides of the lower centreline is not a side approach."""
    s0, d0, z0 = project(axis, left[:, :2], signed=True)
    s1, d1, z1 = project(axis, right[:, :2], signed=True)
    within = (np.minimum(s0, s1) <= _arc(axis)[-1] + .5) & (np.maximum(s0, s1) >= -.5)
    above = np.minimum(left[:, 2] - z0, right[:, 2] - z1) >= LEVEL_SEPARATION_M
    crosses_here = within & above & (d0 * d1 <= 0.)
    crosses_between = ((within[:-1] | within[1:]) & above[:-1] & above[1:]
                       & ((d0[:-1] * d0[1:] < 0.) | (d1[:-1] * d1[1:] < 0.)))
    return bool(crosses_here.any() or crosses_between.any())


def crossing_roads(approaches, nearby):
    from roads import offset_polyline

    guarded = []
    for spec, line in nearby:
        half = spec.width / 2.
        left, right = offset_polyline(line, half), offset_polyline(line, -half)
        if any(is_crossing(axis, left, right) for _, axis in approaches):
            guarded.append((half, line))
    return guarded


def upper_supports(approaches, nearby, box, square):
    """Independent slabs for upper approach pavement whose terrain also forms the lower roadway's cut."""
    from roads import clip_polyline, look_of, offset_polyline

    faces, walls = [], []
    for spec, line in nearby:
        station = _arc(line)
        left = offset_polyline(line, spec.width / 2.)
        right = offset_polyline(line, -spec.width / 2.)
        if any(is_crossing(axis, left, right) for _, axis in approaches):
            continue
        for half, axis in approaches:
            hit = np.zeros(len(line), bool)
            end = _arc(axis)[-1]
            clearance = half + math.sqrt(2.) * square + SIDE_BLEND_M
            for edge in (left, line, right):
                s, d, z = project(axis, edge[:, :2])
                hit |= (s >= 0.) & (s <= end) & (d <= clearance) & (edge[:, 2] - z >= LEVEL_SEPARATION_M)
            if not hit.any():
                continue
            selected = np.flatnonzero(hit)
            pad = (station >= station[selected[0]] - SUPPORT_END_M) & (station <= station[selected[-1]] + SUPPORT_END_M)
            if pad.sum() < 2:
                continue
            surface = line[pad]
            for tile_line in clip_polyline(surface, *box):
                if len(tile_line) < 2:
                    continue
                boundaries = [offset_polyline(tile_line, distance) for distance in (spec.width / 2., -spec.width / 2.)]
                # The side road can be wider in the map than the terrace retaining it. Keep the apron out of
                # the exposed lower road clearance even when the two nominal carriageway widths overlap.
                goal = half + .45
                shifts = []
                for edge, far in zip(boundaries, boundaries[::-1]):
                    s, d, _ = project(axis, edge[:, :2])
                    _, d_far, _ = project(axis, far[:, :2])
                    inside = (s >= -1.) & (s <= end + 1.) & (d < goal)
                    move = np.zeros(len(edge))
                    move[inside] = np.clip((goal - d[inside]) / np.maximum(d_far[inside] - d[inside], .01), 0., 1.)
                    shifted = edge.copy()
                    shifted[:, :2] += move[:, None] * (far[:, :2] - edge[:, :2])
                    shifts.append(shifted)
                boundaries = shifts
                points = np.concatenate(boundaries)
                count = len(tile_line)
                i = np.arange(count - 1)
                triangles = np.r_[np.column_stack((i, i + count, i + 1)),
                                  np.column_stack((i + 1, i + count, i + count + 1))]
                faces.append({**look_of(spec), 'n': [], 'tri': True, 'xy': points[:, :2], 'T': triangles,
                              'uv': points[:, :2] / 8., 'deck_z': points[:, 2], 'deck_depth': .35})
                for edge in boundaries:
                    s, d, lower = project(axis, edge[:, :2])
                    if not half - 1.6 <= np.median(d) <= half + 2.7:
                        continue
                    toward = tile_line[:, :2] - edge[:, :2]
                    toward /= np.maximum(np.linalg.norm(toward, axis=1), 1e-9)[:, None]
                    # A mapped slip lane can slightly overhang the lower cut. Its wall belongs outside the lower road.
                    base = edge[:, :2] + np.maximum(0., half + .32 - d)[:, None] * toward
                    s, d, lower = project(axis, base)
                    lower_side = edge[:, 2] - lower > 1.15
                    valid = (s >= 0.) & (s <= end) & lower_side & (d >= half + .16) & (d <= half + 3.4)
                    bounds = np.r_[0, np.flatnonzero(valid[1:] != valid[:-1]) + 1, len(valid)]
                    for a, b in zip(bounds[:-1], bounds[1:]):
                        if b - a < 2 or not valid[a]:
                            continue
                        p = slice(a, b)
                        walls.append({'base': base[p], 'top': edge[p, 2] - .02, 'foot': lower[p] - .25,
                                      'toward': -toward[p], 'thick': np.full(b - a, .42), 'concrete': True})
            break
    return faces, walls


def marking_runs(line, faces):
    """Keep a lane marking on its upper asphalt instead of allowing it to drape onto the lower road."""
    from roads import densify

    lo, hi = line[:, :2].min(0), line[:, :2].max(0)
    faces = [face for face in faces if (face['xy'].min(0) <= hi).all() and (face['xy'].max(0) >= lo).all()]
    if not faces:
        return [(line, False)]
    original = line
    line = densify(line, spacing=.6)
    fixed = np.zeros(len(line), bool)
    for face in faces:
        points = np.column_stack((face['xy'], face['deck_z']))
        local = np.flatnonzero((line[:, :2] >= points[:, :2].min(0)).all(axis=1)
                               & (line[:, :2] <= points[:, :2].max(0)).all(axis=1))
        if not len(local):
            continue
        a, b, c = points[face['T']].transpose(1, 0, 2)
        u, v = b - a, c - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        use = np.abs(det) > 1e-10
        for i in local:
            dx, dy = (line[i, :2] - a[:, :2]).T
            p = (dx * v[:, 1] - dy * v[:, 0]) / np.where(use, det, 1.)
            q = (u[:, 0] * dy - u[:, 1] * dx) / np.where(use, det, 1.)
            z = a[:, 2] + p * u[:, 2] + q * v[:, 2]
            good = use & (p >= -.01) & (q >= -.01) & (p + q <= 1.01) & (np.abs(z - line[i, 2]) < .65)
            if good.any():
                line[i, 2] = z[good][np.argmin(np.abs(z[good] - line[i, 2]))]
                fixed[i] = True
    fixed = fixed[:-1] & fixed[1:]
    if not fixed.any():
        return [(original, False)]
    ends = np.r_[0, np.flatnonzero(fixed[1:] != fixed[:-1]) + 1, len(fixed)]
    return [(line[a:b+1], bool(fixed[a])) for a, b in zip(ends[:-1], ends[1:])]


def deck_marking(look, width, line):
    """Draw paint on the retained pavement's top triangles, with no ground or collision copy."""
    from roads import offset_polyline

    left, right = (offset_polyline(line, sign * width / 2.) for sign in (1., -1.))
    points = np.concatenate((left, right))
    count = len(line)
    p = np.arange(count - 1)
    arc = _arc(line) / float(look.get('tl') or 10.)
    triangles = np.r_[np.column_stack((p, p + count, p + 1)), np.column_stack((p + 1, p + count, p + count + 1))]
    return {**look, 'n': [], 'tri': True, 'rs_mark': True, 'xy': points[:, :2], 'T': triangles,
            'uv': np.column_stack((np.repeat((0., 1.), count), np.tile(arc, 2))), 'deck_z': points[:, 2]}


def retain_mouth_holes(mask, marginal, parts, tunnels, others, frame, square, elevate):
    """Keep the mouth's hole where a separate higher road only brushes the corner of a terrain square."""
    from roadmesh import TUNNEL_H, TUNNEL_SHOULDER
    from roads import HOLE_ROAD_MARGIN, LOW_HOLE_M

    origin = np.array([p for _, _, p, _ in marginal], np.float64)
    centres = np.array([p for _, _, _, p in marginal], np.float64)
    roof = np.full(len(centres), -np.inf)
    for fid, spec, xy, z, _ in parts:
        height = tunnels.heights.get(fid, TUNNEL_H)
        if height >= TUNNEL_H - .05 or len(xy) < 2 or not np.isfinite(z).all():
            continue
        line = np.column_stack((xy, z))
        s, d, floor = project(line, centres)
        end = _arc(line)[-1]
        m0, m1 = tunnels.mouths.get(fid, (True, True))
        reach = LOW_HOLE_M + math.sqrt(2.) * square
        mouth = ((m0 & (s >= 0.) & (s <= reach)) | (m1 & (s <= end) & (s >= end - reach)))
        inside = mouth & (d <= spec.width / 2. + TUNNEL_SHOULDER)
        roof[inside] = np.maximum(roof[inside], floor[inside] + height)
    keepable = np.flatnonzero(np.isfinite(roof))
    if not len(keepable):
        return
    keep = np.full(len(centres), np.inf)
    owners, probes = [], []
    for _, half, line in others:
        reach = half + HOLE_ROAD_MARGIN
        lo, hi = line.min(0) - reach, line.max(0) + reach
        hit = keepable[((origin[keepable] >= lo) & (origin[keepable] <= hi)).all(axis=1)]
        if not len(hit):
            continue
        a, ab = line[:-1], np.diff(line, axis=0)
        t = np.clip(((origin[hit, None] - a) * ab).sum(2) / np.maximum((ab * ab).sum(1), 1e-12), 0., 1.)
        q = a + t[..., None] * ab
        d = np.linalg.norm(origin[hit, None] - q, axis=2)
        j = d.argmin(axis=1)
        k = np.flatnonzero(d.min(axis=1) <= reach)
        owners.extend(hit[k])
        probes.extend(q[k, j[k]])
    if not probes:
        return
    lat, lon, _ = frame.enu_to_geodetic(*np.asarray(probes).T, 0.)
    z = frame.geodetic_to_enu(lat, lon, elevate(lat, lon))[2]
    np.minimum.at(keep, owners, z)
    for i in np.flatnonzero(np.isfinite(keep) & (keep > roof + .3) & np.isfinite(roof)):
        y, x, _, _ = marginal[i]
        mask[y, x] = True

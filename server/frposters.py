"""Place French pavement poster panels along town streets with room to walk."""

import hashlib
import math

import numpy as np

import geotiles
import signplacement


VERSION = 'fr-posters-4'
POSTERS = ('fr_poster_bottes', 'fr_poster_football', 'fr_poster_marche',
           'fr_poster_maquillage', 'fr_poster_chamonix', 'fr_poster_vivace')
ROAD_CLASSES = ('primary', 'secondary', 'tertiary', 'trunk')
PANEL_HEIGHT = 2.36
HALF_WIDTH, HALF_DEPTH = .62, .12
BASE_HALF_WIDTH, BASE_HALF_DEPTH = .14, .11
MAX_BACK_OVERHANG = .42
WALKWAY = 1.65
WALK_MIN = 2.10
SPACING_M = 160.
COLLECTOR_SPACING_M = 205.
MIN_SEPARATION_M = 35.
SITE_RETRIES_M = np.array([8., -8., 16., -16.])
TILE_LIMIT = 2


def _stations(frame, ident, xy, box, spacing=SPACING_M, halo=14.):
    """Use geographic stations so splitting a way at a tile or a rebase keeps its furniture."""
    lat, lon, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
    along_east = abs(xy[-1, 0] - xy[0, 0]) > abs(xy[-1, 1] - xy[0, 1])
    metres_per_degree = 111132. * (math.cos(math.radians(round(float(lat[0])))) if along_east else 1.)
    coordinate = (np.asarray(lon) if along_east else np.asarray(lat)) * metres_per_degree
    digest = hashlib.blake2s(str(ident).split('~', 1)[0].encode(), digest_size=4).digest()
    start = int.from_bytes(digest, 'little') % int(spacing)
    lo, hi = np.asarray(box[:2]) - halo, np.asarray(box[2:]) + halo
    for i, (a, b) in enumerate(zip(coordinate[:-1], coordinate[1:])):
        p, q = xy[i:i+2]
        if b == a or np.any(np.maximum(p, q) < lo) or np.any(np.minimum(p, q) > hi):
            continue
        step = math.hypot(*(q-p))
        if step < .05:
            continue
        for k in range(math.ceil((min(a, b)-start)/spacing), math.ceil((max(a, b)-start)/spacing)):
            t = (start + k * spacing - a) / (b-a)
            point = p + t * (q-p)
            if 0. <= t <= 1. and np.all(lo <= point) and np.all(point <= hi):
                yield point, (q-p)/step, k + start


def _slabs(walks):
    import furniture
    import sidewalks

    for walk in walks:
        if ('pts' not in walk or 'corner' in walk or walk.get('median') or walk.get('roundabout_curb')
                or walk.get('fid') == 'island'
                or len(walk['pts']) < 2 or walk.get('w', 0.) < WALK_MIN):
            continue
        curb, back = sidewalks._slab_edges(walk)
        ring = signplacement.ring_of(np.vstack((curb, back[::-1])))
        if ring is None:
            continue
        gaps = (*walk.get('drives', ()), *walk.get('ramps', ()))
        yield (curb, back, ring, gaps, float(walk.get('height', walk.get('h', sidewalks.CURB_H))),
               ring.min(axis=0), ring.max(axis=0), furniture._arclen(curb)[-1])


def _rectangle(point, a, b):
    return np.array([point-a-b, point+a-b, point+a+b, point-a+b])


def _traffic_site(outer, outward, direction, depth, half_width, half_depth, walkway):
    # The model's two printed sides have ±Y normals. Place its local X axis
    # across the road so drivers in either direction approach a printed face.
    across = np.array([-direction[1], direction[0]])
    if across @ outward < 0.:
        across = -across
    walk_axis = np.array([outward[1], -outward[0]])
    span = abs(across @ outward) * half_width + abs(direction @ outward) * half_depth
    along = abs(across @ walk_axis) * half_width + abs(direction @ walk_axis) * half_depth
    setback = min(span + .15, depth - span - walkway - .01)
    if setback < span - MAX_BACK_OVERHANG:
        return None
    point = outer - setback * outward
    footprint = _rectangle(point, direction * half_depth, across * half_width)
    support = _rectangle(point, direction * BASE_HALF_DEPTH, across * BASE_HALF_WIDTH)
    path_centre = point - (span + walkway / 2.) * outward
    path = _rectangle(path_centre, walk_axis * along, outward * (walkway / 2.))
    passage = _rectangle(point - walkway / 2. * outward, walk_axis * along,
                         outward * (span + walkway / 2.))
    samples = np.vstack((path, support, (path + np.roll(path, 1, axis=0)) / 2.))
    return point, across, footprint, passage, samples


def _sites(road, direction, width, slabs, *, half_width=HALF_WIDTH, half_depth=HALF_DEPTH,
           walkway=WALKWAY, face_traffic=False):
    import furniture

    for curb, back, ring, gaps, lift, low, high, end in slabs:
        if np.any(road < low - width - 7.) or np.any(road > high + width + 7.):
            continue
        s = furniture._project(curb, road[None])
        (edge,), (axis,) = furniture._at(curb, s)
        distance = math.hypot(*(edge-road))
        if not width - .8 <= distance <= width + 6. or abs(axis @ direction) < .85:
            continue
        # Keep well back from ramp corners, driveways and the actual ends of walk runs.
        if not 2.5 <= s[0] <= end - 2.5 or any(a-3. <= s[0] <= b+3. for a, b in gaps):
            continue
        (outer,), _ = furniture._at(back, furniture._project(back, edge[None]))
        normal = outer - edge
        depth = math.hypot(*normal)
        if depth < WALK_MIN:
            continue
        outward = normal / depth
        if face_traffic:
            site = _traffic_site(outer, outward, direction, depth, half_width, half_depth, walkway)
            if site is not None:
                point, panel_axis, footprint, passage, samples = site
                # Only the upper panel may project slightly beyond the back
                # edge. Its full envelope still goes through the site checks.
                if all(signplacement.inside(sample, ring) for sample in samples):
                    yield point, panel_axis, footprint, passage, lift
            continue
        point = outer - (half_depth + .15) * outward
        if np.array([-axis[1], axis[0]]) @ outward < 0.:
            axis = -axis                  # the front face looks toward the street
        tangent = axis * half_width
        across = outward * half_depth
        footprint = np.array([point-tangent-across, point+tangent-across,
                              point+tangent+across, point-tangent+across])
        passage = footprint.copy()
        passage[:2] -= walkway * outward
        samples = np.vstack((passage, (passage + np.roll(passage, 1, axis=0)) / 2.))
        if all(signplacement.inside(sample, ring) for sample in samples):
            yield point, axis, footprint, passage, lift


def _fit_site(road, direction, index, width, slabs, ground, pavement, obstacles, rails, occupied):
    options = list(_sites(road, direction, width, slabs, face_traffic=True))
    # Both sides use the same order before tile ownership is assigned.
    right = np.array([direction[1], -direction[0]])
    options.sort(key=lambda opt: (round(float((opt[0]-road) @ right), 1), *np.round(opt[0], 2)))
    for point, axis, footprint, passage, lift in options[::1 if index % 2 else -1]:
        if (np.any(np.linalg.norm(occupied-point, axis=1) < 1.9)
                or not obstacles.clear_polygon(passage, .10)
                or not rails.clear_polygon(passage, .10)
                or not pavement.clear_polygon(footprint, .10)
                or not pavement.clear_polygon(passage, 0.)):
            continue
        z = np.asarray(ground(np.vstack((point, footprint))), float)
        if np.isfinite(z).all() and np.ptp(z) <= .23:
            return point, axis, float(z.min()+lift)
    return None


def rows(frame, box, roads, walks, ground, pavement, obstacles=None, occupied=(), *, guardrails=()):
    """One panel per town road station, using the finished sidewalk and its available footway."""
    import furniture
    from frlocaldirections import barrier_context

    majors = [(str(ident), spec, np.asarray(line, float)[:, :2]) for ident, spec, line, _ in roads
              if spec.urban and spec.cls in ROAD_CLASSES and spec.kind in ('paved', 'cobble')
              and not spec.link and len(line) >= 2]
    slabs = list(_slabs(walks)) if majors else []
    if not slabs:
        return []
    obstacles = obstacles or signplacement.Context()
    rails = barrier_context(guardrails)
    occupied = np.asarray(occupied, float).reshape(-1, 2)
    result, selected = [], []
    for ident, spec, xy in sorted(majors, key=lambda item: (ROAD_CLASSES.index(item[1].cls), item[0])):
        spacing = COLLECTOR_SPACING_M if spec.cls == 'tertiary' else SPACING_M
        half = spec.width / 2.
        reach = float(np.max(np.abs(SITE_RETRIES_M))) + half + 7.
        window = np.array([[-reach, -reach], [-reach, reach], [reach, -reach], [reach, reach]])
        for road, direction, index in _stations(frame, ident, xy, box, spacing):
            fit = _fit_site(road, direction, index, half, slabs, ground, pavement, obstacles, rails, occupied)
            # Retrying along a street needs the whole candidate window. Close to a
            # streaming border the original station is shared with the next tile.
            if fit is None and np.all(geotiles.box_owns(box, *(road+window).T)):
                arc = furniture._arclen(xy)
                station = furniture._project(xy, road[None])[0]
                retry = station + SITE_RETRIES_M
                points, directions = furniture._at(xy, retry[(retry > 2.5) & (retry < arc[-1]-2.5)])
                for trial, tangent in zip(points, directions):
                    fit = _fit_site(trial, tangent, index, half, slabs, ground, pavement, obstacles, rails, occupied)
                    if fit is not None:
                        break
            if fit is None:
                continue
            point, axis, z = fit
            if any(math.hypot(*(point-other)) < MIN_SEPARATION_M for other in selected):
                continue
            selected.append(point)
            if not geotiles.box_owns(box, *point):
                continue
            # The artwork's choice is independent of which side of the street wins the station.
            station_key = f'{ident.split("~", 1)[0]}:{index}'.encode()
            choice = int.from_bytes(hashlib.blake2s(station_key, digest_size=4).digest(), 'little')
            group = POSTERS[choice % len(POSTERS)]
            yaw = math.degrees(math.atan2(axis[1], axis[0])) % 360.
            result.append([group, *np.round(point, 2).tolist(), round(z, 2),
                           round(yaw, 1) % 360., 1., PANEL_HEIGHT, .16])
            if len(result) >= TILE_LIMIT:
                return result
    return result

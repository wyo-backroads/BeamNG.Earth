"""Place French pavement poster panels along town streets with room to walk."""

import hashlib
import math

import numpy as np

import geotiles
import signplacement


VERSION = 'fr-posters-2'
POSTERS = ('fr_poster_bottes', 'fr_poster_football', 'fr_poster_marche',
           'fr_poster_maquillage', 'fr_poster_chamonix', 'fr_poster_vivace')
ROAD_CLASSES = ('primary', 'secondary', 'tertiary', 'trunk')
PANEL_HEIGHT = 2.36
HALF_WIDTH, HALF_DEPTH = .62, .12
WALKWAY = 1.65
WALK_MIN = 2.10
SPACING_M = 285.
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


def _sites(road, direction, width, slabs, *, half_width=HALF_WIDTH, half_depth=HALF_DEPTH, walkway=WALKWAY):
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


def rows(frame, box, roads, walks, ground, pavement, obstacles=None, occupied=()):
    """One panel per town road station, using the finished sidewalk and its available footway."""
    majors = [(str(ident), spec, np.asarray(line, float)[:, :2]) for ident, spec, line, _ in roads
              if spec.urban and spec.cls in ROAD_CLASSES and spec.kind in ('paved', 'cobble')
              and not spec.link and len(line) >= 2]
    slabs = list(_slabs(walks)) if majors else []
    if not slabs:
        return []
    obstacles = obstacles or signplacement.Context()
    occupied = np.asarray(occupied, float).reshape(-1, 2)
    result = []
    for ident, spec, xy in sorted(majors, key=lambda item: (ROAD_CLASSES.index(item[1].cls), item[0])):
        for road, direction, index in _stations(frame, ident, xy, box):
            options = list(_sites(road, direction, spec.width / 2., slabs))
            if not options:
                continue
            # Both sides use the same order before tile ownership is assigned.
            right = np.array([direction[1], -direction[0]])
            options.sort(key=lambda opt: (round(float((opt[0]-road) @ right), 1), *np.round(opt[0], 2)))
            for point, axis, footprint, passage, lift in options[::1 if index % 2 else -1]:
                if (any(math.hypot(*(point-old[1:3])) < 35. for old in result)
                        or np.any(np.linalg.norm(occupied-point, axis=1) < 1.9)
                        or not obstacles.clear_polygon(passage, .10)
                        or not pavement.clear_polygon(passage, .10)):
                    continue
                z = np.asarray(ground(np.vstack((point, footprint))), float)
                if not np.isfinite(z).all() or np.ptp(z) > .23:
                    continue
                if geotiles.box_owns(box, *point):
                    # The artwork's choice is independent of which side of the street wins the station.
                    station = f'{ident.split("~", 1)[0]}:{index}'.encode()
                    choice = int.from_bytes(hashlib.blake2s(station, digest_size=4).digest(), 'little')
                    group = POSTERS[choice % len(POSTERS)]
                    yaw = math.degrees(math.atan2(axis[1], axis[0])) % 360.
                    result.append([group, *np.round(point, 2).tolist(), round(float(z.min()+lift), 2),
                                   round(yaw, 1) % 360., 1., PANEL_HEIGHT, .16])
                    if len(result) >= TILE_LIMIT:
                        return result
                break
    return result

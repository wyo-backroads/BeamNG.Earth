"""Original equipment at explicitly mapped French playground footprints."""

from dataclasses import dataclass
import math

import numpy as np

import areaprops
import geotiles
import mapgeom


VERSION = '1'
SITE_EDGE = .65
EQUIPMENT_EDGE = .65
MAX_GRADE = .23  # ground spread, in metres, before one of the foundations would be exposed
GEAR_TAGS = {'slide', 'swing', 'swings', 'seesaw', 'springy', 'roundabout', 'climbingframe',
             'climbing_frame', 'playhouse', 'structure', 'sandbox', 'zipwire', 'trampoline', 'balancebeam'}


@dataclass(frozen=True)
class Equipment:
    group: str
    height: float
    use: tuple
    contacts: tuple


SLIDE = Equipment('fr_play_slide', 2.60, (2.8, 6.),
                  ((-.51, -.49), (.51, -.49), (-.51, .49), (.51, .49),
                   (-.33, 1.94), (.33, 1.94), (-.52, -1.38), (.52, -1.38)))
SWINGS = Equipment('fr_play_swings', 2.47, (4.8, 6.1),
                   ((-1.56, -1.04), (-1.56, 1.04), (1.56, -1.04), (1.56, 1.04)))
SEESAW = Equipment('fr_play_seesaw', .91, (4.35, 2.5), ((-1.15, 0.), (0., 0.), (1.15, 0.)))

COLLISION_BOXES = {
    SLIDE.group: (SLIDE.height, ((-.78, -1.43, -.28, .78, 2.31, 2.60),)),
    SWINGS.group: (SWINGS.height, ((-1.69, -1.13, -.29, 1.69, 1.13, 2.47),)),
    SEESAW.group: (SEESAW.height, ((-1.42, -.21, -.26, 1.42, .21, .91),)),
}


def _feature_type(feats, i):
    cls = areaprops._cls(feats, i)
    raw = feats.attrs.get('tags')
    tags = areaprops._tags(feats, i) if raw is not None and 'playground' in str(raw[i]).lower() else {}
    if cls == 'playground' or tags.get('leisure') == 'playground':
        return 'site' if feats.kind[i] == mapgeom.POLYGON else None
    if cls == 'playground_equipment' or tags.get('playground') in GEAR_TAGS:
        return 'gear'
    return None


def _source_features(feats, frame):
    memo = feats.__dict__.setdefault('_fr_playgrounds', {})
    fkey = (frame.lat0, frame.lon0, frame.h0)
    if fkey in memo:
        return memo[fkey]
    result = []
    records = feats.attrs.get('src_record')
    for i in range(len(feats)):
        kind = _feature_type(feats, i)
        if kind is None:
            continue
        record = str(records[i]).split('@', 1)[0] if records is not None else ''
        key = record or str(feats.ids[i])
        if kind == 'site':
            rings = areaprops._rings(feats, frame, i)
            if rings is None:
                continue
            pts, off = rings
        else:
            ring = np.concatenate([ring for part in feats.parts(i) for ring in part], axis=0)
            if not len(ring):
                continue
            pts = np.column_stack(mapgeom.enu_xy(feats, frame, ring))
            off = None
        bounds = (*pts.min(axis=0), *pts.max(axis=0))
        result.append((kind, key, pts, off, bounds))
    if len(memo) >= 2:
        memo.pop(next(iter(memo)))
    memo[fkey] = result
    return result


def _sites(frame, box, md, keys):
    sites, gear = {}, {}
    full_sources = set()
    for layer in ('infrastructure', 'land_use'):
        for feats in areaprops._layers(md, keys, layer):
            for kind, key, pts, off, bounds in _source_features(feats, frame):
                if kind == 'gear':
                    if areaprops._meets(box, bounds, 250.):
                        middle = (np.asarray(bounds[:2]) + bounds[2:]) * .5
                        radius = 1.45 + .5 * math.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1])
                        gear[key] = (*middle, radius)
                    continue
                if layer == 'land_use' and key in full_sources:
                    continue
                if not areaprops._meets(box, bounds) or max(bounds[2] - bounds[0], bounds[3] - bounds[1]) > 240.:
                    continue
                if layer == 'infrastructure':
                    full_sources.add(key)
                # Clipped land-use pieces can share a source identifier. Reserve the same edge margin on either side.
                stamp = (key, *np.round(bounds, 2))
                sites.setdefault(stamp, (key, pts, off, bounds))
    return [sites[k] for k in sorted(sites)], list(gear.values())


def _basis(yaw):
    t = math.radians(yaw)
    c, s = math.cos(t), math.sin(t)
    return np.array(((c, s), (-s, c)))


def _ground(frame, elev, xy, basis, model):
    feet = xy[:, None, :] + np.asarray(model.contacts) @ basis
    heights = areaprops._z(frame, elev, *feet.reshape(-1, 2).T).reshape(len(xy), -1)
    good = np.all(np.isfinite(heights), axis=1) & (np.ptp(heights, axis=1) <= MAX_GRADE)
    return np.where(good, heights.max(axis=1) - .025, np.nan)


def _stations(candidates, center, occupied, basis, size):
    xy = candidates[:, :2]
    xy = xy[np.argsort(np.sum((xy - center) ** 2, axis=1), kind='stable')]
    for pos, other in occupied:
        overlap = np.all(np.abs((xy - pos) @ basis.T) < (size + other) * .5 + EQUIPMENT_EDGE, axis=1)
        xy = xy[~overlap]
    return xy


def _place(frame, elev, xy, model, angle, rotation, clearance):
    for start in range(0, len(xy), 96):
        points = xy[start:start + 96]
        ground = _ground(frame, elev, points, rotation, model)
        for i in np.flatnonzero(np.isfinite(ground)):
            x, y = map(float, points[i])
            row = [model.group, round(x, 2), round(y, 2), round(float(ground[i]), 2), round(angle, 1) % 360.,
                   1., model.height, .15]
            if clearance is None or clearance.clear(row):
                return row, x, y, rotation, np.array(model.use) * .5
    return None


def _layout(frame, elev, site, road_segments, buildings, gear, clearance):
    key, pts, off, bounds = site
    area = areaprops._area(pts, off)
    if not 16. <= area <= 15000.:
        return []
    count = 1 if area < 75. else 2 if area < 135. else 3
    major = (SLIDE, SWINGS) if areaprops._h01(key, 'equipment') < .5 else (SWINGS, SLIDE)
    models = (SEESAW, *major) if area < 39. else (*major, SEESAW)
    # Use the longest mapped edge as a stable alignment. Put the long play envelope along this edge on narrow sites.
    edges = areaprops._ring_edges(pts, off, SITE_EDGE)
    directions = edges[:, 2:4] - edges[:, :2]
    edge = directions[np.argmax(np.sum(directions * directions, axis=1))]
    yaw = math.degrees(math.atan2(edge[1], edge[0])) % 180.
    basis = _basis(yaw)
    center = (np.asarray(bounds[:2]) + bounds[2:]) * .5
    seg = [edges, road_segments]
    for x, y, r in gear:
        if areaprops._meets(bounds, (x, y, x, y), r):
            seg.append(np.array(((x, y, x, y, r),)))
    seg = np.concatenate(seg)
    rows, occupied = [], []
    for model in models:
        # Align the swinging / sliding direction with the longest boundary edge; the seesaw is already long on X.
        turned = model != SEESAW
        size = np.array(model.use[::-1] if turned else model.use)
        angle = (yaw + (90. if turned else 0.) + (180. if areaprops._h01(key, model.group) < .5 else 0.)) % 360.
        rotation = _basis(angle)
        candidates = areaprops._grid(pts, off, yaw, size, (1.15, 1.15), (0, 0), (0., 0.),
                                    SITE_EDGE, seg, buildings, .65, bounds)
        xy = _stations(candidates, center, occupied, basis, size)
        placed = _place(frame, elev, xy, model, angle, rotation, clearance)
        if placed is not None:
            rows.append(placed)
            occupied.append((np.array(placed[1:3]), size))
        if len(rows) == count:
            break
    return rows


def tile_rows(frame, box, md, elev, roads=(), *, existing=(), keys=None, clearance=None):
    """Plan whole playground layouts and return the Forest rows whose centres belong to this French tile."""
    if md is None:
        return []
    if keys is None:
        keys = areaprops._keys_of(frame, (box[0] - 240., box[1] - 240., box[2] + 240., box[3] + 240.))
    sites, gear = _sites(frame, box, md, keys)
    if not sites:
        return []
    buildings = areaprops._buildings(frame, md, keys, box, pad=240.)
    road_segments = areaprops._segments(roads, extra=.70)
    existing_xy = np.asarray([(r[1], r[2]) for r in existing if len(r) >= 3], np.float64).reshape(-1, 2)
    result = []
    for site in sites:
        for row, x, y, basis, half in _layout(frame, elev, site, road_segments, buildings, gear, clearance):
            if not geotiles.box_owns(box, row[1], row[2]):
                continue
            if np.any(np.all(np.abs((existing_xy - (x, y)) @ basis.T) < half + .70, axis=1)):
                continue
            result.append(row)
    return result

"""Ground French benches on their mapped sites and leave room between seats."""

from collections import defaultdict
import math

import numpy as np

import dnp
import geotiles
import mapgeom
import signplacement


HALF = np.array([.94, .31])       # the French model is 1.84 m wide, with room for its feet
GAP_M = .32
AUTO_SEAT_GAP_M = 2.65
SPACING_CELL_M = 3.               # larger than the spacing rule and either footprint diagonal
SNAP_M = 2.5
ROAD_FACING_M = 8.
MAPPED_REACH_M = 30.
INFERRED_GAP_M = 9.
SEAT_GROUP_M = 4.5
SEAT_GROUP_SPAN_M = 14.
CLEARANCE_VERSION = 'fr-bench-roadway-2'
SURFACE_LEVEL_MARGIN_M = 1.15
SEPARATE_LEVEL_M = .60
PARALLEL_FACES = math.cos(math.radians(20.))
PATHS = frozenset(('footway', 'path', 'cycleway', 'steps', 'pedestrian'))
COMPASS = {code: i * 22.5 for i, code in enumerate(
    ('N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'))}


class MappedBenchRow(list):
    """A surveyed seat. Give it priority over guessed scenery before serialization."""


def _yaw(tags):
    raw = str(tags.get('direction', '')).strip().upper()
    try:
        bearing = float(COMPASS.get(raw, raw))
    except ValueError:
        return None
    # OSM bearings start at north, just as the bench's local +Y does.
    return -bearing % 360. if 0. <= bearing <= 360. else None


def _public_areas(frame, layers, box):
    from areaprops import _tags

    result, seen = [], set()
    for feats in layers:
        classes = feats.attrs.get('class')
        if classes is None:
            continue
        bounds = feats.boxes(frame)
        near = np.all(bounds[:, :2] <= box[2:], axis=1) & np.all(bounds[:, 2:] >= box[:2], axis=1)
        pick = near & (feats.kind == mapgeom.POLYGON) & np.isin(classes, ('park', 'plaza', 'pedestrian'))
        for i in np.flatnonzero(pick):
            fid = str(feats.ids[i])
            if fid in seen or (feats.clipped is not None and feats.clipped[i]):
                continue
            tags = _tags(feats, i)
            if tags.get('access') in ('private', 'no') or tags.get('motor_vehicle') in ('yes', 'designated'):
                continue
            for part in feats.parts(i):
                rings = tuple(signplacement.ring_of(np.column_stack(mapgeom.enu_xy(feats, frame, r))) for r in part)
                if not rings or rings[0] is None:
                    continue
                ring = rings[0]
                ends = np.roll(ring, -1, axis=0)
                area = .5 * abs(float(np.sum(ring[:, 0]*ends[:, 1]-ring[:, 1]*ends[:, 0])))
                result.append((area, fid, ring, tuple(r for r in rings[1:] if r is not None), classes[i] == 'park'))
            seen.add(fid)
    return sorted(result, key=lambda r: r[:2])


def _inside(point, ring, holes):
    return signplacement.inside(point, ring) and not any(signplacement.inside(point, h) for h in holes)


def _inward_yaw(point, ring):
    # The smallest enclosing mapped park or square supplies a stable orientation
    # along its closest usable edge. The model faces inside it (+Y in its own frame).
    edges = np.roll(ring, -1, axis=0)-ring
    lengths = dnp.norm(edges, axis=1)
    valid = lengths >= 2.
    if not valid.any():
        return None
    starts, edges, lengths = ring[valid], edges[valid], lengths[valid]
    t = np.clip(np.sum((point-starts)*edges, axis=1)/lengths**2, 0., 1.)
    axis = edges[np.argmin(dnp.norm(point-starts-t[:, None]*edges, axis=1))]
    return math.degrees(math.atan2(*axis[::-1])) % 360.


def _area_yaws(sites, points, explicit):
    """A compact row of untagged seats shares one orientation along the park edge."""
    groups = {}
    for i, site in enumerate(sites):
        if site is not None and explicit[i] is None:
            groups.setdefault(id(site[0]), []).append(i)
    yaws = {}
    for indices in groups.values():
        ring = sites[indices[0]][0]
        remaining = set(indices)
        while remaining:
            start = min(remaining)
            remaining.remove(start)
            group = [start]
            for active in group:
                neighbours = sorted(i for i in remaining if dnp.norm(points[active]-points[i]) <= SEAT_GROUP_M)
                group.extend(neighbours)
                remaining.difference_update(neighbours)
            nearby = points[group]
            if np.ptp(nearby, axis=0).max() <= SEAT_GROUP_SPAN_M:
                yaw = _inward_yaw(nearby.mean(axis=0), ring)
                yaws.update((i, yaw) for i in group)
            else:
                yaws.update((i, _inward_yaw(points[i], ring)) for i in group)
    return yaws


def _axes(yaw):
    a = math.radians(yaw)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, s], [-s, c]])


def _seat_cell(point):
    return tuple(math.floor(v / SPACING_CELL_M) for v in point)


def _seat_neighbours(grid, cell):
    x, y = cell
    return (other for i in (-1, 0, 1) for j in (-1, 0, 1) for other in grid.get((x+i, y+j), ()))


def _feet_overlap(delta, left, right):
    axes = np.vstack((left, right))
    half = HALF + GAP_M / 2
    limits = np.abs(axes @ left.T) @ half + np.abs(axes @ right.T) @ half
    return bool(np.all(np.abs(axes @ delta) < limits))


def _distinct_seats(rows, bench):
    """Check physical clearance once all of the tile's bench producers have run."""
    seats = [(i, row) for i, row in enumerate(rows) if row[0] == bench]
    if len(seats) < 2:
        return rows
    grid = defaultdict(list)
    removed = set()
    for i, row in sorted(seats, key=lambda item: not isinstance(item[1], MappedBenchRow)):
        point, z, axes = np.asarray(row[1:3]), row[3], _axes(row[4])
        cell = _seat_cell(point)
        if any(abs(z-height) < SEPARATE_LEVEL_M and _feet_overlap(point-other, axes, facing)
               for other, height, facing in _seat_neighbours(grid, cell)):
            removed.add(i)
        else:
            grid[cell].append((point, z, axes))
    return [row for i, row in enumerate(rows) if i not in removed] if removed else rows


def clear_roadway(rows, chunks, roads, drives, pads, clearance, ground=None):
    """Keep every source's seats clear of the finished roadway and each other."""
    import furniture

    bench = furniture.G_BENCH
    if not any(row[0] == bench for row in rows):
        return rows
    terrain = None
    nominal, boxes = furniture.COLLISION_BOXES[bench]
    low, high = np.asarray(boxes[0])[:2], np.asarray(boxes[0])[3:5]
    corners = np.array([low, (high[0], low[1]), high, (low[0], high[1])])
    result = []
    for row in rows:
        if row[0] == bench:
            if clearance is not None and not clearance.clear(row):
                continue
            if terrain is None:
                terrain = signplacement.road_pavement(chunks, roads, drives, ground_only=True, pads=pads)
            scale = np.clip(float(row[6])/nominal, .3, 2.5)
            point = np.asarray(row[1:3])
            footprint = scale * (corners @ _axes(row[4])) + point
            if not terrain.clear_polygon(footprint, furniture.ROAD_PROP_GAP_M):
                # The heightfield polygons do not describe an elevated platform.
                # The deck's own three-dimensional clearance was checked above.
                z = None if ground is None else np.asarray(ground(np.vstack((point, footprint))))
                if z is None or not np.isfinite(z).all() or not np.all(abs(z-row[3]) > SURFACE_LEVEL_MARGIN_M):
                    continue
        result.append(row)
    return _distinct_seats(result, bench)


def _overlap(a, b):
    delta = b[1]-a[1]
    distance2 = np.dot(delta, delta)
    if distance2 >= SPACING_CELL_M**2 or abs(a[2] - b[2]) >= SEPARATE_LEVEL_M:
        return False
    if a[0][0] and b[0][0] and distance2 < AUTO_SEAT_GAP_M**2:
        # Reserve room in front of nearby seats that the fitter points the same
        # way, including courtyards and squares without a mapped park polygon.
        if (a[5] is not None and a[5] == b[5]) or np.dot(a[3][1], b[3][1]) > PARALLEL_FACES:
            return True
    return _feet_overlap(delta, a[3], b[3])


def mapped_rows(frame, box, elev, benches, roads, land, obstacles, halo):
    """Fit surveyed seats and give their footprints and fronts enough room."""
    from areaprops import CURB_H, _h01, _segments
    from frtownprops import _samples, pavement
    import fast

    if not benches:
        return []
    sites = _public_areas(frame, land, halo)
    lanes = pavement(roads, all_surfaces=True)
    points = np.asarray([(x, y) for _, _, _, x, y, _ in benches], float)
    explicit = [_yaw(p[5]) for p in benches]
    rooms = [next(((ring, holes, park) for _, _, ring, holes, park in sites if _inside(p, ring, holes)), None)
             for p in points]
    area_yaws = _area_yaws(rooms, points, explicit)
    seg = _segments(roads)
    road_seg = _segments([r for r in roads if r[1].cls not in PATHS])
    fit = fast._ef.street_points(points, seg, .85, 12.)
    roadside = fast._ef.street_points(points, road_seg, 0., ROAD_FACING_M)
    proposals = []
    for i, (p, (_, _, fid, _, _, _), (x, y, toward, _), (_, _, street_yaw, edge)) in enumerate(
            zip(points, benches, fit, roadside)):
        site = rooms[i]
        bearing = explicit[i]
        # Street-facing seats at a park's perimeter use the roadway across the sidewalk.
        yaw = bearing
        if yaw is None and math.isfinite(street_yaw):
            yaw = (street_yaw-90.) % 360.
        if yaw is None:
            yaw = area_yaws.get(i)
        if yaw is None:
            yaw = (toward-90.) % 360. if math.isfinite(toward) else 0.
        axes = _axes(yaw)
        for q in (p, np.array([x, y])):
            move = float(dnp.norm(q-p))
            if not np.isfinite(q).all() or move > SNAP_M or site is not None and not _inside(q, *site[:2]):
                continue
            probes = _samples(q, *axes, HALF)
            footprint = probes[[0, 6, 8, 2]]
            if not lanes.clear_polygon(footprint, .16) or (obstacles is not None and
                                                            not obstacles.clear_polygon(footprint, .16)):
                continue
            lift = CURB_H if site is None and edge <= 4. else 0.
            park = id(site[0]) if site is not None and site[2] and bearing is None else None
            proposals.append(((bearing is None, round(move, 2), fid), q, lift, axes, yaw, park, probes))
            if np.linalg.norm(p-[x, y]) < .01:
                break
    if not proposals:
        return []
    x, y = np.concatenate([plan[-1] for plan in proposals]).T
    la, lo, _ = frame.enu_to_geodetic(x, y, np.zeros(len(x)))
    ground = np.asarray(frame.geodetic_to_enu(la, lo, elev(la, lo))[2]).reshape(len(proposals), -1)
    plans, used = [], set()
    for (rank, q, lift, axes, yaw, park, _), z in zip(proposals, ground):
        if rank[-1] not in used and np.isfinite(z).all() and np.ptp(z) <= .27:
            plans.append((rank, q, float(z.min())+lift, axes, yaw, park))
            used.add(rank[-1])
    plans.sort(key=lambda r: r[0])
    rows = []
    grid = defaultdict(list)
    for plan in plans:
        (_, _, fid), point, z, _, yaw, _ = plan
        cell = _seat_cell(point)
        nearby = _seat_neighbours(grid, cell)
        if geotiles.box_owns(box, *point) and not any(_overlap(plan, other) for other in nearby):
            rows.append(MappedBenchRow(['bench', *np.round(point, 2).tolist(), round(z, 2), round(yaw, 1) % 360.,
                                       1., .9, round(.3*_h01(fid, 0, 'r'), 4)]))
        grid[cell].append(plan)
    return rows


def spaced_inferred(candidates, box):
    """Choose a local priority winner so neighbouring tiles agree on the same seat."""
    out, previous = [], []
    for _, row in sorted(candidates, key=lambda item: item[0]):
        point = np.asarray(row[1:3])
        if geotiles.box_owns(box, *point) and not any(dnp.norm(point-p) < INFERRED_GAP_M for p in previous):
            out.append(row)
        previous.append(point)
    return out

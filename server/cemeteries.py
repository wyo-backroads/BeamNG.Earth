"""Place reusable grave models in publicly mapped cemetery polygons."""

from collections import defaultdict
from hashlib import blake2b
import math

import numpy as np

import areaprops
import fast
import geotiles
import mapgeom
import polygon
import signplacement
from sportssource import source_parts


CLASSES = frozenset(('cemetery', 'grave_yard'))
WALKWAYS = frozenset(('footway', 'path', 'pedestrian', 'cycleway', 'steps', 'bridleway'))
SPAN_M = 720.
PLOT_X, PLOT_Y = 1.48, 2.48
PLOTS_PER_SITE = 4800
CORNERS = np.array(((-1., -1.), (1., -1.), (1., 1.), (-1., 1.)))
GRAVES = ('cemetery_grave_slab', 'cemetery_grave_upright', 'cemetery_grave_vault')
MEMORIAL = 'cemetery_memorial'
HEIGHT = dict(zip((*GRAVES, MEMORIAL), (.50, 1.18, .84, 2.62)))
HALF_EXTENTS = dict(zip((*GRAVES, MEMORIAL), ((.545, 1.08), (.590, 1.085), (.660, 1.125), (.93, .93))))
FOOTING_REACH = float(np.linalg.norm(HALF_EXTENTS[GRAVES[-1]]))
# Search results can lag the mapped infrastructure. Keep this reviewed public
# OSM memorial node for the Saint-Léon test site only. No inscriptions are used.
SAINT_LEON = 'w45457108'
SAINT_LEON_MEMORIAL = ('n3048583194', -1.4831656, 43.4859602)


def _value(feats, i, key, default=None):
    values = feats.attrs.get(key)
    return default if values is None else values[i]


def _key(feats, i):
    src = str(_value(feats, i, 'src_record', '') or '').partition('@')[0]
    return str(feats.ids[i]) if src in ('', 'None', 'nan') else src


def _source_rows(feats):
    """Cache classification on an already loaded layer. No cemetery needs extra map data otherwise."""
    rows = feats.__dict__.get('_cemetery_areas')
    if rows is None:
        classes = feats.attrs.get('class')
        raw = feats.attrs.get('tags')
        rows = []
        for i in np.flatnonzero(feats.kind == mapgeom.POLYGON):
            tag = '' if raw is None else str(raw[i])
            if not (classes is not None and classes[i] in CLASSES) and not any(k in tag for k in CLASSES):
                continue
            tags = areaprops._tags(feats, i)
            if tags.get('location') in ('indoor', 'roof', 'rooftop', 'underground'):
                continue
            if ((classes is not None and classes[i] in CLASSES)
                    or tags.get('landuse') in CLASSES or tags.get('amenity') in CLASSES):
                rows.append(i)
        feats.__dict__['_cemetery_areas'] = rows
    return rows


def source_coverage(frame, box, layers):
    """Whether this tile has cemetery data, and whether any matching rings are clipped."""
    lo, hi = np.asarray(box[:2]), np.asarray(box[2:])
    any_site = False
    for feats, _ in layers:
        rows = _source_rows(feats)
        if not rows:
            continue
        bounds = feats.boxes(frame)[rows]
        hit = ((bounds[:, :2] <= hi) & (bounds[:, 2:] >= lo)).all(axis=1)
        if hit.any():
            any_site = True
            if feats.clipped is not None and np.any(feats.clipped[rows][hit]):
                return True, True
    return any_site, False


def _parts(layers, frame, box):
    groups = defaultdict(list)
    lo, hi = np.asarray(box[:2]), np.asarray(box[2:])
    for feats, _ in layers:
        rows = _source_rows(feats)
        if not rows:
            continue
        for i, (a, b, c, d) in zip(rows, feats.boxes(frame)[rows]):
            if np.all(np.array((a, b)) <= hi + SPAN_M) and np.all(np.array((c, d)) >= lo - SPAN_M):
                groups[_key(feats, i)].append((feats, i))
    for key, hits in sorted(groups.items()):
        sample, i = hits[0]
        middle = np.array((_value(sample, i, 'cx', np.nan), _value(sample, i, 'cy', np.nan)), dtype=float)
        for part in source_parts(hits, middle):
            if not part or any(len(r) < 4 or not np.isfinite(r).all() for r in part):
                continue
            ll = part[0]
            lo_ll, hi_ll = ll.min(0), ll.max(0)
            if np.any(hi_ll - lo_ll > .06):
                continue
            lon, lat = (lo_ll + hi_ll) / 2.
            local = geotiles.WorldFrame(float(lat), float(lon))
            rings = [np.column_stack(mapgeom.enu_xy(None, local, r)) for r in part]
            if np.ptp(rings[0], axis=0).max() > SPAN_M:
                continue
            outer = np.column_stack(mapgeom.enu_xy(None, frame, ll))
            if np.any(outer.min(0) > hi) or np.any(outer.max(0) < lo):
                continue
            yield key, local, rings


def _hash_grid(i, j, key):
    """Stable randomness based on each plot address, independent of tile and iteration order."""
    seed = np.uint64(int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), 'little'))
    h = i.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) ^ j.astype(np.uint64) * np.uint64(0xD1B54A32D192ED03) ^ seed
    h = (h ^ (h >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> 27)) * np.uint64(0x94D049BB133111EB)
    return h ^ (h >> 31)


def _axis(ring):
    edges = np.diff(ring, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    longest = edges[np.argmax(lengths)]
    angle = math.atan2(longest[1], longest[0])
    return angle % math.pi - math.pi / 2.  # the longest edge runs along each grave's Y axis


def _area(ring):
    x, y = ring.T
    return abs(float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))) / 2.


def _grid(key, local, rings, frame, box):
    angle = _axis(rings[0])
    cos, sin = math.cos(angle), math.sin(angle)
    basis = np.array(((cos, sin), (-sin, cos)))
    size = _area(rings[0]) - sum(_area(r) for r in rings[1:])
    if size < 24.:
        return np.empty((0, 2)), np.empty(0, dtype=np.uint64), 0.
    scaling = max(1., math.sqrt(size / (PLOTS_PER_SITE * PLOT_X * PLOT_Y)))
    steps = np.array((PLOT_X, PLOT_Y)) * scaling
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array((x0, x1, x1, x0)), np.array((y0, y0, y1, y1)), 0.)
    x, y, _ = local.geodetic_to_enu(lat, lon, 0.)
    tile_uv = np.column_stack((x, y)) @ basis.T
    ring_uv = rings[0] @ basis.T
    mn = np.floor(np.maximum(ring_uv.min(0), tile_uv.min(0) - 1.) / steps).astype(int)
    mx = np.ceil(np.minimum(ring_uv.max(0), tile_uv.max(0) + 1.) / steps).astype(int)
    i, j = (v.ravel() for v in np.meshgrid(np.arange(mn[0], mx[0]), np.arange(mn[1], mx[1])))
    h = _hash_grid(i, j, key)
    # Continuous access strips supplement any mapped paths. Keep some plots empty.
    keep = ((i % 10) != 0) & ((j % 12) != 0) & ((h & 15) != 0)
    i, j, h = i[keep], j[keep], h[keep]
    uv = (np.column_stack((i, j)) + .5) * steps
    uv[:, 0] += .11 * (((h >> 8) & 31).astype(float) / 31. - .5)
    uv[:, 1] += .16 * (((h >> 13) & 31).astype(float) / 31. - .5)
    xy = uv @ basis
    keep = polygon.contains_points(rings[0], xy)
    for hole in rings[1:]:
        keep &= ~polygon.contains_points(hole, xy)
    # A complete footing must stay inside the cemetery and clear of its interior holes.
    edges = fast.Others([(k, 0., ring) for k, ring in enumerate(rings)])
    keep &= np.array([edges.clear(p, None, FOOTING_REACH + .45) if ok else False
                      for p, ok in zip(xy, keep)], dtype=bool)
    xy = xy[keep]
    lat, lon, _ = local.enu_to_geodetic(*xy.T, 0.)
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
    # Use the tile's exact geodesic ownership for a position independently of its anchor.
    owned = geotiles.box_owns(box, x, y)
    a_lat, a_lon, _ = local.enu_to_geodetic(np.array((0., cos)), np.array((0., sin)), 0.)
    dx, dy, _ = frame.geodetic_to_enu(a_lat, a_lon, 0.)
    yaw = math.degrees(math.atan2(dy[1] - dy[0], dx[1] - dx[0])) % 360.
    return np.column_stack((x, y))[owned], h[keep][owned], yaw


def _paths(layers, frame, box):
    import genground
    import roads

    paths = []
    lo, hi = np.asarray(box[:2]) - 22., np.asarray(box[2:]) + 22.
    for feats, rows in layers:
        bounds = feats.boxes(frame)
        hit = np.flatnonzero(((bounds[:, :2] <= hi) & (bounds[:, 2:] >= lo)).all(axis=1))
        if rows is not None:
            hit = hit[np.isin(hit, rows)]
        if not len(hit):
            continue
        specs = roads.road_specs(feats)
        baked = {i: half for _, _, _, half, _, i in genground.line_items((feats,), (), ())}
        for i in hit:
            spec = specs[i]
            if spec is None:
                tags = areaprops._tags(feats, i)
                cls = str(_value(feats, i, 'class', ''))
                if feats.kind[i] != mapgeom.LINE or tags.get('highway', cls) not in WALKWAYS:
                    continue
                # Keep mapped pedestrian aisles free even when footway rendering is disabled.
                half = baked.get(i, .75)
            else:
                half = max(spec.width / 2., baked.get(i, 0.))
            for line in roads.quick_ground_parts(feats, i):
                if len(line) >= 2:
                    paths.append((_key(feats, i), half, np.column_stack(mapgeom.enu_xy(feats, frame, line))))
    return (fast.Others(paths), signplacement.pavement([(half, line) for _, half, line in paths]))


def _memorials(layers, frame, groups):
    points = {}
    for feats, rows in layers:
        raw = feats.attrs.get('tags')
        cls = feats.attrs.get('class')
        if raw is None and cls is None:
            continue
        for i in np.flatnonzero(feats.kind == mapgeom.POINT) if rows is None else rows:
            if feats.kind[i] != mapgeom.POINT:
                continue
            if not ((cls is not None and cls[i] in ('memorial', 'tomb'))
                    or (raw is not None and any(k in str(raw[i]) for k in ('memorial', 'tomb')))):
                continue
            tags = areaprops._tags(feats, i)
            if tags.get('historic') in ('memorial', 'tomb') or (cls is not None and cls[i] in ('memorial', 'tomb')):
                points[_key(feats, i)] = tuple(feats.parts(i)[0][0][0])
    if SAINT_LEON in groups:
        osm_id, lon, lat = SAINT_LEON_MEMORIAL
        points.setdefault(osm_id, (lon, lat))
    if not points:
        return np.empty((0, 2)), []
    marks = np.array(list(points.values()), dtype=float)
    x, y, _ = frame.geodetic_to_enu(marks[:, 1], marks[:, 0], 0.)
    return np.column_stack((x, y)), marks


def layout(frame, box, land, infrastructure, roads, buildings, ground):
    """Rows in the normal terrain-sampled Forest prop format."""
    parts = list(_parts(land, frame, box))
    if not parts:
        return []
    near_path, paths = _paths(roads, frame, box)
    occupied = signplacement.Context(buildings)
    landmark_xy, landmark_ll = _memorials(infrastructure, frame, {key for key, _, _ in parts})
    rows, mapped = [], set()
    for key, local, rings in parts:
        xy, hashes, yaw = _grid(key, local, rings, frame, box)
        u = math.radians(yaw)
        cos, sin = math.cos(u), math.sin(u)
        basis = np.array(((cos, sin), (-sin, cos)))
        offsets = {group: (CORNERS * HALF_EXTENTS[group]) @ basis for group in HEIGHT}
        if len(landmark_xy):
            e, n, _ = local.geodetic_to_enu(landmark_ll[:, 1], landmark_ll[:, 0], 0.)
            points = np.column_stack((e, n))
            in_site = polygon.contains_points(rings[0], points)
            for hole in rings[1:]:
                in_site &= ~polygon.contains_points(hole, points)
            for j in np.flatnonzero(in_site):
                px, py = landmark_xy[j]
                if j not in mapped and geotiles.box_owns(box, px, py):
                    mapped.add(j)
                    rows.append((MEMORIAL, float(px), float(py), yaw, 1., 0., offsets[MEMORIAL]))
            memorials = landmark_xy[in_site]
        else:
            memorials = landmark_xy
        for p, h in zip(xy, hashes):
            n = int(h)
            weight = (n >> 21) % 10
            group = GRAVES[0 if weight < 5 else 1 if weight < 8 else 2]
            scale = .91 + .09 * ((n >> 25) & 15) / 15.
            if not near_path.clear(p, None, HALF_EXTENTS[group][0] * scale - .08):
                continue  # the footprint cannot fit anywhere over a path this close to its centre
            support = offsets[group] * scale
            footprint = p + support
            if ((not near_path.clear(p, None, FOOTING_REACH + .20) and not paths.clear_polygon(footprint, .12))
                    or not occupied.clear_polygon(footprint, .4)
                    or (len(memorials) and np.min(np.linalg.norm(memorials - p, axis=1)) < 3.)):
                continue
            rank = ((n >> 29) & 4095) / 4095.
            rows.append((group, float(p[0]), float(p[1]), yaw, scale, rank, support))
    if not rows:
        return []
    xy = np.array([[round(row[1], 2), round(row[2], 2)] for row in rows])
    corners = xy[:, None, :] + np.asarray([row[6] for row in rows])
    probes = np.concatenate((xy[:, None, :], corners), axis=1)
    z = np.asarray(ground(*probes.reshape(-1, 2).T), dtype=float).reshape((-1, 5))
    result = []
    for (group, _x, _y, yaw, scale, rank, _), (x, y), heights in zip(rows, xy, z):
        if not np.isfinite(heights).all() or (group != MEMORIAL and np.ptp(heights) > .47):
            continue
        # Bury the foundation a little on the downhill side and keep each monument upright.
        z = min(float(heights[0]), float(heights.min()) + .15)
        result.append([group, float(x), float(y), round(z, 2), round(yaw % 360., 1), 1.,
                       round(HEIGHT[group] * scale, 3), round(rank, 4)])
    return result

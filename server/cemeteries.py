"""Place graves and perimeter fences in publicly mapped cemetery polygons."""

from collections import defaultdict
from hashlib import blake2b
import math

import numpy as np

import areaprops
import dnp
import fast
import geotiles
import mapgeom
import polygon
import signplacement
from sportssource import source_parts


CLASSES = frozenset(('cemetery', 'grave_yard'))
WALKWAYS = frozenset(('footway', 'path', 'pedestrian', 'cycleway', 'steps', 'bridleway'))
SPAN_M = 720.
BOUNDARY_SPAN_M = 1800.
FENCE_VERSION = "cemetery-perimeter-3"
FENCE_JOIN_M = .30
PLOT_X, PLOT_Y = 1.48, 2.48
PLOTS_PER_SITE = 4800
CORNERS = np.array(((-1., -1.), (1., -1.), (1., 1.), (-1., 1.)))
GRAVES = ('cemetery_grave_slab', 'cemetery_grave_upright', 'cemetery_grave_vault')
MEMORIAL = 'cemetery_memorial'
FENCE_STYLE = 'iron'
FENCE = 'fr_fence_' + FENCE_STYLE
ACCESS_M = 2.1
BARRIERS = frozenset(('fence', 'chain_link', 'chainlink', 'chain-link', 'wall', 'city_wall', 'retaining_wall',
                      'hedge', 'railing', 'noise_barrier', 'guard_rail', 'guardrail'))
ENTRANCES = frozenset(('gate', 'lift_gate', 'swing_gate', 'kissing_gate', 'stile', 'entrance', 'cycle_barrier'))
FENCE_CONTEXT = BARRIERS | ENTRANCES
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


def source_coverage(frame, box, layers, margin=0.):
    """The bounds of sites touching this tile and whether one needs to be reassembled."""
    lo, hi = np.asarray(box[:2]) - margin, np.asarray(box[2:]) + margin
    hits, clipped = [], False
    for feats, _ in layers:
        rows = _source_rows(feats)
        if not rows:
            continue
        bounds = feats.boxes(frame)[rows]
        hit = ((bounds[:, :2] <= hi) & (bounds[:, 2:] >= lo)).all(axis=1)
        if hit.any():
            hits.append(bounds[hit])
            clipped |= feats.clipped is not None and bool(np.any(feats.clipped[rows][hit]))
    if not hits:
        return None, False
    bounds = np.concatenate(hits)
    return (*np.maximum(bounds[:, :2].min(0), lo - BOUNDARY_SPAN_M),
            *np.minimum(bounds[:, 2:].max(0), hi + BOUNDARY_SPAN_M)), clipped


def _parts(layers, frame, box, margin=0.):
    groups = defaultdict(list)
    lo, hi = np.asarray(box[:2]) - margin, np.asarray(box[2:]) + margin
    for feats, _ in layers:
        rows = _source_rows(feats)
        if not rows:
            continue
        for i, (a, b, c, d) in zip(rows, feats.boxes(frame)[rows]):
            if np.all(np.array((a, b)) <= hi + BOUNDARY_SPAN_M) and np.all(np.array((c, d)) >= lo - BOUNDARY_SPAN_M):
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
            if np.ptp(rings[0], axis=0).max() > BOUNDARY_SPAN_M:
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


def fences_enabled(frame, box):
    import euguardrails
    import franceroads

    return franceroads.ON and euguardrails.near_france(frame, box)


def fence_cache_parts(frame, box):
    import countrybounds

    return (FENCE_VERSION, countrybounds.signature()) if fences_enabled(frame, box) else ()


def _fence_context(frame, layers):
    """Mapped barriers and access points near the cemetery."""
    barriers, entrances, outlines = [], [], []
    for feats, rows in layers:
        for i in range(len(feats)) if rows is None else rows:
            cls = str(_value(feats, i, 'class', '')).strip().lower()
            raw = str(_value(feats, i, 'tags', ''))
            if cls not in FENCE_CONTEXT and 'barrier' not in raw and 'entrance' not in raw:
                continue
            tags = areaprops._tags(feats, i)
            kind = tags.get('barrier') or cls
            access = kind in ENTRANCES or tags.get('entrance') not in (None, '', 'no')
            if kind not in BARRIERS and not access:
                continue
            for part in feats.parts(i):
                if not part or not len(part[0]):
                    continue
                xy = np.column_stack(mapgeom.enu_xy(feats, frame, part[0]))
                if access and feats.kind[i] == mapgeom.POINT:
                    entrances.extend(xy)
                elif feats.kind[i] == mapgeom.POLYGON and cls not in CLASSES and tags.get('landuse') not in CLASSES:
                    outlines.append(xy)
                elif len(xy) >= 2:
                    barriers.append((.9, xy))
    return signplacement.pavement(barriers, outlines), np.asarray(entrances, float).reshape(-1, 2)


def _perimeter_rings(frame, local, rings):
    projected = []
    for ring in rings:
        lat, lon, _ = local.enu_to_geodetic(*ring.T, 0.)
        projected.append(np.column_stack(frame.geodetic_to_enu(lat, lon, 0.)[:2]))
    return projected


def _site_contains(rings, points):
    inside = polygon.contains_points(rings[0], points)
    for hole in rings[1:]:
        inside &= ~polygon.contains_points(hole, points)
    return inside.reshape(points.shape[:2])


def _interior_panel(a, b, normal, area, neighbors):
    if not neighbors:
        return False
    # A fence belongs on the outside boundary. Test both sides at three stations,
    # avoiding the ends where adjacent panels meet at corners.
    stations = a + np.array([[.15], [.5], [.85]]) * (b - a)
    probes = stations[:, None, :] + np.array([-1., 1.])[None, :, None] * normal
    lo, hi = probes.min(axis=(0, 1)), probes.max(axis=(0, 1))
    owner = _site_contains(area, probes)
    coverage = owner.copy()
    for earlier, rings, lower, upper in neighbors:
        if np.any(lower > hi) or np.any(upper < lo):
            continue
        inside = _site_contains(rings, probes)
        coverage |= inside
        # An earlier source owns coincident outside boundary on the same side.
        if earlier and np.any((inside == owner).all(axis=1) & (owner[:, 0] != owner[:, 1])):
            return True
    return bool(coverage.all(axis=1).any())


def _perimeter(frame, box, parts, layers, paths, occupied, ground):
    import countrybounds
    import fences

    border = countrybounds.bundled()
    # A land-use feature can itself be tagged barrier=wall in addition to landuse=cemetery.
    barriers, entrances = _fence_context(frame, layers)
    pending = []
    areas = [_perimeter_rings(frame, local, rings) for _, local, rings in parts]
    bounds = [(rings[0].min(0), rings[0].max(0)) for rings in areas]
    for i, (_, local, rings) in enumerate(parts):
        area = areas[i]
        lo, hi = bounds[i]
        neighbors = [(j < i, other, lower, upper) for j, (other, (lower, upper)) in enumerate(zip(areas, bounds))
                     if i != j and np.all(lower <= hi + FENCE_JOIN_M) and np.all(upper >= lo - FENCE_JOIN_M)]
        ring, outline = rings[0], area[0]
        if not np.array_equal(ring[0], ring[-1]):
            ring = np.vstack((ring, ring[0]))
            outline = np.vstack((outline, outline[0]))
        midpoints = (ring[:-1] + ring[1:]) * .5
        lat, lon, _ = local.enu_to_geodetic(*np.vstack((ring, midpoints)).T, 0.)
        if any(code != 'FR' for code in border.codes_at(np.column_stack((lat, lon)))):
            continue
        gates = [gate for gate in entrances if signplacement.distance(gate, outline) < 1.5]
        if not gates:
            # Anchor the inferred entrance to the site so both tiles agree on a split boundary.
            i = int(np.argmax(dnp.norm(np.diff(ring, axis=0), axis=1)))
            gates = [(outline[i] + outline[i+1]) * .5]
        gates = np.asarray(gates)
        panels = list(fences._french_panels(FENCE_STYLE, ring))
        if not panels:
            continue
        ends = np.array([p + d*np.array([[-length/2.], [length/2.]]) for p, d, length in panels])
        lat, lon, _ = local.enu_to_geodetic(*ends.reshape(-1, 2).T, 0.)
        ends = np.column_stack(frame.geodetic_to_enu(lat, lon, 0.)[:2]).reshape(-1, 2, 2)
        centres = (ends[:, 0] + ends[:, 1]) * .5
        owns = geotiles.box_owns(box, *centres.T)
        for (a, b), centre in zip(ends[owns], centres[owns]):
            delta = b - a
            length = float(dnp.norm(delta))
            tangent = delta / length
            normal = np.array([-tangent[1], tangent[0]])
            if _interior_panel(a, b, normal * FENCE_JOIN_M, area, neighbors):
                continue
            normal *= fences.FR_PANEL_HALF_M
            footprint = np.array([a-normal, b-normal, b+normal, a+normal])
            if (np.any(dnp.norm(centre - gates, axis=1) < ACCESS_M + length/2.)
                    or not paths.clear_polygon(footprint, .20)
                    or not barriers.clear_polygon(footprint, .14)
                    or not occupied.clear_polygon(footprint, .22)):
                continue
            pending.append((fences._french_panel_row(FENCE_STYLE, centre, tangent, length), a, b, length))
    if not pending:
        return []
    rows, a, b, lengths = zip(*pending)
    centres = np.round([r[1:3] for r in rows], 2)
    probes = np.stack((centres, a, b), axis=1)
    height, start, end = np.asarray(ground(*probes.reshape(-1, 2).T), float).reshape(-1, 3).T
    supported = np.isfinite(height) & np.isfinite(start) & np.isfinite(end)
    supported &= abs(end - start) <= fences.PANEL_MAX_GRADE * np.asarray(lengths)
    rows = fences._forest_rows([r for r, ok in zip(rows, supported) if ok], height[supported])
    return fences._slope_rows(rows, lambda xy: np.asarray(ground(*xy.T), float))


def layout(frame, box, land, infrastructure, roads, buildings, ground):
    """Rows in the normal terrain-sampled Forest prop format."""
    french = fences_enabled(frame, box)
    parts = list(_parts(land, frame, box, margin=FENCE_JOIN_M if french else 0.))
    if not parts:
        return []
    near_path, paths = _paths(roads, frame, box)
    occupied = signplacement.Context(buildings)
    perimeter = (_perimeter(frame, box, parts, [*land, *infrastructure], paths, occupied, ground)
                 if french else [])
    landmark_xy, landmark_ll = _memorials(infrastructure, frame, {key for key, _, _ in parts})
    rows, mapped = [], set()
    for key, local, rings in parts:
        if np.ptp(rings[0], axis=0).max() > SPAN_M:
            continue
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
        return perimeter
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
    return result + perimeter

"""Shared terrain pads for outdoor sports surfaces and structure foundations."""

import numpy as np

import heightmap
import polygon


# The overlay and its lines sit above triangulated terrain. Flatten the
# lattice corners outside the mapped boundary that can still support a triangle inside.
CORE_MARGIN_M = np.sqrt(2.) * heightmap.SQUARE + .15
MIN_SHOULDER_M = 2.
MAX_SHOULDER_M = 16.
REACH_M = CORE_MARGIN_M + MAX_SHOULDER_M
# Athletics centre lines can produce up to 7 m of track to either side.
SOURCE_EDGE_M = 8.
NONMOTOR = {'footway', 'pedestrian', 'cycleway', 'path', 'steps', 'bridleway', 'track'}
LOCAL_ACCESS = {'driveway', 'parking_aisle'}


def _local_access(features, i, spec):
    """Narrow driveways and parking aisles follow the facility's graded terrain."""
    return spec.cls == 'service' and spec.width <= 4.5 and any(
        (column := features.attrs.get(key)) is not None and column[i] in LOCAL_ACCESS
        for key in ('subclass', 'osm_service'))


def _grow(box, amount):
    return np.asarray(box) + (-amount, -amount, amount, amount)


def _keys(frame, box):
    import mapcells

    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1]), 0.)
    return mapcells.cells_for_points(lat, lon, max_cells=64)


def fields_for_box(md, frame, box):
    """Read complete mapped sites, including fragments across source-cell edges."""
    import mapcells
    import sportsfields
    import sportssource

    if md is None:
        return (), ()
    keys = _keys(frame, _grow(box, sportssource.MAX_SPAN_M))
    cells = mapcells.load_cells(md, keys, ('land_use', 'infrastructure'))
    land = [cell.layers.get('land_use') for cell in cells]
    infrastructure = [cell.layers.get('infrastructure') for cell in cells]
    # A cross-court layout can enter this tile while the parent court is wholly
    # across the edge. Resolve the entire shared platform before clipping.
    sites = sportssource.sites(frame, _grow(box, 60.), land, infrastructure)
    fields = sportsfields.fields(sites)
    return [field for field in fields if _overlap(field.outer, box)], infrastructure


def _pavement(md, frame, fields, *, industrial=False):
    import mapcells
    import mapgeom
    import roads
    import signplacement

    lo = np.array([field.outer.min(0) for field in fields])
    hi = np.array([field.outer.max(0) for field in fields])
    # Roads can be wider than the shoulder. Retain the neighbouring source
    # cell when a full mapped road happens to be clipped just outside the pad.
    margin = REACH_M + 25.
    keys = sorted({key for a, b in zip(lo, hi) for key in _keys(frame, _grow((*a, *b), margin))})
    paths = []
    for cell in mapcells.load_cells(md, keys, ('roads',)):
        features = cell.layers.get('roads')
        if features is None or not len(features):
            continue
        bounds = features.boxes(frame)
        near = np.zeros(len(bounds), dtype=bool)
        for a, b in zip(lo - margin, hi + margin):
            near |= ((bounds[:, :2] <= b) & (bounds[:, 2:] >= a)).all(1)
        specs = roads.road_specs(features)
        for i in np.flatnonzero(near):
            spec = specs[i]
            if spec is None:
                if not industrial:
                    continue
                import railways
                if railways.drawn(features, i) is None:
                    continue
                half = 2.5
            elif spec.cls in NONMOTOR or (not industrial and _local_access(features, i, spec)):
                continue
            else:
                half = spec.width / 2.
            paths.extend((half, np.column_stack(mapgeom.enu_xy(features, frame, ring)))
                         for ring in roads.quick_ground_parts(features, i) if len(ring) >= 2)
    return paths if industrial else signplacement.pavement(paths)


def _inside(points, rings):
    solid = polygon.contains_points(rings[0], points)
    for hole in rings[1:]:
        solid &= ~polygon.contains_points(hole, points)
    return solid


def _area(ring):
    shifted = ring - ring[0]
    nxt = np.roll(shifted, -1, axis=0)
    return .5 * abs(float(np.sum(shifted[:, 0] * nxt[:, 1] - shifted[:, 1] * nxt[:, 0])))


def _overlap(ring, box):
    return (ring.max(0) >= box[:2]).all() and (ring.min(0) <= box[2:]).all()


def _groups(rings):
    """Connected facilities whose supporting lattice corners can overlap."""
    import signplacement

    lower = np.asarray([ring.min(0) for ring in rings])
    upper = np.asarray([ring.max(0) for ring in rings])
    links = list(range(len(rings)))
    gap = 2. * CORE_MARGIN_M

    def leader(index):
        while links[index] != index:
            links[index] = links[links[index]]
            index = links[index]
        return index

    for i, ring in enumerate(rings):
        near = np.flatnonzero(((lower <= upper[i] + gap) & (upper >= lower[i] - gap)).all(1))
        near = near[near > i]
        if not len(near):
            continue
        boundary = signplacement.Context([ring])
        for j in near:
            a, b = leader(i), leader(j)
            if a != b and not boundary.clear_polygon(rings[j], gap):
                links[max(a, b)] = min(a, b)
    return [leader(i) for i in range(len(rings))]


def _join(records):
    """Use the largest field's elevation throughout each connected facility."""
    ordered = sorted(records, key=lambda r: (-round(r[0], 2), r[1], r[2]))
    groups = _groups([np.asarray(record[3][0]) for record in ordered])
    return [(area, ordered[groups[i]][1], shoulder, outlines)
            for i, (area, _level, shoulder, outlines) in enumerate(ordered)]


def _samples(rings):
    # Interior samples keep a narrow, irregular field from borrowing heights
    # off its playing surface. The fixed-ratio grid is independent of a tile's clip.
    low, high = rings[0].min(0), rings[0].max(0)
    axis = np.linspace(.1, .9, 5)
    x, y = np.meshgrid(low[0] + (high[0] - low[0]) * axis, low[1] + (high[1] - low[1]) * axis)
    points = np.c_[x.ravel(), y.ravel()]
    points = points[_inside(points, rings)]
    return points if len(points) else rings[0]


def pads(frame, fields, dem, pavement):
    """Stable JSON-ready level/shape records. Large overlapping facilities share the outer pad."""
    import grading
    import sportsfields

    pending = []
    for field in fields:
        # A running oval and its infield forms one level platform. Most other
        # holes represent separate uses and keep their own terrain.
        holes = () if sportsfields.track_infield(field) is not None else field.holes
        rings = (field.outer, *holes)
        if not pavement.clear_polygon(rings[0], CORE_MARGIN_M + MIN_SHOULDER_M):
            continue
        pending.append((rings, _samples(rings)))
    if not pending:
        return []
    points = np.concatenate([samples for _, samples in pending])
    lat, lon, _ = frame.enu_to_geodetic(*points.T, 0.)
    def sample(la, lo):
        return np.broadcast_to(np.asarray(dem.sample(np.round(la, 8), np.round(lo, 8), grading.PROFILE_ZOOM)),
                               la.shape)

    try:
        altitudes = sample(lat, lon)
    except OSError:
        # One unavailable DEM tile must neither remove an unrelated facility nor
        # let this partial block be reused after the missing samples can be read.
        import revisit

        revisit.fault(here=True)
        altitudes = np.full(len(lat), np.nan)
        begin = 0
        for _, samples in pending:
            end = begin + len(samples)
            try:
                altitudes[begin:end] = sample(lat[begin:end], lon[begin:end])
            except OSError:
                pass
            begin = end
    records = []
    start = 0
    for rings, samples in pending:
        z = altitudes[start:start + len(samples)]
        start += len(samples)
        if not np.isfinite(z).all():
            continue
        relief = float(np.ptp(z))
        shoulder = min(MAX_SHOULDER_M, max(5., 3. + .85 * relief))
        while shoulder > MIN_SHOULDER_M and not pavement.clear_polygon(rings[0], CORE_MARGIN_M + shoulder):
            shoulder = max(MIN_SHOULDER_M, shoulder - 1.)
        level = round(float(np.median(z)) * 20.) / 20.
        records.append((_area(rings[0]), level, shoulder, [r.tolist() for r in rings]))
    return _join(records) if records else []


def mapped(md, frame, box, dem):
    """Load once for a tile, with shared input for its surfaces, fences and terrain."""
    import roadrecovery

    active = _grow(box, REACH_M + CORE_MARGIN_M)
    extent = _grow(active, REACH_M)
    while True:
        nearby, infrastructure = fields_for_box(md, frame, extent)
        rings = [field.outer for field in nearby]
        groups = _groups(rings) if rings else []
        wanted = {group for ring, group in zip(rings, groups) if _overlap(ring, active)}
        fields = [field for field, group in zip(nearby, groups) if group in wanted]
        if not fields:
            return (), infrastructure, []
        # Keep reading where a connected facility reaches the search edge. A
        # shifted block or geotile then fits the same group from either side.
        points = np.concatenate([field.outer for field in fields])
        closure = _grow((*points.min(0), *points.max(0)), 2. * CORE_MARGIN_M + SOURCE_EDGE_M)
        if (extent[:2] <= closure[:2]).all() and (extent[2:] >= closure[2:]).all():
            break
        extent = np.r_[np.minimum(extent[:2], closure[:2]), np.maximum(extent[2:], closure[2:])]

    def fit():
        return pads(frame, fields, dem, _pavement(md, frame, fields))

    records = roadrecovery.detail("sports pad heights", fit, fallback=[],
                                  recovery_tile=(frame.lat0, frame.lon0, *box[:2]))
    records = [record for record in records if _overlap(np.asarray(record[3][0]), active)]
    return [field for field in fields if _overlap(field.outer, box)], infrastructure, records


def _distance(points, rings):
    distance_sq = np.full(len(points), np.inf)
    for ring in rings:
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            edge = b - a
            length_sq = float(edge @ edge)
            if length_sq < 1.e-12:
                continue
            offset = points - a
            t = np.clip(np.sum(offset * edge, axis=1) / length_sq, 0., 1.)
            distance_sq = np.minimum(distance_sq, np.sum((offset - t[:, None] * edge) ** 2, axis=1))
    return np.sqrt(distance_sq)


class Grade:
    """Evaluate one ground surface in the terrain, collision and overlay paths.

    Existing four-field sports records use the default margin. Industrial records
    add an explicit fifth field for a narrower core beside constrained access roads.
    """

    def __init__(self, frame, records):
        self.frame = frame
        self.patches = []
        for _, level, shoulder, outlines, *foundation in records:
            core = foundation[0] if foundation else CORE_MARGIN_M
            rings = tuple(np.asarray(r, np.float64) for r in outlines)
            reach = core + shoulder
            self.patches.append((level, shoulder, core, bool(foundation), rings,
                                 rings[0].min(0) - reach, rings[0].max(0) + reach))

    def _mix(self, points):
        weights = np.zeros(len(points))
        heights = np.zeros(len(points))
        core = np.full(len(points), np.nan)
        x, y = points.T
        for level, shoulder, margin, industrial, rings, lo, hi in self.patches:
            index = np.flatnonzero((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]) & np.isnan(core))
            if not len(index):
                continue
            selected = points[index]
            inside = _inside(selected, rings)
            dist = np.zeros(len(index))
            if not inside.all():
                if industrial:
                    import fast
                    line = np.vstack((rings[0], rings[0][0]))
                    dist[~inside] = fast._ef.polyline_dist(line, selected[~inside])
                else:
                    dist[~inside] = _distance(selected[~inside], rings)
            t = np.clip(1. - (dist - margin) / shoulder, 0., 1.)
            core[index[t >= 1.]] = level
            mix = t * t * (3. - 2. * t)
            weights[index] += mix
            heights[index] += level * mix
        covered = weights > 0.
        result = np.zeros(len(points))
        result[covered] = heights[covered] / weights[covered]
        result = np.where(np.isnan(core), result, core)
        return np.minimum(weights, 1.), result

    def wrap(self, elev):
        if not self.patches:
            return elev

        def levelled(lat, lon):
            z = np.asarray(elev(lat, lon), np.float64)
            lat, lon = np.broadcast_arrays(lat, lon)
            x, y, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
            weight, h = self._mix(np.c_[np.ravel(x), np.ravel(y)])
            weight, h = weight.reshape(lat.shape), h.reshape(lat.shape)
            return z + weight * (h - z)

        return levelled

    def grid(self, u, cx, cy):
        if not self.patches:
            return u
        low = np.min([p[-2] for p in self.patches], axis=0)
        high = np.max([p[-1] for p in self.patches], axis=0)
        xs, ys = heightmap.sample_coords(cx, cy, len(u))
        i, j = np.searchsorted(xs, (low[0], high[0]), side='left')
        k, l = np.searchsorted(ys, (low[1], high[1]), side='left')
        if i == j or k == l:
            return u
        # A sparse set of parks can span a city block. Keep the temporary
        # coordinate and mixture arrays bounded regardless of their union's size.
        rows = max(1, 65_536 // (j - i))
        for y0 in range(k, l, rows):
            y1 = min(l, y0 + rows)
            xx, yy = np.meshgrid(xs[i:j], ys[y0:y1])
            points = np.c_[xx.ravel(), yy.ravel()]
            weight, h = self._mix(points)
            use = weight > 0.
            if not use.any():
                continue
            lat, lon, _ = self.frame.enu_to_geodetic(*points[use].T, 0.)
            _, _, target = self.frame.geodetic_to_enu(lat, lon, h[use])
            blend = np.zeros(len(points))
            patch = u[y0:y1, i:j]
            blend[use] = weight[use] * (target - patch.ravel()[use])
            patch += blend.reshape(patch.shape)
        return u

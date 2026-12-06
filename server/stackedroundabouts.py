"""Recover the upper ring of a roundabout that crosses a mapped underpass."""

import math
from dataclasses import dataclass

import numpy as np

import islands


JOIN_HEIGHT_M = 1.0
LOWER_LEVEL_GAP_M = 2.5
MAX_CROSSING_M = 120.
ROAD_GROUND_CLEAR_M = .16
ROAD_GROUND_BLEND_M = 2.5
MIN_CAP_RADIUS_M = 20.
MAX_CAP_RADIUS_M = 32.
CAP_END_BLEND_M = 3.
TERRAIN_HALO_M = MAX_CROSSING_M + MAX_CAP_RADIUS_M + 24.
ROOF_GUARD_M = .14
MIN_COVERED_SLAB_M = .45

# IGN orthophotography confirms a landscaped island above the covered
# Allées Marines tunnel, with the portals and open approaches outside it.
# Identify the upper ring by its mapped ways and keep the geometry source-led.
MARINES = (43.49688, -1.48323)
MARINES_WAYS = {157266504, 629223683, 1207538884, 1207538886, 1207538887}
PLANTER_BLEND_M = islands.ISLAND_BAND_M
PLANTER_CLEAR_M = .18
# The narrow pale strip across the planted island in the same ortho. Keep
# only its portion inside the lawn so it cannot cross the circulating lanes.
MARINES_PATH = ((43.4968409, -1.4835355), (43.4967000, -1.4831003))
PLANTER_PATH_HALF_M = 1.5
PLANTER_PATH_MAT = 10  # sidewalks: island gravel


def marines_site(frame, box):
    x, y, _ = frame.geodetic_to_enu(*MARINES, 0.)
    if box[0] - 36. <= x <= box[2] + 36. and box[1] - 36. <= y <= box[3] + 36.:
        return np.array([x, y])
    return None


def covered_planter(found, lower):
    """Admit a planter only when every underpass crossing is covered past its curb."""
    import signplacement

    ring = found['ring']
    if ring is None:
        return False
    poly = ring[:, :2]
    closed = np.vstack((poly, poly[:1]))
    crosses = False
    for _, _, xy, z, _ in lower:
        if len(xy) < 2 or not np.isfinite(z).all():
            continue
        if not any(islands._crosses(poly, p) for p in _samples_inside_box(poly, np.c_[xy, z])):
            continue
        if any(signplacement.inside(p, poly) or islands._seg_dist(closed, p) < 2. for p in xy[[0, -1]]):
            return False
        crosses = True
    return crosses


def open_road_inside(poly, lines):
    """An uncovered road within the curb rules out adding earth above it."""
    return any(islands._crosses(poly, piece) for line in lines if len(line) >= 2
               for piece in _samples_inside_box(poly, line))


def planter_path(frame, lawn):
    """The reviewed island strip's decorative surface, wholly inside the lawn."""
    import signplacement

    lat, lon = np.asarray(MARINES_PATH).T
    e, n, _ = frame.geodetic_to_enu(lat, lon, 0.)
    line = np.c_[e, n]
    step = line[1] - line[0]
    length = np.linalg.norm(step)
    side = PLANTER_PATH_HALF_M * np.array([-step[1], step[0]]) / length
    samples = np.linspace(line[0], line[1], int(length / .5) + 1)
    left, right = samples + side, samples - side
    poly = lawn[:, :2]
    kept = [i for i, (a, b) in enumerate(zip(left, right))
            if signplacement.inside(a, poly) and signplacement.inside(b, poly)]
    if len(kept) < 4 or kept[-1] - kept[0] + 1 != len(kept):
        return None
    first, last = kept[0], kept[-1]
    corners = np.vstack((left[first], right[first], right[last], left[last]))
    ring = np.c_[corners, np.full(len(corners), lawn[:, 2].mean())]
    return ring, ring.mean(0), PLANTER_PATH_MAT, .12, 0.


def marines_island(view, cells, lower, centre):
    """Find the reviewed ring in the terrain frame from solved decks and adjoining mapped ground arcs."""
    import mapgeom
    import navgraph
    import osmtags
    import roads

    frame = view.frame
    box = (*tuple(centre - 38.), *tuple(centre + 38.))
    ground, seen, sources = [], set(), []
    for feats in cells:
        if feats is None or (records := feats.attrs.get('src_record')) is None:
            continue
        chosen = [i for i, record in enumerate(records) if osmtags.way_id(str(record)) in MARINES_WAYS]
        if not chosen:
            continue
        selected = np.zeros(len(feats), bool)
        selected[chosen] = True
        sources.append(mapgeom.take(feats, selected))
        for i in chosen:
            fid = str(feats.ids[i])
            if fid in seen:
                continue
            seen.add(fid)
            ground.extend((fid, part) for part in roads.ground_parts(feats, i) if len(part) >= 2)
    if not ground or not sources:
        return None
    short_parts = getattr(view, 'parts_published_short', None)
    elev = view.parts(sources, box) if short_parts is None else short_parts(sources, box, MAX_CROSSING_M)
    deck = [(str(fid), spec, np.c_[xy, z], lon) for fid, spec, xy, z, lon in elev if len(xy) >= 2]
    if not deck:
        return None
    spec = deck[0][1]._replace(oneway=True, dir=1)
    lon, lat = np.concatenate([part for _, part in ground]).T
    e, n, _ = frame.geodetic_to_enu(lat, lon, 0.)
    _, _, u = frame.geodetic_to_enu(lat, lon, view.elev(lat, lon))
    ends = np.cumsum([len(part) for _, part in ground])[:-1]
    parts = np.split(np.c_[e, n, u], ends)
    edges = [(fid, spec, p, float(part[0, 0])) for (fid, part), p in zip(ground, parts)]
    found, _ = find(edges, deck, lower)
    island = next((f for f in found if covered_planter(f, lower) and islands._inside(f['poly'], centre)), None)
    if island is None:
        return None
    poly = island['ring'][:, :2]
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    for feats in cells:
        if feats is None or (classes := feats.attrs.get('class')) is None:
            continue
        bounds = feats.boxes(frame)
        near = np.flatnonzero((bounds[:, :2] <= hi).all(axis=1) & (bounds[:, 2:] >= lo).all(axis=1))
        clips = (part for i in near if classes[i] in navgraph.DRIVE for part in roads.ground_parts(feats, int(i)))
        if open_road_inside(poly, (np.column_stack(mapgeom.enu_xy(feats, frame, p)) for p in clips)):
            return None
    return island


def finish_planter(x, y, ground, island, lower, heights, mouths=None):
    """Smooth the earth above a covered tunnel toward the curb's broad grade."""
    import polygon
    from roads import arch_raise

    ring = island['ring']
    poly = ring[:, :2]
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    idx = np.flatnonzero((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]))
    if not len(idx):
        return ground
    pts = np.c_[x[idx], y[idx]]
    inside = polygon.contains_points(poly, pts)
    idx, pts = idx[inside], pts[inside]
    if not len(idx):
        return ground
    origin = ring.mean(axis=0)
    slope = np.linalg.lstsq(poly - origin[:2], ring[:, 2] - origin[2], rcond=None)[0]
    wanted = origin[2] + (pts - origin[:2]) @ slope - PLANTER_CLEAR_M
    wanted = arch_raise(lower, heights, pts[:, 0], pts[:, 1], wanted, mouths, protect_all=True)
    distance, _ = _closest_height(ring, pts)
    weight = np.minimum(1., distance / PLANTER_BLEND_M)
    weight = weight * weight * (3. - 2. * weight)
    out = ground.copy()
    out[idx] += (wanted - out[idx]) * weight
    return out


@dataclass(frozen=True)
class DeckCap:
    half_width: float
    line: np.ndarray
    crossings: tuple
    fid: object = None


def _closest_height(rim, xy, *, closed=True):
    """XY distance and interpolated Z on the closest segment of a line."""
    line = np.vstack((rim, rim[:1])) if closed else rim
    a = line[:-1, :2]
    ab = np.diff(line[:, :2], axis=0)
    delta = np.asarray(xy, np.float64)[:, None, :2] - a
    t = np.clip((delta * ab).sum(axis=2) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0., 1.)
    d2 = ((delta - t[..., None] * ab) ** 2).sum(axis=2)
    i = d2.argmin(axis=1)
    f = t[np.arange(len(xy)), i]
    return np.sqrt(d2.min(axis=1)), line[i, 2] * (1. - f) + line[i + 1, 2] * f


def find(ground, bridges, tunnels, *, left_hand=False, structures=()):
    """Return islands and circulation for actual rings with a solved deck above a solved tunnel.

    Roads are ordinary (fid, spec, XYZ, lon) rows. Tunnels are profile parts as returned by ChainView.
    A same-level road through the island still excludes it, and grade-separated endpoints cannot join.
    """
    if not bridges or not tunnels:
        return [], {}
    bridge_ids = {fid for fid, *_ in bridges}
    edges, adj = islands._graph(sorted([*ground, *bridges], key=lambda row: row[0]), JOIN_HEIGHT_M)
    boxes = islands._edge_boxes(edges)
    below = [np.column_stack((xy, z)) for _, _, xy, z, _ in tunnels if len(xy) >= 2 and np.isfinite(z).all()]
    out, directions = [], {}
    for cycle in islands._cycles(edges, adj):
        members = {k for k, _ in cycle}
        if (not any(edges[i][0] in bridge_ids for i in members)
                or any(edges[i][1].kind not in ('paved', 'cobble') for i in members)):
            continue
        pts = [edges[k][2] if fwd else edges[k][2][::-1] for k, fwd in cycle]
        rim = np.concatenate([p[:-1] for p in pts])
        poly = rim[:, :2]
        area = islands._area(poly)
        length = sum(edges[k][5] for k, _ in cycle)
        if not islands.MIN_AREA_M2 <= abs(area) <= islands.MAX_AREA_M2:
            continue
        roundness = 4 * math.pi * abs(area) / length ** 2
        if roundness < islands.RING_ROUND:
            continue
        own = [(k, fwd) for k, fwd in cycle if edges[k][1].oneway and edges[k][1].dir]
        along = [(edges[k][1].dir > 0) == fwd for k, fwd in own]
        if along and any(along) != all(along):
            continue
        if roundness < islands.RING_ROUND_ANY and sum(edges[k][5] for k, _ in own) < islands.RING_ONEWAY_SHARE * length:
            continue
        covers = [p for line in below for p in _samples_inside_box(poly, line) if islands._crosses(poly, p)]
        if not covers or any(islands._inside(poly, p) for p in structures):
            continue
        if not any(np.any(_closest_height(rim, p[:, :2])[1] - p[:, 2] >= LOWER_LEVEL_GAP_M) for p in covers):
            continue
        at_grade = (edges[i][2] for i in islands._near_edges(boxes, poly) if i not in members)
        if any(_crosses_at_grade(rim, p) for p in at_grade):
            continue
        ccw = area > 0.
        if not ccw:
            rim = rim[::-1]
        sides = [(edges[k][2][:, :2], edges[k][1].width / 2.) for k, _ in cycle]
        curb = islands._island_ring(rim[:, :2], sides, 0., plain=False)
        if curb is not None:
            curb[:, 2] = _closest_height(rim, curb[:, :2])[1]
        inner = {edges[k][0]: 1 if fwd == ccw else -1 for k, fwd in cycle}
        forward = along[0] if along else ccw != left_hand
        out.append(dict(poly=rim[:, :2], rim=rim, inner=inner, ring=curb, round=True, layered=True))
        directions.update({edges[k][0]: 1 if fwd == forward else -1 for k, fwd in cycle})
    return out, directions


def bridge_approaches(ground, elevated, directions):
    """Solved continuation of a ring's approaches for signs to follow through connected upper roads."""
    if not directions:
        return []
    ordered = [*ground, *elevated]
    edges, adj = islands._graph(ordered, JOIN_HEIGHT_M)
    ends = {node for fid, _, _, a, b, _ in edges if fid in directions for node in (a, b)}
    visible = set()
    remaining = ends
    for _step in range(3):
        reached = set()
        for node in remaining:
            for k in adj[node]:
                fid, _, _, a, b, length = edges[k]
                if fid in directions:
                    continue
                visible.add(fid)
                if length <= MAX_CROSSING_M:
                    reached.add(b if node == a else a)
        remaining = reached - ends
        ends = ends | reached
    return [row for row in elevated if row[0] in visible]


def _crosses_at_grade(rim, points):
    poly = rim[:, :2]
    for samples in _samples_inside_box(poly, points):
        _, height = _closest_height(rim, samples[:, :2])
        same_level = np.abs(samples[:, 2] - height) < LOWER_LEVEL_GAP_M
        if islands._crosses(poly, samples[same_level]):
            return True
    return False


def _samples_inside_box(poly, points):
    from roads import clip_polyline, densify

    lo, hi = poly.min(0), poly.max(0)
    for piece in clip_polyline(points, *lo, *hi):
        yield densify(piece, spacing=1.5)


def terrain_caps(view, cells, box, lower):
    """Resolve upper spans only where the lower line and the terrain query can meet."""
    reach = MAX_CAP_RADIUS_M + CAP_END_BLEND_M
    lo, hi = np.asarray(box[:2]) - reach, np.asarray(box[2:]) + reach
    short_parts = getattr(view, 'parts_published_short', None)
    for row in lower:
        xy = row[2]
        if len(xy) < 2:
            continue
        q0 = np.maximum(lo, xy.min(0) - reach)
        q1 = np.minimum(hi, xy.max(0) + reach)
        if (q1 > q0).all():
            region = (*q0, *q1)
            decks = view.parts(cells, region) if short_parts is None else short_parts(cells, region, MAX_CROSSING_M)
            yield from deck_crossings(decks, (row,))


def deck_crossings(decks, tunnels):
    """Short deck parts confirmed above another traversable road by solved lines and heights."""
    from tunnellids import _crossings

    lower = []
    for _, spec, xy, z, _ in tunnels:
        if len(xy) < 2 or not np.isfinite(z).all():
            continue
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        lower.append((spec.width / 2., xy, z, s, xy.min(0), xy.max(0)))
    short_decks, crossed = [], []
    for fid, spec, xy, z, _ in decks:
        if len(xy) < 2 or not np.isfinite(z).all():
            continue
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if s[-1] > MAX_CROSSING_M:
            continue
        row = spec.width / 2., np.column_stack((xy, z))
        short_decks.append((*row, fid))
        lo, hi = xy.min(0), xy.max(0)
        centres = []
        for lower_half, txy, tz, ts, tlo, thi in lower:
            if np.any(hi < tlo) or np.any(thi < lo):
                continue
            radius = float(np.clip(row[0] + lower_half + 6., MIN_CAP_RADIUS_M, MAX_CAP_RADIUS_M))
            for dt, ds, sine in _crossings(txy, xy):
                if sine >= .4 and np.interp(ds, s, z) - np.interp(dt, ts, tz) >= LOWER_LEVEL_GAP_M:
                    centres.append((float(np.interp(ds, s, xy[:, 0])), float(np.interp(ds, s, xy[:, 1])), radius))
        if centres:
            crossed.append(DeckCap(*row, tuple(centres), fid))
    yield from crossed
    has_crossing = {id(cap.line) for cap in crossed}
    paired_ends = []
    for cap in crossed:
        line = cap.line
        paired_ends.extend((((line[-1], line[-1, :2] - line[-2, :2]), cap.crossings),
                            ((line[0], line[0, :2] - line[1, :2]), cap.crossings)))
    for half_width, line, fid in short_decks:
        if id(line) in has_crossing:
            continue
        centres = tuple(crossing for end, crossings in paired_ends if _same_deck_end(end, line)
                        for crossing in crossings)
        if centres:
            yield DeckCap(half_width, line, centres, fid)


def _same_deck_end(other, line):
    p, heading = other
    for start, next_ in ((line[0], line[1]), (line[-1], line[-2])):
        if np.linalg.norm(p[:2] - start[:2]) > .6 or abs(p[2] - start[2]) > .3:
            continue
        step = next_[:2] - start[:2]
        if np.dot(heading, step) > .6 * np.linalg.norm(heading) * np.linalg.norm(step):
            return True
    return False


def deck_depth_limits(decks, tunnels, heights):
    """Compact short bridge slabs where generic girders would project through a covered roadway's vault."""
    from roadmesh import TUNNEL_H, TUNNEL_SHOULDER
    from roads import densify, offset_polyline

    out = {}
    under = [(np.column_stack((xy, z)), spec.width / 2. + TUNNEL_SHOULDER,
              (heights or {}).get(fid, TUNNEL_H))
             for fid, spec, xy, z, _ in tunnels if len(xy) >= 2 and np.isfinite(z).all()]
    for cap in deck_crossings(decks, tunnels):
        line = densify(cap.line, spacing=1.)
        probes = np.concatenate([offset_polyline(line, cap.half_width * f) for f in (-1., -.5, 0., .5, 1.)])
        centres = np.asarray(cap.crossings)
        nearby = (np.linalg.norm(probes[:, None, :2] - centres[None, :, :2], axis=2) <= centres[None, :, 2]).any(axis=1)
        probes = probes[nearby]
        for lower, half_width, roof in under:
            if not len(probes):
                break
            distance, floor = _closest_height(lower, probes[:, :2], closed=False)
            over = distance <= half_width + 1.
            if over.any():
                room = float((probes[over, 2] - floor[over]).min()) - roof - ROOF_GUARD_M
                out[cap.fid] = min(out.get(cap.fid, math.inf), max(room, MIN_COVERED_SLAB_M))
    return out


def cap_ground(px, py, heights, decks, sample_margin):
    """Remove DEM peaks through the top deck only. Blend past its edges and match ground at the ends."""
    base = out = np.asarray(heights, np.float64)
    for cap in decks:
        half_width, line = cap.half_width, cap.line
        half = half_width + sample_margin
        reach = half + ROAD_GROUND_BLEND_M
        lo, hi = line[:, :2].min(0) - reach, line[:, :2].max(0) + reach
        sel = np.flatnonzero((px >= lo[0]) & (px <= hi[0]) & (py >= lo[1]) & (py <= hi[1]))
        if not len(sel):
            continue
        xy = np.column_stack((px[sel], py[sel]))
        a, b = line[:-1, :2], line[1:, :2]
        ab = b - a
        length2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
        q = xy[:, None, :] - a
        projection = (q * ab).sum(axis=2) / length2
        t = np.clip(projection, 0., 1.)
        d2 = ((q - t[..., None] * ab) ** 2).sum(axis=2)
        j = d2.argmin(axis=1)
        i = np.arange(len(sel))
        f = t[i, j]
        deck_height = line[j, 2] * (1. - f) + line[j + 1, 2] * f
        d = np.sqrt(d2[i, j])
        weight = np.clip((reach - d) / ROAD_GROUND_BLEND_M, 0., 1.)
        centres = np.asarray(cap.crossings)
        radii = np.linalg.norm(xy[:, None, :] - centres[None, :, :2], axis=2)
        near_crossing = np.maximum(0., (centres[None, :, 2] + CAP_END_BLEND_M - radii) / CAP_END_BLEND_M)
        weight *= np.minimum(1., near_crossing.max(axis=1))
        # No cliff at the end of the actual slab where it meets the ground road.
        along = projection[i, j]
        overrun = np.where((j == 0) & (along < 0.), -along,
                           np.where((j == len(a) - 1) & (along > 1.), along - 1., 0.))
        weight *= np.clip(1. - overrun * np.sqrt(length2[j]) / ROAD_GROUND_BLEND_M, 0., 1.)
        excess = np.maximum(0., base[sel] - deck_height + ROAD_GROUND_CLEAR_M)
        if np.any(weight * excess > 0.):
            if out is base:
                out = out.copy()
            out[sel] = np.minimum(out[sel], base[sel] - weight * excess)
    return out

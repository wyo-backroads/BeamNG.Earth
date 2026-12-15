"""Parked equipment and storage along buildings in active French industrial yards."""

import math

import numpy as np

import dmath
import fast
import geotiles
import signplacement


VERSION = 'fr-industrial-yards-2'
LAND = frozenset({'industrial', 'warehouse', 'depot', 'storage', 'logistics'})
MODELS = (
    ('fr_yard_forklift', 2.375, (1.84, .60)),
    ('fr_yard_freight', 1.25, (1.18, .50)),
    ('fr_yard_reels', 1.36, (1.27, .60)),
    ('fr_yard_totes', 2.18, (1.18, .49)),
)
CARGO = (('fr_yard_iso20', 2.591, (3.029, 1.219)), ('fr_yard_iso40', 2.591, (6.096, 1.219)))
CARGO_GROUPS = frozenset(row[0] for row in CARGO)
COLLISION_BOXES = {group: (height, ((-x, -y, 0., x, y, height),)) for group, height, (x, y) in MODELS + CARGO}
SITE_MIN_M2 = 500.
TILE_LIMIT = 8
# A busy terminal can supply hundreds of plausible bays per streamed tile.
# Limit new Forest instances and failed elevation probes independently. The
# candidate order is a stable spatial hash, avoiding a filled strip at one end.
CARGO_TILE_LIMIT = 64
CARGO_PROBE_LIMIT = 2 * CARGO_TILE_LIMIT
BUILDING_REACH_M = 23.


def _building_edges(buildings):
    """Nearby warehouse frontage evidence, restricted to full building outlines."""
    points, offsets = buildings
    rings = [points[a:b] for a, b in zip(offsets, offsets[1:]) if b-a >= 3]
    if not rings:
        empty = np.empty((0, 2))
        return empty, empty
    return np.concatenate(rings), np.concatenate([np.roll(ring, -1, axis=0) for ring in rings])


def _frontage(point, starts, ends):
    close = np.all(np.minimum(starts, ends) - BUILDING_REACH_M <= point, axis=1)
    close &= np.all(np.maximum(starts, ends) + BUILDING_REACH_M >= point, axis=1)
    a, b = starts[close], ends[close]
    if len(a) == 0:
        return None
    delta = b - a
    lengths = (delta * delta).sum(axis=1)
    progress = ((point - a) * delta).sum(axis=1) / np.maximum(lengths, .001)
    nearest = a + delta * np.clip(progress, 0., 1.)[:, None]
    distances = np.linalg.norm(nearest - point, axis=1)
    index = int(np.argmin(np.where(lengths >= 1., distances, np.inf)))
    if lengths[index] >= 1. and 4. <= distances[index] <= BUILDING_REACH_M:
        return delta[index] / math.sqrt(lengths[index])
    return None


def rows(frame, box, elev, sites, *, segment, buildings, surface, obstacles, occupied, clearance=None):
    import areaprops
    import countrybounds

    starts, ends = _building_edges(buildings)
    if not len(starts):
        return []
    used_rows = [(row[1], row[2], 6.5 if row[0] in CARGO_GROUPS or row[0] in ('container', 'stack') else 2.) for row in occupied
                 if isinstance(row[0], str) and row[0] not in ('lampglow', 'lamplens')]
    used = np.asarray(used_rows, float).reshape(-1, 3)
    road_edges = segment.copy()
    road_edges[:, 4] += 2.4
    candidates = []
    for fid, pts, off, bounds, _ in sites:
        if not areaprops._meets(box, bounds) or areaprops._area(pts, off) < SITE_MIN_M2:
            continue
        # A conservative square slot stays inside industrial land even if the prop turns to match the building.
        slots = areaprops._grid(pts, off, math.nan, (4.3, 4.3), (10.5, 9.0), (3, 2), (11., 8.),
                                1.4, road_edges, buildings, 2., box)
        for x, y, _, i, j in slots:
            priority = areaprops._h01(fid, int(i), int(j), 'industrial')
            if priority < .28 and geotiles.box_owns(box, x, y):
                candidates.append((priority, fid, int(i), int(j), x, y))
    result = []
    if not candidates:
        return result
    countries_at = countrybounds.bundled().codes_at
    for _, fid, i, j, x, y in sorted(candidates):
        point = np.array([x, y])
        axis = _frontage(point, starts, ends)
        if axis is None or any(math.hypot(*(point - row[1:3])) < 7. for row in result):
            continue
        if areaprops._h01(fid, i, j, 'direction') < .5:
            axis = -axis
        group, height, half = MODELS[int(areaprops._h01(fid, i, j, 'equipment') * len(MODELS))]
        along = axis * half[0]
        across = np.array([-axis[1], axis[0]]) * half[1]
        footprint = np.asarray([point-along-across, point+along-across, point+along+across, point-along+across])
        if (np.any(np.linalg.norm(used[:, :2] - point, axis=1) < used[:, 2] + max(half))
                or not surface.clear_polygon(footprint, 1.)
                or not obstacles.clear_polygon(footprint, 1.)):
            continue
        probes = np.vstack((footprint, point))
        lat, lon, _ = frame.enu_to_geodetic(*probes.T, np.zeros(len(probes)))
        if any(code != 'FR' for code in countries_at(np.column_stack((lat, lon)))):
            continue
        z = areaprops._z(frame, elev, *probes.T)
        if not np.isfinite(z).all() or np.ptp(z) > .28:
            continue
        yaw = math.degrees(math.atan2(axis[1], axis[0])) % 360.
        row = [group, round(x, 2), round(y, 2), round(float(z.min()), 2), round(yaw, 1) % 360., 1., height, .10]
        if clearance is not None and not clearance.clear(row):
            continue
        result.append(row)
        if len(result) >= TILE_LIMIT:
            break
    return result


# Explicit sites still need an access road, dry standing and room to load.
# No wholesale port/industrial inference, and no stacking on a guessed base.
FREIGHT = frozenset({'warehouse', 'warehousing', 'freight_terminal', 'logistics', 'storage', 'container_terminal'})
EXCLUDE = frozenset({'farmland', 'farmyard', 'orchard', 'vineyard', 'meadow', 'allotments', 'wetland',
                     'forest', 'wood', 'marsh', 'camp_site', 'caravan_site', 'parking', 'railway', 'water'})


def _excluded(feats, i):
    import areaprops

    if areaprops._cls(feats, i) in EXCLUDE:
        return True
    tags = areaprops._tags(feats, i)
    return any(tags.get(k) in EXCLUDE for k in ('landuse', 'natural', 'tourism', 'amenity')) or 'wetland' in tags


def _cargo_sites(sites, box):
    import areaprops

    for kind in ('terminal', 'industry'):
        for fid, pts, off, bounds, tags in sites.get(kind, ()):
            if not areaprops._meets(box, bounds, 16.) or areaprops._area(pts, off) < SITE_MIN_M2:
                continue
            if (any(tags.get(k) not in ('', None, 'no') for k in ('disused', 'abandoned', 'military', 'construction'))
                    or tags.get('surface') in ('grass', 'sand', 'mud', 'dirt', 'earth')
                    or tags.get('landuse') in EXCLUDE):
                continue
            if kind == 'terminal' or tags.get('industrial') in FREIGHT or tags.get('landuse') in FREIGHT:
                yield fid, pts, off, kind == 'terminal'


def cargo_rows(frame, box, md, keys, sites, roads, segment, buildings, surface, obstacles, occupied, clearance, ground):
    """One owner per bay and a single supported box per position. Sample the
    graded, quantized surface used by the renderer, not the raw height map."""
    import areaprops
    import countrybounds

    if ground is None:
        return []
    yards = list(_cargo_sites(sites, box))
    if not yards:
        return []
    entrances = areaprops._segments([r for r in roads if r[1].cls in ('service', 'unclassified', 'residential')
                                     and r[1].kind in ('paved', 'cobble')])
    if not len(entrances):
        return []
    # Include smaller holes and the edges of adjacent land, including across
    # the tile boundary. No visible traffic ribbon may run through a box.
    exclusion = [areaprops._class_polys(frame, md, keys, box, layer, _excluded, 35., '_pl_cargo')
                 for layer in ('land_use', 'infrastructure')]
    avoid = areaprops._poly_set([buildings, *exclusion])
    traffic = segment.copy()
    traffic[:, 4] += 2.5
    edges = areaprops._ring_edges(*avoid, 3.5)
    traffic = np.vstack((traffic, edges))
    nearby_box = [v + d for v, d in zip(box, (-16., -16., 16., 16.))]
    candidates = []
    for fid, pts, off, terminal in yards:
        slots = fast._ef.freight_slots(pts, off, traffic, entrances, *avoid, nearby_box, terminal)
        for x, y, yaw, i, j in slots.tolist():
            order = areaprops._h01(fid, int(i), int(j), 'freight')
            if order < (.74 if terminal else .32):
                candidates.append((order, fid, x, y, yaw, int(i), int(j)))
    claimed = []
    rows = []
    probes_left = CARGO_PROBE_LIMIT
    for _, fid, x, y, yaw, i, j in sorted(candidates):
        if len(rows) >= CARGO_TILE_LIMIT or not probes_left:
            break
        short = areaprops._h01(fid, i, j, 'length') < .42
        group, height, (length, width) = CARGO[0 if short else 1]
        angle = math.radians(yaw)
        point = np.array([x, y])
        u = np.array([dmath.cos(angle), dmath.sin(angle)])
        a, b = u * length, np.array([-u[1], u[0]]) * width
        footprint = np.array([point-a-b, point+a-b, point+a+b, point-a+b])
        # Nearby tiles see the same conflict even when only one owns a
        # centroid. Do not allow overlapping source polygons to double-fill.
        if any(abs(x-p) < 14. and abs(y-q) < 14. and not zone.clear_polygon(footprint, .6)
               for p, q, zone in claimed):
            continue
        claimed.append((x, y, signplacement.Context([footprint])))
        if not geotiles.box_owns(box, x, y):
            continue
        if (not surface.clear_polygon(footprint, 1.5) or not obstacles.clear_polygon(footprint, 2.)
                or any(abs(x-r[1]) < 10. and abs(y-r[2]) < 10. for r in occupied if isinstance(r[0], str))):
            continue
        lat, lon, _ = frame.enu_to_geodetic(*footprint.T, 0.)
        if any(code != 'FR' for code in countrybounds.bundled().codes_at(np.column_stack((lat, lon)))):
            continue
        probes_left -= 1
        probes = fast._ef.ground_probes(footprint, .75)
        z = np.asarray(ground(*probes.T), float)
        if z.shape != (len(probes),) or not len(z) or not np.isfinite(z).all() or np.ptp(z) > .16:
            continue
        row = [group, x, y, round(float(z.min()), 2), yaw % 360., 1., height, .09]
        if clearance is None or clearance.clear(row):
            rows.append(row)
    return rows

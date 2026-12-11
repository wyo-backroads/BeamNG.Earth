"""Small trees and protective street furniture on French town sidewalks."""

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import chain

import numpy as np

import bcproj
import dnp
import europewalks
import furniture
import geotiles
import mapgeom
import polygon
import sidewalks
import signplacement
import signroads


VERSION = 'fr-urban-furniture-4'
TREE = 'fr_street_tree'
BOLLARD = 'fr_urban_bollard'
RAIL = 'fr_corner_rail'
YELLOW_RAIL = 'fr_corner_rail_yellow'
WHITE_RAIL = 'fr_sidewalk_rail_white'
WHITE_MEDIAN_POST = 'fr_median_bollard_white'
RAIL_LENGTH = 1.46
WHITE_RAIL_HALF = .70
WHITE_RAIL_OFFSET = .42
WHITE_RAIL_DEPTH = .06
WHITE_MEDIAN_RADIUS = .11
WHITE_RAIL_WALK = WHITE_RAIL_OFFSET + WHITE_RAIL_DEPTH + 1.42
WHITE_RAIL_SPACING = 2.35
WHITE_MEDIAN_SPACING = 3.2
STATION_AXES = np.array([[1., 0.], [.5**.5, .5**.5], [0., 1.], [-.5**.5, .5**.5]])
ARTERIALS = {'primary', 'secondary', 'tertiary'}
MAPPED_OBSTACLES = {'bollard', 'gate', 'lift_gate', 'swing_gate', 'bus_stop', 'crossing', 'street_lamp',
                    'bench', 'post_box', 'bicycle_parking', 'recycling', 'waste_basket', 'cycle_barrier'}
MAX_TREES, MAX_RAILS = 24, 12
BOLLARD_RADIUS_M = .075
BOLLARD_PASSAGE_M = 1.40
BOLLARD_MIN_OFFSET_M = .17
BOLLARD_CURB_CLEAR_M = .09


@dataclass
class Placement:
    group: str
    point: np.ndarray
    height: float
    curb_height: float
    yaw: float = 0.
    rank: float = 0.
    ends: np.ndarray | None = None
    passage: np.ndarray | None = None
    frontage: bool = False
    other_frontage: np.ndarray | None = None

    @property
    def clearance(self):
        return .45 if self.group == TREE else .24


def _urban(spec):
    return (spec.cls in europewalks.STREETS and spec.kind in ('paved', 'cobble') and not spec.link and not spec.median
            and (spec.urban or getattr(spec.street, 'village', False)))


def _larger_urban(spec):
    local_speed = spec.kmh is not None and 20 <= spec.kmh <= 60
    divided = spec.oneway and spec.median is not None and spec.width + .55 <= spec.median <= 25.
    # Parks and sports corridors can read as grass in WorldCover. A raised
    # sidewalk still supports railings if the road has a local speed limit.
    return (spec.cls in {'primary', 'secondary', 'trunk', 'tertiary'} and spec.kind in ('paved', 'cobble')
            and not spec.link and (local_speed or spec.urban or getattr(spec.street, 'village', False))
            and (spec.kmh is None or spec.kmh <= 70)
            and (spec.cls in {'primary', 'secondary'} or (spec.cls == 'tertiary' and (spec.width >= 8. or divided))
                 or (spec.cls == 'trunk' and spec.kmh is not None)))


def _outside_ramps(station, ramps, margin):
    return all(not a - margin < station < b + margin for a, b, *_ in ramps)


def _occupied(frame, features, box, props, spots):
    """Existing props, parking and mapped entrance/crossing points in this tile's halo."""
    used = [(r[1], r[2], 3. if r[0].startswith('fr_fountain') else .70) for r in props
            if len(r) >= 4 and isinstance(r[0], str) and r[0] != furniture.G_STREET_TREE]
    used.extend((x, y, math.hypot(w, length) / 2 + .12) for x, y, _, _, _, w, length in spots)
    for layer in features:
        if layer is None or layer.layer != 'infrastructure' or 'class' not in layer.attrs:
            continue
        bounds = layer.boxes(frame)
        near = ((bounds[:, 2] >= box[0] - 4.) & (bounds[:, 0] <= box[2] + 4.) &
                (bounds[:, 3] >= box[1] - 4.) & (bounds[:, 1] <= box[3] + 4.))
        types = layer.attrs['class']
        for i in np.flatnonzero(near & (layer.kind == mapgeom.POINT) & np.isin(types, list(MAPPED_OBSTACLES))):
            for part in layer.parts(int(i)):
                if part:
                    x, y = mapgeom.enu_xy(layer, frame, part[0][:1])
                    used.append((float(x[0]), float(y[0]), 2.4 if types[i] in ('bus_stop', 'crossing') else 1.0))
    return np.asarray(used, np.float64).reshape(-1, 3)


def _trees(walk, fid, spec, line):
    """Keep tree locations and varieties on their original street-based grid."""
    side, width = walk['side'], walk['w']
    if width < 2.45 or (spec.cls not in ARTERIALS and furniture._h01(fid, 'fr trees') >= .66):
        return
    curb, _ = sidewalks.run_geometry(walk['pts'], side, width, walk.get('end_n'))
    depth = walk.get('height', walk.get('h', sidewalks.CURB_H))
    ramps = [*walk.get('ramps', ()), *walk.get('drives', ())]
    phase = furniture._h01(fid, side, TREE) * 19.
    samples = furniture._stations(curb, line, 19., phase, 2.4, side)
    if samples and ramps:
        along = furniture._project(curb, np.stack([p[:2] for p, _, _ in samples]))
        samples = [s for s, a in zip(samples, along) if _outside_ramps(a, ramps, 1.05)]
    for p, outward, station in samples:
        seed = furniture._h01(fid, side, round((station - phase) / 19.), TREE)
        yield Placement(TREE, p[:2] + .78 * outward, 5.9 + 1.8 * seed, depth, seed * 360., seed, frontage=True)


def _stations(frame, line, spacing, ramps, margin):
    """Intersect a curb with one geographic grid, including on either side of a source-way split."""
    lat, lon, _ = frame.enu_to_geodetic(line[:, 0], line[:, 1], 0.)
    # One chart covers mainland France and Corsica. Overseas islands use a local zone.
    mainland = -8. <= frame.lon0 <= 12. and 40. <= frame.lat0 <= 53.
    zone = 31 if mainland else int((frame.lon0+180.)//6.)+1
    chart = np.column_stack(bcproj.utm(lat, lon, zone, k0=1., fe=0.))
    steps = np.diff(line[:, :2], axis=0)
    lengths = dnp.norm(steps, axis=1)
    along = np.r_[0., np.cumsum(lengths)]
    grid = chart @ STATION_AXES.T
    axes = np.abs(np.diff(grid, axis=0)).argmax(axis=1)
    samples = []
    for i, axis in enumerate(axes):
        a, b = grid[i:i+2, axis]
        if lengths[i] < .001 or abs(b-a) < .001:
            continue
        for k in range(math.ceil(min(a, b)/spacing), math.ceil(max(a, b)/spacing)):
            fraction = (k*spacing-a)/(b-a)
            station = along[i]+fraction*lengths[i]
            if not _outside_ramps(station, ramps, margin):
                continue
            point = line[i, :2]+fraction*steps[i]
            samples.append((station, point, steps[i]/lengths[i]))
    # A bend can switch grid axes and put two stations too close together.
    ordered = sorted(samples, key=lambda sample: sample[0])
    prior = -math.inf
    for station, point, tangent in ordered:
        if station-prior >= .72*spacing:
            yield point, tangent
            prior = station


def _median_road(spec):
    return (_larger_urban(spec) and spec.oneway and spec.dir in (-1, 1) and
            spec.median is not None and .55 <= spec.median - spec.width <= 5.)


def _owned_median_stations(fid, spec, curb, outward, medians):
    """Select a single side of each pair of closely spaced opposing carriageways."""
    distance = np.full(len(curb), np.inf)
    owner = np.zeros(len(curb), bool)
    lo, hi = curb.min(0) - 10., curb.max(0) + 10.
    tangent = np.column_stack((outward[:, 1], -outward[:, 0]))
    axis = STATION_AXES[np.abs(tangent @ STATION_AXES.T).argmax(axis=1)]
    preferred = np.sum(tangent*axis, axis=1) > 0.
    for other, opposite, line, bounds in medians:
        if other == fid or np.any(bounds[0] > hi) or np.any(bounds[1] < lo):
            continue
        along = furniture._project(line, curb)
        points, heading = furniture._at(line, along)
        delta = points[:, :2] - curb
        width = (delta * outward).sum(1) - opposite.width / 2.
        separation = dnp.norm(delta, axis=1)
        same_station = np.abs((delta*tangent).sum(axis=1)) <= .60
        opposite_direction = (tangent * heading).sum(1) * opposite.dir <= -.90
        # The actual space left between the pavements must match the declared median, with
        # room for the bollard's foot and shoulder clearance on the opposite carriageway.
        valid = ((width >= .55) & (width <= 5.25) & (np.abs(width - (spec.median - spec.width)) <= 1.35)
                 & same_station
                 & (separation <= width + opposite.width / 2. + .7) & opposite_direction & (separation < distance))
        distance[valid] = separation[valid]
        # Use a physical direction so changing an Overture segment's id does
        # not make the posts jump across a continuing median.
        owner[valid] = preferred[valid]
    return np.flatnonzero(owner)


def _edge_geometry(walk):
    curb, outward = sidewalks.run_geometry(walk['pts'], walk['side'], walk['w'], walk.get('end_n'))
    back = curb[:, :2] + walk['w']*outward
    if walk.get('front_widths'):
        curb, back = sidewalks.fitted_edges(walk)
    return curb[:, :2], back[:, :2]


def _touches(a, b):
    """A model may span a cut only if both slab edges still meet as one sidewalk."""
    for i, j in ((0, -1), (-1, 0), (0, 0), (-1, -1)):
        if max(dnp.norm(a[0][i]-b[0][j]), dnp.norm(a[1][i]-b[1][j])) > .16:
            continue
        towards = a[0][i] - a[0][1 if i == 0 else -2]
        away = b[0][1 if j == 0 else -2] - b[0][j]
        if np.dot(towards, away) >= .88*dnp.norm(towards)*dnp.norm(away):
            return True
    return False


def _covers(probes, slab, neighbours):
    valid = polygon.contains_points(slab, probes)
    for neighbour in neighbours:
        if valid.all():
            break
        valid |= polygon.contains_points(neighbour, probes)
    return valid.all()


def _mapped_side(points, tangents, roads, width):
    """Identify a mapped sidewalk's road-facing edge from a parallel at-grade carriageway."""
    left = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    distance = np.full(len(points), np.inf)
    side = np.zeros(len(points))
    lo, hi = points.min(axis=0)-10., points.max(axis=0)+10.
    for _, spec, line, bounds in roads:
        if np.any(bounds[0] > hi) or np.any(bounds[1] < lo):
            continue
        along = furniture._project(line, points)
        road, heading = furniture._at(line, along)
        delta = road[:, :2]-points
        lateral = (delta*left).sum(axis=1)
        reach = dnp.norm(delta, axis=1)
        gap = np.abs(lateral)-spec.width/2.-width/2.
        valid = ((gap >= .33) & (gap <= 3.5) & (np.abs((delta*tangents).sum(axis=1)) <= .60)
                 & (np.abs((heading*tangents).sum(axis=1)) >= .87) & (reach < distance))
        if spec.oneway and spec.median:
            # This path borders the outside of the divided street. The
            # inside edge uses the separate, paired median rule.
            valid &= (heading[:, 1]*delta[:, 0]-heading[:, 0]*delta[:, 1])*spec.dir < 0.
        distance[valid] = reach[valid]
        side[valid] = np.sign(lateral[valid])
    return left*side[:, None]


def _street_edge_candidates(frame, walk, fid, spec, geometry, slab, neighbours, roads, medians, group, large, paired=False):
    """Use the available curb and keep the full prop clear of the passage behind it."""
    median, mapped = group == WHITE_MEDIAN_POST, bool(walk.get('mapped'))
    width = walk['w']
    curb = np.asarray(walk['pts'])[:, :2] if mapped else geometry[0]
    depth = walk.get('height', walk.get('h', sidewalks.CURB_H))
    if not mapped and depth < .08:
        return
    black = group == BOLLARD
    spacing = (3.2 if large or spec.cls in ARTERIALS else 4.) if black else (
        WHITE_MEDIAN_SPACING if median else WHITE_RAIL_SPACING)
    ramps = [*walk.get('ramps', ()), *walk.get('drives', ())]
    samples = list(_stations(frame, curb, spacing, ramps, 1.05 if black else 1.7))
    if not samples:
        return
    points, tangents = map(np.asarray, zip(*samples))
    if mapped:
        road_side = _mapped_side(points, tangents, roads, width)
        points = points+road_side*(width/2.)
        directions = -road_side
    else:
        directions = walk['side']*np.column_stack((-tangents[:, 1], tangents[:, 0]))
    indices = _owned_median_stations(fid, spec, points, directions, medians) if median else range(len(points))
    for i in indices:
        p, out, tangent = points[i], directions[i], tangents[i]
        if mapped and not out.any():
            continue
        if median:
            q = p + min(.70 * width, width - WHITE_MEDIAN_RADIUS - .055) * out
            if _covers(q + .16*np.array([out, -out, tangent, -tangent]), slab, neighbours):
                yield Placement(group, q, .72, depth)
        elif black:
            offset = min(.44, width - BOLLARD_PASSAGE_M - BOLLARD_RADIUS_M)
            q = p+offset*out
            front = q+BOLLARD_RADIUS_M*np.array([out, -out, tangent, -tangent])
            if _covers(front, slab, neighbours):
                opposite = q - (spec.width + 2. * offset) * out if paired else None
                yield Placement(group, q, .94, depth, frontage=not large, other_frontage=opposite)
        else:
            q = p + (-.13 if mapped else WHITE_RAIL_OFFSET) * out
            ends = q + np.array([-WHITE_RAIL_HALF, WHITE_RAIL_HALF])[:, None] * tangent
            if mapped:
                # The rail is on the roadside verge of the mapped path. Its
                # footprint leaves the existing path's entire width available.
                verge = np.vstack((ends, q)) + WHITE_RAIL_DEPTH*out
                if any(polygon.contains_points(ring, verge).any() for ring in (slab, *neighbours)):
                    continue
                probes = np.vstack((ends+.27*out, ends+(width+.03)*out, q+.27*out))
                passed = ends+(.13+width/2.)*out
            else:
                probes = np.vstack((ends-WHITE_RAIL_DEPTH*out, ends+(WHITE_RAIL_DEPTH+1.4)*out, q))
                passed = ends+.79*out
            if _covers(probes, slab, neighbours):
                yield Placement(group, q, .95, 0. if mapped else depth, furniture._yaw(*tangent),
                                ends=ends, passage=passed)


def _crossing_rings(crossings):
    for row in crossings:
        line = np.asarray((row['a'], row['b']), dtype=np.float64)
        d = line[1, :2] - line[0, :2]
        length = dnp.norm(d)
        if length > .1:
            line[:, :2] += np.array([-.85, .85])[:, None] * d / length
            yield signroads.polygon(line, float(row['w']) + 3.0)


def _corner_candidates(box, walk):
    corner = walk['corner']
    arc = np.asarray(corner['arc'], np.float64)
    if len(arc) < 2:
        return
    # A complete corner can be present in two neighbouring skins. The middle
    # curb point decides which one may make its protective panels.
    if not geotiles.box_owns(box, *arc[len(arc) // 2, :2]):
        return
    arc_s = furniture._arclen(arc)
    if arc_s[-1] < 3.6:
        return
    inward = np.asarray(corner['inward'], np.float64)[:, :2]
    slab = signplacement.ring_of(np.vstack((arc[:, :2], np.asarray(corner['outer'])[:, :2])))
    if slab is None:
        return
    curb_h = walk.get('height', sidewalks.CURB_H)
    h = RAIL_LENGTH / 2
    for centre in arc_s[-1] * np.array([.38, .68] if arc_s[-1] >= 8.4 else [.50]):
        if not _outside_ramps(centre, corner.get('ramps', ()), h + 1.05):
            continue
        distances = np.array([centre - h, centre, centre + h])
        stations, _ = furniture._at(arc, distances)
        normals = np.column_stack([dnp.interp(distances, arc_s, a) for a in inward.T])
        normals /= np.maximum(dnp.norm(normals, axis=1), 1e-6)[:, None]
        edge = stations[:, :2] + .50 * normals
        axis = edge[-1] - edge[0]
        if dnp.norm(axis) < .5:
            continue
        unit = axis / dnp.norm(axis)
        q = edge[1]
        ends = q + np.array([-h, h])[:, None] * unit
        if not all(signplacement.inside(p, slab) for p in (*ends, q + 1.50 * normals[1])):
            continue
        group = YELLOW_RAIL if furniture._h01(*(np.round(arc[len(arc) // 2, :2] / 5.) * 5.), 'rail') < .26 else RAIL
        yield Placement(group, q, .95, curb_h, furniture._yaw(*axis), ends=ends)


def _grounded(pending, ground, clearance):
    """Drape all bases in one sample and tilt the short rail panels along their grade."""
    if not pending:
        return []
    points = np.array([item.ends if item.ends is not None else [item.point, item.point] for item in pending])
    ground_z = np.asarray(ground(points[..., 0].ravel(), points[..., 1].ravel()), np.float64).reshape(-1, 2)
    rows = []
    for item, (z0, z1) in zip(pending, ground_z):
        if not np.isfinite((z0, z1)).all() or abs(z1 - z0) > .47:
            continue
        # A slight planting offset keeps the base below the finished slab on
        # the native sidewalk's cross slope even when its curb height varies.
        z = (z0 + z1) / 2. + item.curb_height - .04
        row = [item.group, *np.round(item.point, 2).tolist(), round(float(z), 2), round(item.yaw, 1), 1.,
               round(item.height, 2), round(item.rank, 3)]
        clearance_margin = BOLLARD_CURB_CLEAR_M if item.group in (BOLLARD, WHITE_MEDIAN_POST) else .13
        if clearance is not None and not clearance.clear(row, margin=clearance_margin):
            continue
        if item.ends is not None and abs(z1 - z0) > .025:
            direction = item.ends[1] - item.ends[0]
            forward = np.r_[direction, z1 - z0]
            forward /= dnp.norm(forward)
            across = np.r_[-direction[1], direction[0], 0.] / dnp.norm(direction)
            for vector in (forward, across, np.cross(forward, across)):
                row.extend(np.round(vector, 8).tolist())
        rows.append(row)
    return rows


def _building_outlines(rings):
    # Raw bounds contain the cleaned ring. Normalize only the footprints a
    # candidate actually queries, using the same clearance tests as sign mounts.
    points = (np.asarray(ring, np.float64) for ring in rings)
    outlines = [p[:, :2] for p in points if p.ndim == 2 and len(p) >= 3 and p.shape[1] >= 2]
    return signroads.Outlines(outlines), ()


def _edge_runs(walks, by_road, larger, built):
    runs, ends = {}, defaultdict(list)
    for i, walk in enumerate(walks):
        if (len(walk.get('pts', ())) < 2 or walk.get('bay_shifted') or walk.get('roundabout_curb')):
            continue
        fid, width = walk.get('fid'), walk['w']
        large = fid in larger
        spec = (larger if large else by_road).get(fid, (None,))[0]
        if walk.get('median'):
            if not (large and _median_road(spec) and walk['side'] == spec.dir and width >= .37):
                continue
            group = WHITE_MEDIAN_POST
        elif walk.get('mapped'):
            if not (larger and width >= 1.4):
                continue
            group = WHITE_RAIL
        elif walk.get('detached'):
            continue
        elif large and width >= WHITE_RAIL_WALK:
            group = WHITE_RAIL
        elif (large or (spec is not None and built)) and width >= BOLLARD_PASSAGE_M+BOLLARD_RADIUS_M+BOLLARD_MIN_OFFSET_M:
            group = BOLLARD
        else:
            continue
        geometry = _edge_geometry(walk)
        slab = signplacement.ring_of(np.vstack((geometry[0], geometry[1][::-1])))
        if slab is None:
            continue
        runs[i] = (group, spec, large, geometry, slab)
        for x, y in np.floor(geometry[0][[0, -1]]/.2).astype(int):
            ends[(group, bool(walk.get('mapped')), x, y)].append(i)
    return runs, ends


def _neighbour_slabs(i, mapped, runs, ends):
    group, _, _, geometry, _ = runs[i]
    nearby = set()
    for x, y in np.floor(geometry[0][[0, -1]]/.2).astype(int):
        nearby.update(k for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                      for k in ends.get((group, mapped, x+dx, y+dy), ()))
    return [runs[k][4] for k in sorted(nearby-{i}) if _touches(geometry, runs[k][3])]


def augment(frame, box, features, walks, rings, roads, drives, spots, barriers, blocked, z_at, props,
            clearance=None, crossings=()):
    """Return the existing props plus the owned additions, deduplicating generic street trees nearby."""
    by_road = {fid: (spec, line) for fid, spec, line, _ in roads if _urban(spec)}
    larger = {fid: (spec, line) for fid, spec, line, _ in roads if _larger_urban(spec)}
    if not walks or not (larger or (by_road and rings)):
        return props
    arterials = [(fid, sp, line, (line[:, :2].min(0), line[:, :2].max(0)))
                 for fid, (sp, line) in sorted(larger.items(), key=lambda pair: str(pair[0]))]
    medians = [r for r in arterials if _median_road(r[1])]
    runs, ends = _edge_runs(walks, by_road, larger, bool(rings))
    post_sides = defaultdict(set)
    for i, (group, *_) in runs.items():
        if group == BOLLARD:
            post_sides[walks[i]['fid']].add(walks[i]['side'])
    buildings = signplacement.Context(get_footprints=lambda: _building_outlines(rings))
    obstacles, used = None, None
    crossings = signplacement.Context(list(_crossing_rings(crossings)))
    pending = []
    maximum = {TREE: MAX_TREES, RAIL: MAX_RAILS}
    totals = dict.fromkeys(maximum, 0)
    # Reserve the curb returns before placing posts on the straight runs.
    for i, walk in sorted(enumerate(walks), key=lambda entry: 'corner' not in entry[1]):
        fid = walk.get('fid')
        if 'corner' in walk and by_road and rings:
            candidates = _corner_candidates(box, walk)
        else:
            edge, trees = (), ()
            if i in runs:
                group, spec, large, geometry, slab = runs[i]
                nearby = _neighbour_slabs(i, bool(walk.get('mapped')), runs, ends)
                edge = _street_edge_candidates(frame, walk, fid, spec, geometry, slab, nearby,
                                                arterials, medians, group, large, len(post_sides[fid]) == 2)
            if (fid in by_road and rings and len(walk.get('pts', ())) >= 2 and
                    not any(walk.get(k) for k in ('median', 'detached', 'mapped', 'bay_shifted'))):
                trees = _trees(walk, fid, *by_road[fid])
            candidates = chain(edge, trees)
        for item in candidates:
            group = RAIL if item.group == YELLOW_RAIL else item.group
            q, pad = item.point, item.clearance
            if ((group in totals and totals[group] >= maximum[group]) or not geotiles.box_owns(box, *q)
                    or ((item.frontage or group == RAIL) and buildings.clear(q, 14.)
                        and (item.other_frontage is None or buildings.clear(item.other_frontage, 14.)))
                    or not buildings.clear(q, 2.1 if group == TREE else pad)):
                continue
            if obstacles is None:
                road_lines = [(spec.width / 2., line) for _, spec, line, _ in roads]
                road_lines.extend((float(d['w']) / 2., d['n']) for d in drives if len(d.get('n', ())) > 1)
                road_lines.extend((.28, line) for line in barriers)
                obstacles = signplacement.pavement(road_lines, rings=blocked)
                used = _occupied(frame, features, box, props, spots)
            probes = q[None] if item.ends is None else np.vstack((q, item.ends))
            if len(used) and (dnp.norm(probes[:, None, :] - used[None, :, :2], axis=2)
                              < (used[:, 2] + pad)).any():
                continue
            if group in (BOLLARD, WHITE_MEDIAN_POST):
                radius = BOLLARD_RADIUS_M if group == BOLLARD else WHITE_MEDIAN_RADIUS
                road_pad = radius + BOLLARD_CURB_CLEAR_M
            else:
                road_pad = pad
            if group != WHITE_RAIL and any(not obstacles.clear(p, road_pad) for p in probes):
                continue
            if item.ends is not None and (not obstacles.visible(*item.ends, pad) or
                                          not buildings.visible(*item.ends, pad)):
                continue
            if item.passage is not None and (not obstacles.visible(*item.passage, .70) or
                                             not buildings.visible(*item.passage, .70)):
                continue
            if group == WHITE_RAIL and not crossings.visible(*item.ends, pad):
                continue
            if group in (BOLLARD, WHITE_MEDIAN_POST) and not crossings.clear(q, pad):
                continue
            pending.append(item)
            if group in totals:
                totals[group] += 1
            radius = .73 if group == WHITE_RAIL else (.8 if item.ends is not None else pad)
            used = np.vstack((used, (*q, radius)))
    rows = _grounded(pending, z_at, clearance)
    trees = np.array([r[1:3] for r in rows if r[0] == TREE])
    if not len(trees):
        return props + rows
    return [r for r in props if r[0] != furniture.G_STREET_TREE or
            np.min(dnp.norm(trees - r[1:3], axis=1)) >= 6.] + rows

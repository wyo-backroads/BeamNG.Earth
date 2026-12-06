"""Small trees and protective street furniture on French town sidewalks."""

import math
from dataclasses import dataclass
from itertools import chain

import numpy as np

import dnp
import europewalks
import furniture
import geotiles
import mapgeom
import polygon
import sidewalks
import signplacement
import signroads


VERSION = 'fr-urban-furniture-2'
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
ARTERIALS = {'primary', 'secondary', 'tertiary'}
MAPPED_OBSTACLES = {'bollard', 'gate', 'lift_gate', 'swing_gate', 'bus_stop', 'crossing', 'street_lamp',
                    'bench', 'post_box', 'bicycle_parking', 'recycling', 'waste_basket', 'cycle_barrier'}
MAX_TREES, MAX_POSTS, MAX_RAILS = 24, 128, 12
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

    @property
    def clearance(self):
        return .45 if self.group == TREE else .24


def _urban(spec):
    return (spec.cls in europewalks.STREETS and spec.kind in ('paved', 'cobble') and not spec.link and not spec.median
            and (spec.urban or getattr(spec.street, 'village', False)))


def _larger_urban(spec):
    local_speed = spec.kmh is not None and 20 <= spec.kmh <= 60
    # Parks and sports corridors can read as grass in WorldCover. A raised
    # sidewalk still supports railings if the road has a local speed limit.
    return (spec.cls in {'primary', 'secondary', 'trunk', 'tertiary'} and spec.kind in ('paved', 'cobble')
            and not spec.link and (local_speed or spec.urban or getattr(spec.street, 'village', False))
            and (spec.kmh is None or spec.kmh <= 70)
            and (spec.cls in {'primary', 'secondary'} or (spec.cls == 'tertiary' and spec.width >= 8.)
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


def _run_candidates(walk, fid, spec, line, white_rail=False):
    """Road-based stations remain stable when the tile cuts the sidewalk at a different point."""
    side, width = walk['side'], walk['w']
    curb, _ = sidewalks.run_geometry(walk['pts'], side, width, walk.get('end_n'))
    depth = walk.get('height', walk.get('h', sidewalks.CURB_H))
    ramps = [*walk.get('ramps', ()), *walk.get('drives', ())]
    tree_row = width >= 2.45 and (spec.cls in ARTERIALS or furniture._h01(fid, 'fr trees') < .66)
    post_offset = min(.44, width - BOLLARD_PASSAGE_M - BOLLARD_RADIUS_M)
    post_spacing = 3.2 if spec.cls in ARTERIALS else 4.
    for group, active, spacing, offset in ((TREE, tree_row, 19., .78),
                                           (BOLLARD, not white_rail and post_offset >= BOLLARD_MIN_OFFSET_M,
                                            post_spacing, post_offset)):
        if not active:
            continue
        phase = furniture._h01(fid, side, group) * spacing
        samples = furniture._stations(curb, line, spacing, phase, 2.4, side)
        if samples and ramps:
            along = furniture._project(curb, np.stack([p[:2] for p, _, _ in samples]))
            samples = [s for s, a in zip(samples, along) if _outside_ramps(a, ramps, 1.05)]
        for p, outward, station in samples:
            # Arclength spans beside a sharp joint can project twice. Keep off
            # wrapped corners, which have their own protective panels.
            point = p[:2] + offset * outward
            key = round((station - phase) / spacing)
            seed = furniture._h01(fid, side, key, group)
            if group == TREE:
                yield Placement(group, point, 5.9 + 1.8 * seed, depth, seed * 360., seed)
            else:
                yield Placement(group, point, .94, depth)


def _median_road(spec):
    return (_larger_urban(spec) and spec.oneway and spec.dir in (-1, 1) and
            spec.median is not None and .55 <= spec.median - spec.width <= 5.)


def _owned_median_stations(fid, spec, curb, outward, medians):
    """Select a single side of each pair of closely spaced opposing carriageways."""
    distance = np.full(len(curb), np.inf)
    owner = np.zeros(len(curb), bool)
    lo, hi = curb.min(0) - 10., curb.max(0) + 10.
    tangent = np.column_stack((outward[:, 1], -outward[:, 0]))
    for other, opposite, line, bounds, length in medians:
        if other == fid or np.any(bounds[0] > hi) or np.any(bounds[1] < lo):
            continue
        along = furniture._project(line, curb)
        points, heading = furniture._at(line, along)
        delta = points[:, :2] - curb
        width = (delta * outward).sum(1) - opposite.width / 2.
        separation = dnp.norm(delta, axis=1)
        opposite_direction = (tangent * heading).sum(1) * opposite.dir <= -.90
        # The actual space left between the pavements must match the declared median, with
        # room for the bollard's foot and shoulder clearance on the opposite carriageway.
        valid = ((width >= .55) & (width <= 5.25) & (np.abs(width - (spec.median - spec.width)) <= 1.35)
                 & (along >= 3.0) & (along <= length - 3.0)
                 & (separation <= width + opposite.width / 2. + .7) & opposite_direction & (separation < distance))
        distance[valid] = separation[valid]
        owner[valid] = str(fid) < str(other)
    return np.flatnonzero(owner)


def _street_edge_candidates(walk, fid, spec, line, medians, median=False):
    """A white barrier sits entirely on a raised slab with room behind it to pass."""
    side, width = walk['side'], walk['w']
    curb, outward = sidewalks.run_geometry(walk['pts'], side, width, walk.get('end_n'))
    back = curb[:, :2] + width * outward
    if walk.get('front_widths'):
        curb, back = sidewalks.fitted_edges(walk)
    slab = signplacement.ring_of(np.vstack((curb[:, :2], back[::-1, :2])))
    if slab is None:
        return
    depth = walk.get('height', walk.get('h', sidewalks.CURB_H))
    if depth < .08:
        return
    group, spacing = (WHITE_MEDIAN_POST, 4.6) if median else (WHITE_RAIL, 5.4)
    phase = furniture._h01(fid, side, group) * spacing
    samples = furniture._stations(curb, line, spacing, phase, 3.4, side)
    ramps = [*walk.get('ramps', ()), *walk.get('drives', ())]
    if samples and ramps:
        along = furniture._project(curb, np.array([p[:2] for p, _, _ in samples]))
        samples = [sample for sample, at in zip(samples, along) if _outside_ramps(at, ramps, 1.7)]
    if median and samples:
        positions = np.array([p[:2] for p, _, _ in samples])
        directions = np.array([out for _, out, _ in samples])
        keep = _owned_median_stations(fid, spec, positions, directions, medians)
        samples = [samples[i] for i in keep]
    for p, out, _ in samples:
        tangent = np.array([out[1], -out[0]])
        if median:
            q = p[:2] + min(.70 * width, width - WHITE_MEDIAN_RADIUS - .055) * out
            if polygon.contains_points(slab, q + .16 * np.array([out, -out, tangent, -tangent])).all():
                yield Placement(group, q, .72, depth)
        else:
            q = p[:2] + WHITE_RAIL_OFFSET * out
            ends = q + np.array([-WHITE_RAIL_HALF, WHITE_RAIL_HALF])[:, None] * tangent
            probes = np.vstack((ends - WHITE_RAIL_DEPTH * out, ends + (WHITE_RAIL_DEPTH + 1.4) * out))
            if polygon.contains_points(slab, probes).all():
                yield Placement(group, q, .95, depth, furniture._yaw(*tangent), ends=ends,
                                passage=ends + .79 * out)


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


def augment(frame, box, features, walks, rings, roads, drives, spots, barriers, blocked, z_at, props,
            clearance=None, crossings=()):
    """Return the existing props plus the owned additions, deduplicating generic street trees nearby."""
    by_road = {fid: (spec, line) for fid, spec, line, _ in roads if _urban(spec)}
    larger = {fid: (spec, line) for fid, spec, line, _ in roads if _larger_urban(spec)}
    if not walks or not (larger or (by_road and rings)):
        return props
    medians = sorted(((fid, sp, line, (line[:, :2].min(0), line[:, :2].max(0)), furniture._arclen(line)[-1])
                      for fid, (sp, line) in larger.items() if _median_road(sp)), key=lambda row: str(row[0]))
    buildings = signplacement.Context(get_footprints=lambda: _building_outlines(rings))
    obstacles, used = None, None
    crossings = signplacement.Context(list(_crossing_rings(crossings)))
    pending = []
    maximum = {TREE: MAX_TREES, BOLLARD: MAX_POSTS, RAIL: MAX_RAILS, WHITE_RAIL: 36, WHITE_MEDIAN_POST: 48}
    totals = dict.fromkeys(maximum, 0)
    # Reserve the curb returns before placing posts on the straight runs.
    for walk in sorted(walks, key=lambda w: 'corner' not in w):
        fid = walk.get('fid')
        if 'corner' in walk and by_road and rings:
            candidates = _corner_candidates(box, walk)
        elif (len(walk.get('pts', ())) >= 2 and not any(walk.get(k) for k in ('detached', 'mapped', 'bay_shifted'))):
            median = walk.get('median', False)
            wide = fid in larger and not (median or walk.get('roundabout_curb')) and walk['w'] >= WHITE_RAIL_WALK
            if (median and fid in larger and _median_road(larger[fid][0])
                    and walk['side'] == larger[fid][0].dir and walk['w'] >= .37):
                candidates = _street_edge_candidates(walk, fid, *larger[fid], medians, median=True)
            elif not median and (wide or (fid in by_road and rings)):
                white = _street_edge_candidates(walk, fid, *larger[fid], medians) if wide else ()
                ordinary = _run_candidates(walk, fid, *by_road[fid], white_rail=wide) if fid in by_road and rings else ()
                candidates = chain(white, ordinary)
            else:
                continue
        else:
            continue
        for item in candidates:
            group = RAIL if item.group == YELLOW_RAIL else item.group
            q, pad = item.point, item.clearance
            white = group in (WHITE_RAIL, WHITE_MEDIAN_POST)
            if (totals[group] >= maximum[group] or not geotiles.box_owns(box, *q)
                    or (not white and buildings.clear(q, 14.))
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
            if group == WHITE_MEDIAN_POST and not crossings.clear(q, pad):
                continue
            pending.append(item)
            totals[group] += 1
            used = np.vstack((used, (*q, .80 if item.ends is not None else pad)))
    rows = _grounded(pending, z_at, clearance)
    trees = np.array([r[1:3] for r in rows if r[0] == TREE])
    if not len(trees):
        return props + rows
    return [r for r in props if r[0] != furniture.G_STREET_TREE or
            np.min(dnp.norm(trees - r[1:3], axis=1)) >= 6.] + rows

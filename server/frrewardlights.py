"""Mapped French standalone speed-activated green signals and advance boards."""
from dataclasses import dataclass
import json
import math

import numpy as np

import furniture
import geotiles
import mapgeom
import signplacement


LOCAL_ROADS = frozenset(('primary', 'secondary', 'tertiary', 'unclassified', 'residential'))
LOOKAHEAD = (56., 49., 42.)
MIN_REACH = 30.
BOARD_WIDTH = .82
# Haut Valromey council decision DE_2026_055 and order AR_2026_041. The
# east-side D31 pole is approximately at the E5/E8 parcel frontage in Ruffieu.
RUFFIEU = (45.994000, 5.663636)


@dataclass(frozen=True)
class Site:
    ident: str
    point: tuple[float, float]
    side: str
    limit: int | None
    bearing: float | None = None


def source_rows(feats):
    """Cache the explicit speed-control tags in an already-decoded infrastructure cell."""
    cached = feats.__dict__.get('_fr_reward_lights')
    if cached is not None:
        return cached
    classes, values = feats.attrs.get('class'), feats.attrs.get('tags')
    found = {}
    if classes is not None and values is not None:
        candidates = (feats.kind == mapgeom.POINT) & np.isin(classes, ('traffic_signals', 'traffic_sign', 'road_sign'))
        for i in np.flatnonzero(candidates):
            raw = str(values[i])
            if 'speed_control' not in raw and 'R22' not in raw.upper():
                continue
            try:
                tags = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(tags, dict):
                continue
            sign = str(tags.get('traffic_sign', '')).upper()
            if 'R22J' in sign or (tags.get('traffic_signals') != 'speed_control' and 'R22V' not in sign):
                continue
            parts = feats.parts(i)
            if not parts or not parts[0] or len(parts[0][0]) != 1:
                continue
            side = str(tags.get('traffic_signals:direction', tags.get('direction', ''))).strip().lower()
            limit = str(tags.get('maxspeed', '')).strip()
            ident = str(feats.attrs.get('src_record', feats.ids)[i]).partition('@')[0] or str(feats.ids[i])
            found[i] = (ident, tuple(parts[0][0][0, :2]), side, int(limit) if limit.isascii() and limit.isdecimal() else None)
    feats.__dict__['_fr_reward_lights'] = found
    return found


def mapped(frame, cells):
    points = {}
    for feats in cells:
        for ident, ll, side, limit in source_rows(feats).values():
            points.setdefault(ident, (ll, side, limit))
    if not points:
        return []
    ordered = sorted(points)
    xy = np.asarray([points[ident][0] for ident in ordered], np.float64)
    x, y, _ = frame.geodetic_to_enu(xy[:, 1], xy[:, 0], 0.)
    return [Site(ident, (float(a), float(b)), points[ident][1], points[ident][2]) for ident, a, b in zip(ordered, x, y)]


def _mount(near, point, travel, width, *, offset, clear, obstacles, ground, board=False):
    right = np.array((travel[1], -travel[0]))
    stop_z, = ground(np.atleast_2d(point))
    for step in (.0, .65, 1.25, 2.):
        base = point + right * (width / 2 + offset + step)
        if not clear.clear(base, .32):
            continue
        if board:
            left, _, end = signplacement.span(base, travel, BOARD_WIDTH)
            if not clear.visible(left, end, .20) or not obstacles.post(base, travel, BOARD_WIDTH, near):
                continue
        elif not obstacles.clear(base, .36):
            continue
        z, = ground(np.atleast_2d(base))
        if math.isfinite(z) and math.isfinite(stop_z) and abs(z-stop_z) < 1.1:
            return float(base[0]), float(base[1]), float(z)
    return None


def _directions(road, site, axis, centre):
    offset = float(np.dot(np.asarray(site.point) - centre, (axis[1], -axis[0])))
    if site.bearing is not None:
        a = math.radians(site.bearing)
        signed = float(np.dot(axis, (math.sin(a), math.cos(a))))
        signs = (1 if signed >= 0. else -1,) if abs(signed) >= .78 else ()
    elif site.side == 'forward':
        signs = (1,)
    elif site.side == 'backward':
        signs = (-1,)
    elif site.side == 'both':
        signs = (-1, 1)
    elif road.spec.oneway:
        signs = (road.spec.dir,)
    elif abs(offset) > 1.3:
        signs = (1 if offset > 0. else -1,)
    else:
        # A centreline point without an approach tag is ambiguous on a two-way road.
        return ()
    return tuple(s for s in signs if s in (-1, 1) and (not road.spec.oneway or road.spec.dir == s))


def _with_ruffieu(frame, sites, box):
    if abs(frame.lat0 - RUFFIEU[0]) > .20 or abs(frame.lon0 - RUFFIEU[1]) > .30:
        return sites
    x, y, _ = frame.geodetic_to_enu(*RUFFIEU, 0.)
    if (box[0]-70. <= x <= box[2]+70. and box[1]-70. <= y <= box[3]+70.
            and all(math.hypot(x-s.point[0], y-s.point[1]) > 24. for s in sites)):
        return (*sites, Site('ruffieu-d31-north', (float(x), float(y)), '', 30, 350.))
    return sites


def _draw(mesh, pos, direction):
    import frroadmesh as fr
    import frwarningsmesh as warning
    import signmesh as sm

    mesh.transform(pos, direction)
    warning.draw(mesh, 'A17', size=BOARD_WIDTH, centre_z=2.38)
    fr.board(mesh, BOARD_WIDTH, .30, 1.85, sm.WHITE, r=.035)
    fr.lettering(mesh, 'VITESSE RESPECTÉE', 1.90, .059, .71)
    fr.lettering(mesh, '= FEU VERT', 1.79, .059, .71)
    mesh.box(sm.METAL, (0., .067, 1.365), (.034, .035, 1.405))


def build(frame, box, sites, roads, *, ground, obstacles=None, crossing_points=(), paved=()):
    """Fit one controlled approach per confirmed direction. Signs and signals each have a tile owner."""
    sites = _with_ruffieu(frame, sites, box)
    if not sites or not roads:
        return [], None
    import radars
    import signmesh as sm

    nearby = [s for s in sites if (box[0]-70. <= s.point[0] <= box[2]+70. and box[1]-70. <= s.point[1] <= box[3]+70.)]
    if not nearby:
        return [], None
    network = radars.Network([(fid, sp, line, sp.width) for fid, sp, line, _ in roads
                              if sp.cls in LOCAL_ROADS and not sp.link and sp.kind == 'paved'])
    pavement = signplacement.pavement([(sp.width / 2., line) for _, sp, line, _ in roads] + list(paved))
    obstacles = obstacles or signplacement.Context()
    cross = np.asarray(crossing_points, np.float64).reshape(-1, 2)
    mesh, rows = sm.Mesh((*box[:2], 0.)), []
    for site in nearby:
        point = np.asarray(site.point)
        if len(cross) and np.any(np.linalg.norm(cross - point, axis=1) <= 16.):
            continue
        ranked = [(radars._project(r, point), r) for r in network.near(point, 13.)]
        ranked.sort(key=lambda a: (a[0][2], a[1].fid))
        if not ranked:
            continue
        (station, tangent, distance, centre), road = ranked[0]
        limit = site.limit or road.spec.kmh
        if limit is None or not 20 <= limit <= 50 or distance > road.width / 2 + 5.:
            continue
        # A reward light is a standalone signal. Never override crossing or junction control.
        if any(hit[2] <= 3. and abs(float(np.dot(hit[1], tangent))) < .80 for hit, _ in ranked[1:]):
            continue
        for side in _directions(road, site, tangent, centre):
            direction = tangent * side
            sensor = radars._upstream(network, road, station, side, MIN_REACH)
            if sensor is None:
                continue
            base = _mount((), centre, direction, road.width, offset=.73, clear=pavement,
                          obstacles=obstacles, ground=ground)
            if base is None:
                continue
            if geotiles.box_owns(box, *base[:2]):
                lane_half = road.width / (2. if road.spec.oneway else 4.)
                right = np.array((direction[1], -direction[0]))
                lane = centre if road.spec.oneway else centre + lane_half * right
                lane_z, = ground(np.atleast_2d(lane))
                if math.isfinite(lane_z):
                    heading = math.degrees(math.atan2(direction[1], direction[0]))
                    rows.append([f'{site.ident}:{side}', *map(float, lane), float(lane_z), heading,
                                 max(1., lane_half-.07), int(limit), *base])
            for warning_distance in LOOKAHEAD:
                approach = radars._upstream(network, road, station, side, warning_distance)
                if approach is None:
                    continue
                sign_road, at, axes = approach
                eyes = [at - axes * d for d in (8., 18.)]
                pos = _mount(eyes, at, axes, sign_road.width, offset=.95, clear=pavement,
                             obstacles=obstacles, ground=ground, board=True)
                if pos is not None:
                    if geotiles.box_owns(box, *pos[:2]):
                        _draw(mesh, pos, axes)
                    break
    return rows, mesh if mesh.t else None

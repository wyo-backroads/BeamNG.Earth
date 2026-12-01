"""French AB2 advance signs from mapped junction-priority evidence."""
from dataclasses import dataclass
from itertools import combinations
import json
import math
import re

import numpy as np

import dmath
import dnp
import frlocaldirections as local
import frroadmesh
import furniture
import geotiles
import mapgeom
import signmesh as sm
import signplacement


SIGNATURE = 'fr-point-priority-1'
MARGIN_M = 210.
CONTROL_REACH_M = 31.
STATIONS = (150., 140., 160., 130., 120., 110., 100., 90., 80., 70.)
MAINS = frozenset(('trunk', 'primary', 'secondary', 'tertiary'))
CLASSES = {'stop': 'stop', 'give_way': 'yield'}
CODES = {'AB2': 'warning', 'AB3A': 'yield', 'AB4': 'stop', 'AB6': 'permanent'}
CONTROLS = frozenset(('stop', 'yield'))
SIDE = {'forward': 1, 'backward': -1}
COMPASS = {v: i*45. for i, v in enumerate(('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'))}
WIDTH = 1.15


@dataclass(frozen=True)
class Site:
    ident: str
    point: tuple
    kind: str
    side: int = 0
    bearing: float | None = None
    all_way: bool = False


def _kind(value):
    tokens = re.split(r'[,;](?![^\[]*\])', str(value).strip().upper())
    kinds = {CODES[t] for word in tokens if (t := word.strip().removeprefix('FR:')) in CODES}
    return next(iter(kinds)) if len(kinds) == 1 else None


def _bearing(value):
    try:
        degrees = float(COMPASS.get(str(value).upper(), value))
    except (TypeError, ValueError):
        return None
    return degrees % 360. if math.isfinite(degrees) and 0. <= degrees <= 360. else None


def _source(feats):
    cached = feats.__dict__.get('_fr_priority_warning_nodes')
    if cached is not None:
        return cached
    classes = feats.attrs.get('class')
    tags = feats.attrs.get('tags')
    source = feats.attrs.get('src_record', feats.ids)
    found = []
    if classes is not None:
        keep = (feats.kind == mapgeom.POINT) & np.isin(classes, (*CLASSES, 'road_sign', 'traffic_sign'))
        for i in np.flatnonzero(keep):
            try:
                values = json.loads(str(tags[i])) if tags is not None else {}
            except (ValueError, TypeError):
                continue
            if not isinstance(values, dict):
                continue
            direction = str(values.get('traffic_sign:direction', values.get('direction', ''))).strip().lower()
            kind = _kind(values.get('traffic_sign')) or CLASSES.get(classes[i])
            selected = {side: scoped for key, side in SIDE.items()
                        if (scoped := _kind(values.get(f'traffic_sign:{key}'))) is not None}
            if not selected and kind is not None:
                selected[SIDE.get(direction, 0)] = kind
            if not selected:
                continue
            parts = feats.parts(i)
            if not parts or not parts[0] or len(parts[0][0]) != 1:
                continue
            origin = str(source[i]).split('@', 1)[0]
            ident = origin if re.fullmatch(r'n\d+', origin) else str(feats.ids[i])
            all_way = (str(values.get('stop', '')).lower() in ('all', 'all_way', 'all-way')
                       or str(values.get('traffic_sign', '')).lower() == 'stop:all')
            angle = _bearing(direction)
            point = tuple(map(float, parts[0][0][0, :2]))
            found.extend((ident, point, code, side, angle if not side else None, all_way)
                         for side, code in selected.items())
    feats.__dict__['_fr_priority_warning_nodes'] = found
    return found


def mapped(frame, cells):
    """Read mapped AB2, AB6 and stop/yield point evidence from already loaded cells."""
    found = {}
    for feats in cells:
        for ident, ll, kind, side, bearing, all_way in _source(feats):
            found.setdefault((ident, kind, side), (ll, bearing, all_way))
    if not found:
        return []
    ordered = sorted(found.items())
    lon, lat = np.array([ll for _, (ll, _, _) in ordered]).T
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
    return [Site(ident, (float(a), float(b)), kind, side, bearing, all_way)
            for a, b, ((ident, kind, side), (_, bearing, all_way)) in zip(x, y, ordered)]


def has_controls(sites, box):
    return any((site.kind in CONTROLS and local._near_box(box, site.point, MARGIN_M))
               or (site.kind == 'warning' and local._near_box(box, site.point, 25.)) for site in sites)


def _direction(site, travel, sense):
    if site.side:
        return site.side == sense
    if site.bearing is None:
        return True
    angle = math.radians(site.bearing)
    # Numeric directions on physical sign nodes are the direction the face looks.
    return dnp.dot(travel, (dmath.sin(angle), dmath.cos(angle))) <= -.70


def _course(line, point):
    station, = furniture._project(line, np.atleast_2d(point))
    (q,), (axis,) = furniture._at(line, np.array([station]))
    return station, q, axis, dnp.norm(point-q[:2])


def _control_arm(site, arms):
    ranked = []
    for arm in arms:
        if not arm.allows(False):
            continue
        station, _, axis, distance = _course(arm.line, site.point)
        if (2.25 <= station <= CONTROL_REACH_M and distance <= arm.spec.width/2+1.5
                and _direction(site, -axis, -arm.sense)):
            ranked.append((distance, arm.key))
    ranked.sort()
    if ranked and (len(ranked) == 1 or ranked[1][0]-ranked[0][0] > .85):
        return ranked[0][1]
    return None


def _through_pair(arms):
    pairs = []
    for a, b in combinations(arms, 2):
        if a.spec.cls not in MAINS or a.spec.cls != b.spec.cls or a.spec.urban or b.spec.urban:
            continue
        ray_a, ray_b = local._incoming_direction(a), local._incoming_direction(b)
        if dnp.dot(ray_a, ray_b) > -.86*local._length(ray_a)*local._length(ray_b):
            continue
        sides = [c for c in arms if c is not a and c is not b]
        linked = (a.way is not None and a.way == b.way)
        higher = all(furniture.priority_rank(a.spec) > furniture.priority_rank(c.spec) for c in sides)
        if linked or higher:
            pairs.append((a, b))
    return pairs[0] if len(pairs) == 1 else None


def _explicit(site, roads):
    ranked = []
    point = np.asarray(site.point)
    for fid, spec, line, *_ in roads:
        if spec.cls not in MAINS or spec.link or spec.kind != 'paved' or len(line) < 2:
            continue
        xy = line[:, :2]
        if np.any(point < xy.min(0)-13.) or np.any(point > xy.max(0)+13.):
            continue
        station, q, axis, distance = _course(line, point)
        if distance > max(10., spec.width/2+6.):
            continue
        for sense in (spec.dir,) if spec.oneway else (-1, 1):
            if not sense or not _direction(site, axis*sense, sense):
                continue
            relative = point-q[:2]
            offset = dnp.dot(relative, local._right(axis*sense))
            if offset < -1. or (not spec.oneway and not site.side and site.bearing is None and offset < 1.25):
                continue
            ranked.append((distance, fid, sense, q, axis*sense, spec, offset, station, line))
    ranked.sort(key=lambda item: item[:3])
    if not ranked or len(ranked) > 1 and ranked[1][0]-ranked[0][0] < 1.0:
        return None
    _, _, sense, q, axis, spec, offset, station, line = ranked[0]
    before = np.clip(station-sense*np.array([10., 23.]), 0., furniture._arclen(line)[-1])
    eyes, _ = furniture._at(line, before)
    return q, axis, spec, offset, eyes[:, :2]


def _inferred(graph, controls, signals, box):
    if not controls or signals is None:
        return
    points = np.array([site.point for site in controls])
    ends = {tuple(point) for _, line, _, _ in graph.parts for point in line[[0, -1]]
            if local._near_box(box, point, MARGIN_M-CONTROL_REACH_M)}
    visited = set()
    for point in sorted(ends):
        at = np.asarray(point)
        close = np.flatnonzero(dnp.norm(points-at[:2], axis=1) <= CONTROL_REACH_M+1.)
        if not len(close) or (len(signals) and np.any(dnp.norm(signals-at[:2], axis=1) < 38.)):
            continue
        arms = [a for a in graph.arms(at[:2], 1.25) if abs(a.vertex[2]-at[2]) < .9]
        if len(arms) not in (3, 4) or any(a.ring or a.spec.link or furniture.priority_rank(a.spec) is None for a in arms):
            continue
        key = frozenset(a.key for a in arms)
        if key in visited:
            continue
        visited.add(key)
        through = _through_pair(arms)
        if through is None or any(controls[i].all_way for i in close):
            continue
        stopped = {_control_arm(controls[i], arms) for i in close}
        side_arms = {a.key for a in arms if all(a is not b for b in through) and a.allows(False)}
        if side_arms and side_arms <= stopped and all(a.key not in stopped for a in through):
            for arm, downstream in (through, through[::-1]):
                if arm.allows(False) and downstream.allows(True):
                    yield arm, at


def _face(mesh, point, travel):
    from frinterchangewarnings import CURVE_HEIGHT, _triangle

    mesh.transform(point, travel)
    centre = 1.45 + CURVE_HEIGHT/2
    mesh.box(sm.METAL, (0., .064, 1.04), (.034, .034, 1.27))
    _triangle(mesh, centre)
    cross = ((-.067, -.237), (.067, -.237), (.067, -.05), (.247, -.05), (.247, .035), (.067, .035),
             (.067, .237), (-.067, .237), (-.067, .035), (-.247, .035), (-.247, -.05), (-.067, -.05))
    # Three flat bars avoid a fan triangulation over the concave pictogram.
    for a, b, c, d in ((0, 1, 6, 7), (2, 3, 4, 5), (10, 11, 8, 9)):
        mesh.face(sm.print_ink(sm.BLACK), [(cross[i][0], frroadmesh.LETTERING_Y, centre+cross[i][1])
                                         for i in (a, b, c, d)])


def _mount(road, axes, spec, eyes, offset, clear):
    right = local._right(axes)
    shoulder = spec.width/2 + WIDTH/2 + 1.0
    for verge in (max(offset, shoulder), shoulder+1.0, shoulder+2.1, shoulder+3.4):
        q = road[:2]+right*verge
        if not clear.face(q, road[2], axes, WIDTH, eyes):
            continue
        z = clear.obstacles.z(q, road[2])
        if np.isfinite(z) and abs(z-road[2]) <= 1.45:
            return (float(q[0]), float(q[1]), z)
    return None


def _owns(box, road, travel, spec, offset=0.):
    shoulder = max(offset, spec.width/2 + WIDTH/2 + 1.0)
    return geotiles.box_owns(box, *(road[:2]+local._right(travel)*shoulder))


def add(frame, roads, box, country_at, mesh, *, mapped_sites=(), signals=None, roundabouts=(), way_ids=None,
        context_roads=(), ground=None, obstacles=None, decks=(), guardrails=(), pavement_rings=(), occupied=()):
    """Keep one AB2 per verified rural through approach or mapped sign direction."""
    nearby = [s for s in mapped_sites if local._near_box(box, s.point, MARGIN_M)]
    controls = [s for s in nearby if s.kind in CONTROLS]
    explicit = [s for s in nearby if s.kind == 'warning']
    if not (controls or explicit):
        return []
    roads = tuple(roads)
    view = (*roads, *context_roads)
    pairs = ((s, hit) for s in explicit if (hit := _explicit(s, view)) is not None)
    pavement = signplacement.pavement([(sp.width/2, line) for _, sp, line, _ in roads if len(line) >= 2]
                                     + [(half, line) for line, half in decks], pavement_rings)
    clear = local.Clearance(box, lambda x, y, z: country_at(x, y, z) == 'FR', pavement,
                            obstacles or signplacement.Context(ground=ground), local.barrier_context(guardrails),
                            [(np.asarray(p)[:2], 9.0, None) for p in occupied])
    result, exact = [], []

    def draw(ident, pos, travel, source, distance=None):
        _face(mesh, pos, travel)
        clear.occupied.append((np.asarray(pos)[:2], 9.0, None))
        result.append(dict(id=ident, kind='priority-warning', code='AB2', pos=pos, into=travel.tolist(),
                           source=source, distance_to_entry_m=distance))

    for site, (road, axes, spec, offset, eyes) in pairs:
        if any(dnp.norm(road[:2]-p) < 6. and dnp.dot(axes, direction) > .9 for p, direction in exact):
            continue
        exact.append((road[:2], axes))
        if _owns(box, road, axes, spec, offset) and (pos := _mount(road, axes, spec, eyes, offset, clear)) is not None:
            draw(site.ident, pos, axes, 'mapped')
    if not controls or not any(spec.cls in MAINS and not spec.urban for _, spec, *_ in view):
        return result
    graph = local.RoadGraph(view, way_ids or {}, roundabouts)
    permanent = [s for s in nearby if s.kind == 'permanent']
    for arm, at in _inferred(graph, controls, signals, box):
        if country_at(*at) != 'FR':
            continue
        line = local._approach_line(graph, arm, reach=max(STATIONS)+25., stop_at_junction=True)
        length = furniture._arclen(line)[-1]
        if any(_course(line, s.point)[3] <= arm.spec.width/2+5. for s in permanent):
            continue
        source_positions = [(_course(line, p), axis) for p, axis in exact]
        if any(45. <= s <= MARGIN_M and setback <= 6. and dnp.dot(-outward, axis) >= .88
               for (s, _, outward, setback), axis in source_positions):
            continue
        distances = [distance for distance in STATIONS if distance+9. < length]
        if not distances:
            continue
        nominal, axis = furniture._at(line, np.array([distances[0]]))
        if not _owns(box, nominal[0], -axis[0], arm.spec):
            continue
        for distance in distances:
            p, outward = furniture._at(line, np.array([distance, min(length, distance+12.), min(length, distance+24.)]))
            if (pos := _mount(p[0], -outward[0], arm.spec, p[1:, :2], 0., clear)) is not None:
                lat, lon, _ = frame.enu_to_geodetic(*at)
                ident = f'{graph.ids[arm.part]}/{lat:.7f},{lon:.7f}/{arm.sense}'
                draw(ident, pos, -outward[0], 'side-road-controls', int(distance))
                break
    return result

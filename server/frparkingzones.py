"""French B6b1 no-parking zone entrances with an explicitly mapped M4f weight."""
import math
import re

import numpy as np

import dmath
import dnp
import frroadmesh
import furniture
import geotiles
import mapgeom
import signmesh as sm
import signplacement


SIGNATURE = 'fr-parking-zones-2'
WIDTH = .74
PLATE_HEIGHT = .24
# March 2023 Street View reference supplied for the Rue du N approach in Calais.
# OSM calls the matching approach way Rue du Nord. Coordinates are surveyed
# estimates for the sign and an upstream point, both in latitude/longitude.
SITES = (
    ('calais-rue-du-n-no-parking', (50.96657, 1.87344), 1076669703, (50.96638, 1.87352), '3,5 t'),
)
TAG_DIRECTION = {'forward': 1, 'backward': -1}
WEIGHT = re.compile(r'M4F\[(\d{1,2}(?:[.,]\d{1,2})?)\s*T\]')


def _sign(raw):
    """Parse the exact entry sign code and avoid broadening an unknown M4 plate."""
    tokens = {t.strip().removeprefix('FR:') for t in re.split(r'[,;](?![^\[]*\])', raw.upper())}
    if 'B6B1' not in tokens:
        return None
    plates = {token for token in tokens if token.startswith('M')}
    if not plates:
        return ''
    if len(plates) == 1 and (m := WEIGHT.fullmatch(plates.pop())):
        if float(m[1].replace(',', '.')) > 0.:
            return m[1].replace('.', ',')+' t'
    return None


def mapped(frame, cells):
    """Read exact sign nodes once per infrastructure layer, without new map requests."""
    from shelters import _tags

    found = {}
    for feats in cells:
        tags = feats.attrs.get('tags')
        if tags is None:
            continue
        cached = feats.__dict__.get('_fr_parking_zones')
        if cached is None:
            cached = []
            source = feats.attrs.get('src_record', feats.ids)
            owned = True if feats.own is None else feats.own
            for i in np.flatnonzero((feats.kind == mapgeom.POINT) & owned):
                if 'b6b1' not in str(tags[i]).lower():
                    continue
                values = _tags(feats, int(i))
                direction = values.get('direction', '')
                candidates = [(side, weight) for key, side in TAG_DIRECTION.items()
                              if (weight := _sign(values.get('traffic_sign:'+key, ''))) is not None]
                if not candidates and direction in ('', *TAG_DIRECTION):
                    if (weight := _sign(values.get('traffic_sign', ''))) is not None:
                        candidates = [(TAG_DIRECTION.get(direction, 0), weight)]
                if not candidates:
                    continue
                parts = feats.parts(int(i))
                if not parts or not parts[0] or len(parts[0][0]) != 1:
                    continue
                point = parts[0][0][0, :2]
                ident = str(source[i]).split('@', 1)[0] or str(feats.ids[i])
                cached.extend((ident, point, side, weight) for side, weight in candidates)
            feats.__dict__['_fr_parking_zones'] = cached
        for ident, point, side, weight in cached:
            found[(ident, side)] = (point, weight)
    if not found:
        return []
    ordered = sorted(found.items())
    lon, lat = np.array([point for _, (point, _) in ordered]).T
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
    return [(ident, (float(a), float(b)), side, weight)
            for ((ident, side), (_, weight)), a, b in zip(ordered, x, y)]


def draw(mesh, position, travel, weight):
    mesh.transform(position, travel)
    # Leave the post behind both faces, with its foot below finished ground.
    mesh.box(sm.METAL, (0., .065, .99), (.034, .034, 1.19))
    centre = 1.94
    if weight:
        plate = 1.28
        frroadmesh.board(mesh, .52, PLATE_HEIGHT, plate, sm.WHITE, r=.030)
        frroadmesh.lettering(mesh, weight, plate, .15, .40, mixed=True)
    frroadmesh.board(mesh, WIDTH, WIDTH, centre, sm.WHITE, sm.RED, r=.035)

    # Ring and diagonal are the standard no-parking symbol on the square board.
    y = frroadmesh.LETTERING_Y
    radius = .225
    rim = [(radius*dmath.cos(i*math.tau/32), radius*dmath.sin(i*math.tau/32)) for i in range(32)]
    red, blue = sm.print_ink(sm.RED), sm.print_ink(sm.BLUE)
    inner = .79
    mesh.face(blue, [(x*inner, y, centre+z*inner) for x, z in rim])
    for i, a in enumerate(rim):
        b = rim[(i+1) % len(rim)]
        mesh.face(red, [(x*k, y, centre+z*k) for (x, z), k in ((a, 1.), (b, 1.), (b, inner), (a, inner))])
    diag = .115
    mesh.face(red, [(x, y-sm.PRINT_GAP_M, centre+z) for x, z in
                    ((-diag-.021, diag-.021), (diag-.021, -diag-.021),
                     (diag+.021, -diag+.021), (-diag+.021, diag+.021))])


def _match(roads, at, way_ids, road_way, approach, source_dir):
    candidates = []
    for fid, spec, line, low, high in roads:
        if road_way is not None and way_ids.get(fid) != road_way:
            continue
        if road_way is None and (spec.cls in ('motorway', 'trunk') or spec.link or not spec.oneway and not source_dir):
            continue
        reach = 24. if road_way is not None else min(12., spec.width/2+3.)
        if np.any(at < low-reach) or np.any(at > high+reach):
            continue
        station = furniture._project(line, at[None, :])[0]
        points, tangents = furniture._at(line, np.array([station]))
        point, tangent = points[0], tangents[0]
        if approach is not None:
            direction = spec.dir if spec.oneway else (1 if dnp.dot(tangent, approach) > 0. else -1)
            if dnp.dot(tangent*direction, approach) <= .7*dnp.norm(approach):
                continue
        else:
            direction = source_dir or spec.dir
            if spec.oneway and direction != spec.dir:
                continue
        distance = dnp.norm(point[:2]-at)
        travel = tangent*direction
        across = np.array([travel[1], -travel[0]])
        offset = float(dnp.dot(at-point[:2], across))
        if direction in (-1, 1) and distance < reach and (road_way is not None or offset >= -1.):
            candidates.append((distance, str(fid), spec, point, travel, offset))
    if not candidates:
        return None
    distance, _, spec, point, travel, offset = min(candidates, key=lambda row: row[:2])
    if road_way is None and any(row[0] < distance+1.25 and
            (dnp.norm(row[3][:2]-point[:2]) > 1.2 or dnp.dot(row[4], travel) < .96) for row in candidates):
        return None
    return spec, point, travel, offset


def add(frame, roads, box, mesh, *, way_ids, ground, obstacles, decks, guardrails, occupied=(), sites=None,
        mapped_sites=(), country_at=None):
    """Mount the zone entrance beside an unambiguous entering road."""
    from frlocaldirections import barrier_context

    def nearby(at):
        return box[0]-15. <= at[0] < box[2]+15. and box[1]-15. <= at[1] < box[3]+15.

    candidates = []
    for ident, location, road_way, before, weight in (SITES if sites is None else sites):
        at = np.asarray(frame.geodetic_to_enu(*location, 0.))[:2]
        if nearby(at):
            approach = at-np.asarray(frame.geodetic_to_enu(*before, 0.))[:2]
            candidates.append((ident, at, road_way, approach, 0, weight))
    candidates.extend((ident, np.asarray(at), None, None, direction, weight)
                      for ident, at, direction, weight in mapped_sites if nearby(at))
    if not candidates:
        return []
    paved = [(fid, spec, line, line[:, :2].min(0), line[:, :2].max(0)) for fid, spec, line, _ in roads
             if spec.kind == 'paved' and len(line) >= 2]
    result, fitted = [], []
    occupied = list(occupied)
    clear = obstacles if obstacles is not None else signplacement.Context(ground=ground)
    pavement = None
    for ident, at, road_way, approach, source_dir, weight in candidates:
        matched = _match(paved, at, way_ids, road_way, approach, source_dir)
        if matched is None:
            continue
        spec, point, travel, offset = matched
        if any(dnp.norm(point[:2]-p) < 2. and dnp.dot(travel, d) > .94 for p, d in fitted):
            continue
        across = np.array([travel[1], -travel[0]])
        shoulder = spec.width/2 + 1.1
        if pavement is None:
            pavement = signplacement.pavement([(sp.width/2, line) for _, sp, line, _ in roads if len(line) >= 2]
                                              + [(half, line) for line, half in decks])
            rails = barrier_context(guardrails)
        for verge in (max(shoulder, offset), shoulder + 1.4, shoulder + 2.6, shoulder + 4.2):
            q = point[:2]+across*verge
            a, _, b = signplacement.span(q, travel, WIDTH)
            if (not pavement.visible(a, b, .45) or not rails.visible(a, b, .42)
                    or not clear.visible(a, b, .18)
                    or any(dnp.norm(q-other) < 2.5 for other in occupied)):
                continue
            z = clear.z(q, point[2])
            if (not np.isfinite(z) or abs(z-point[2]) > 2.1
                    or country_at is not None and country_at(*q, z) != 'FR'):
                continue
            # Pick the same roadside point in adjacent tiles before assigning its owner.
            occupied.append(q)
            fitted.append((point[:2], travel))
            if geotiles.box_owns(box, *q):
                position = (float(q[0]), float(q[1]), z)
                draw(mesh, position, travel, weight)
                name = f'Stationnement interdit {weight}' if weight else 'Stationnement interdit'
                result.append({'id': ident, 'kind': 'no-parking-zone', 'code': 'B6b1', 'name': name,
                               'pos': position})
            break
    return result

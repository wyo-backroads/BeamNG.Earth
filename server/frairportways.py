"""French landside airport markers and directional panels on verified access roads."""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import re

import numpy as np

import frdestinations
import frroadmesh
import furniture
import geotiles
import signmesh as sm
import signplacement

VERSION = 'fr-airport-wayfinding-1'
DATA = Path(__file__).with_name('data') / 'fr_airport_grounds.json'
PUBLIC_ROADS = {'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street', 'service'}
RESTRICTED = {'private', 'no', 'permit', 'delivery', 'emergency', 'customers', 'military'}
NO_SIGN_SUBCLASS = {'parking_aisle', 'driveway', 'alley'}
OWN_HALO_M = 48.


@dataclass(frozen=True)
class Airport:
    code: str
    name: str
    latitude: float
    longitude: float
    radius: float


@dataclass(frozen=True)
class Approach:
    airport: str
    way: int
    at: tuple
    toward: tuple
    panels: tuple
    arrow: bool


@lru_cache(maxsize=1)
def catalogue():
    data = json.loads(DATA.read_text(encoding='utf-8'))
    return (tuple(Airport(*row) for row in data['airports']),
            tuple(Approach(row['airport'], row['way'], tuple(row['at']), tuple(row['toward']),
                           tuple(tuple(panel) for panel in row['panels']), row['arrow']) for row in data['approaches']))


def nearby(frame, box):
    airports, _ = catalogue()
    lat, lon, _ = frame.enu_to_geodetic((box[0] + box[2]) / 2., (box[1] + box[3]) / 2., 0.)
    pad = math.hypot(box[2] - box[0], box[3] - box[1]) / 2. + OWN_HALO_M
    north = [(airport.latitude - lat) * 111195. for airport in airports]
    east = [(airport.longitude - lon) * (111195. * math.cos(math.radians(lat))) for airport in airports]
    return [(airport, np.asarray(frame.geodetic_to_enu(airport.latitude, airport.longitude, 0.)[:2]))
            for airport, x, y in zip(airports, east, north) if math.hypot(x, y) <= airport.radius + pad]


def _tags(source):
    if not source:
        return {}
    from frrouteinfo import _value
    from shelters import _tags as feature_tags

    feats, i, _ = source
    tags = feature_tags(feats, i)
    fields = ('name', 'access', 'vehicle', 'motor_vehicle', 'service', 'subclass',
              'destination', 'destination:forward', 'destination:backward')
    return {key: (tags.get(key) or _value(feats, i, 'osm_' + key.replace(':', '_'))
                  or _value(feats, i, key) or '').strip() for key in fields}


def _labels(value):
    """Recognize plain airport destinations. Lane variants require lane boards."""
    if '|' in value:
        return ()
    parts = []
    for text in value.split(';'):
        text = sm.clean(text)
        normalized = frdestinations.key(text)
        for kind, pattern in (
            ('departures', r'^DEPARTS?\b'), ('arrivals', r'^ARRIVEES?\b'), ('dropoff', r'^DEPOSE MINUTE\b'),
            ('terminal', r'^(?:TERMINA(?:L|UX)|AEROGARE|ORLY [1-4]|HALL [A-Z0-9])\b'),
            ('parking', r'^(?:PARKINGS?|PARCS? DE STATIONNEMENT|P\s*\d+[A-Z]?|LONGUE DUREE PR|LONGUE DUREE PX)\b'),
            ('rental', r'^(?:LOCATION DE VOITURES|VOITURES DE LOCATION)\b'),
            ('train', r'^GARE (?:TGV|CDG|SNCF)\b'),
        ):
            if re.search(pattern, normalized):
                # Trim combinations that include a second destination without a separator.
                parts.append((kind, text[:42]))
                break
    # Public parking alone is not enough to establish an airport approach.
    return tuple(dict.fromkeys(parts))[:3]


def _airport_road(tags):
    value = frdestinations.key(tags.get('name', ''))
    return bool(re.search(r'\b(?:AEROPORT|AEROGARE|TERMINAL|DEPOSE MINUTE)\b', value))


def _public(spec, tags, reviewed=False):
    if (spec.kind != 'paved' or spec.cls not in PUBLIC_ROADS or (spec.kmh or 50) > 90
            or any(tags.get(k, '').casefold() in RESTRICTED for k in ('access', 'vehicle', 'motor_vehicle'))
            or any(tags.get(k, '').casefold() in NO_SIGN_SUBCLASS for k in ('service', 'subclass'))):
        return False
    return reviewed or spec.cls != 'service' or bool(
        _airport_road(tags) or _labels(tags.get('destination', ''))
        or any(tags.get(k, '').casefold() in ('yes', 'public', 'permissive', 'designated')
               for k in ('access', 'vehicle', 'motor_vehicle')))


def _coord(frame, ll):
    return np.asarray(frame.geodetic_to_enu(*ll, 0.)[:2])


def _near_box(box, point):
    return (box[0] - OWN_HALO_M <= point[0] <= box[2] + OWN_HALO_M
            and box[1] - OWN_HALO_M <= point[1] <= box[3] + OWN_HALO_M)


def _candidate(run, station, direction):
    fid, spec, line, tags = run
    (xyz,), (tangent,) = furniture._at(line, np.array([station]))
    into = tangent * direction
    right = np.array([into[1], -into[0]])
    return xyz, into, right, spec.width / 2.


def _reviewed(frame, box, runs, way_ids, ports, reviews):
    result = []
    for review in reviews:
        if review.airport not in ports:
            continue
        at = _coord(frame, review.at)
        if not _near_box(box, at):
            continue
        target = _coord(frame, review.toward) - at
        target /= max(np.linalg.norm(target), 1.e-5)
        matches = []
        for run in runs:
            fid, spec, line, tags = run
            if way_ids.get(fid) != review.way or not _public(spec, tags, reviewed=True):
                continue
            station = float(furniture._project(line, at[None])[0])
            xyz, forward, _, _ = _candidate(run, station, 1)
            off = float(np.linalg.norm(xyz[:2] - at))
            agreement = float(forward @ target)
            direction = 1 if agreement > 0. else -1
            if off <= 7. and abs(agreement) > .80 and (not spec.oneway or spec.dir == direction):
                matches.append((off, str(fid), run, station, direction))
        if matches:
            _, _, run, station, direction = min(matches, key=lambda x: x[:2])
            result.append((review.airport, review.panels, review.arrow, run, station, direction, 'osm'))
    return result


def _live(box, runs, located, reviewed_ways, way_ids):
    for run in runs:
        fid, spec, line, tags = run
        if way_ids.get(fid) in reviewed_ways or not _public(spec, tags):
            continue
        if spec.oneway and spec.dir not in (-1, 1):
            continue
        length = furniture._arclen(line)[-1]
        if length < 24.:
            continue
        directions = (spec.dir,) if spec.oneway else (1, -1)
        for direction in directions:
            panels = _labels(tags.get('destination:forward' if direction == 1 else 'destination:backward', ''))
            if spec.oneway and not panels:
                panels = _labels(tags.get('destination', ''))
            # A one-way, mapped drop-off lane supplies its own explicit destination.
            named = _labels(tags.get('name', ''))
            if not panels and spec.oneway and named and named[0][0] in ('arrivals', 'departures', 'dropoff'):
                panels = named
            known_access = _airport_road(tags) or any(k in ('terminal', 'arrivals', 'departures', 'dropoff') for k, _ in panels)
            if not known_access:
                continue
            identity = not panels
            # A named airport road may display an ID sign, never a turn guessed from the airport centroid.
            if identity and not spec.oneway and direction == -1:
                continue
            distance = min(68., .35 * length)
            station = distance if direction == 1 else length - distance
            point, _, _, _ = _candidate(run, station, direction)
            if not _near_box(box, point):
                continue
            near = sorted((float(np.linalg.norm(point[:2] - xy)), ap.code, ap) for ap, xy in located)
            if not near or near[0][0] > min(near[0][2].radius, 1700. if identity else 2500.):
                continue
            if len(near) > 1 and near[1][0] - near[0][0] < 280.:
                continue
            ap = near[0][2]
            yield (ap.code, panels or (('identity', ap.name),), not identity, run, station, direction, 'mapped')


def _mount(candidate, ground, pavement, obstacles, barriers, occupied, country_at):
    _, _, _, run, station, direction, _ = candidate
    xyz, into, right, half = _candidate(run, station, direction)
    board_width = 2.2
    limits = board_width / 2. + .12
    for extra in (1.65, 2.25, 3.1, 4.0):
        q = xyz[:2] + right * (half + extra)
        reach = right * limits
        frame = (q - reach - into * .18, q + reach - into * .18,
                 q + reach + into * .18, q - reach + into * .18)
        if (not pavement.clear_polygon(frame, .16) or not obstacles.clear_polygon(frame, .21)
                or not barriers.clear_polygon(frame, .24) or not country_at(*q, 0.) == 'FR'
                or any(np.linalg.norm(q - p) < separation for p, separation in occupied)):
            continue
        # Reject steep embankments and the levels above or below layered airport roads.
        probes = np.array((q, q + .32 * into, q - .32 * into, q + .32 * right, q - .32 * right))
        elevations = np.asarray(ground(probes[:, 0], probes[:, 1]) if ground is not None else [xyz[2]]*5).reshape(-1)
        if (len(elevations) != 5 or not np.isfinite(elevations).all() or np.ptp(elevations) > .33
                or abs(float(elevations[0]) - xyz[2]) > 1.10):
            continue
        return (float(q[0]), float(q[1]), float(elevations[0])), into
    return None


def _draw(mesh, pos, into, code, panels, arrow):
    mesh.transform(pos, into)
    width, row_h = 2.2, .25
    bottom = 1.56
    upper = len(panels) * row_h + .32
    centre = bottom + upper / 2.
    for x in (-.78, .78):
        mesh.box(sm.METAL, (x, .06, centre / 2.), (.035, .038, centre / 2.))
    frroadmesh.board(mesh, width, upper, centre, sm.BLUE, r=.065)
    header = bottom + upper - .166
    frroadmesh.pictogram(mesh, 'airport', -.79, header, .24, white=True)
    frroadmesh.lettering(mesh, f'AÉROPORT {code}', header, .15, 1.30, white=True, x=.045)
    for i, (role, label) in enumerate(panels):
        y = bottom + (len(panels) - i - .48) * row_h
        if role == 'parking':
            frroadmesh.pictogram(mesh, 'parking', -.82, y, .165, white=True)
        width = 1.26 if role == 'parking' else 1.40 if arrow else 1.9
        frroadmesh.lettering(mesh, label, y, .139, width, white=True, x=-.055 if arrow else 0.)
    if arrow:
        frroadmesh._rural_arrow(mesh, .875, centre - .15, 'straight', sm.WHITE)


def add(frame, roads, box, mesh, *, way_ids, country_at, ground=None, obstacles=None,
        decks=(), guardrails=(), pavement_rings=(), occupied=(), sources=None):
    """Add signs only to intact public ground approaches that clear local rendered scenery."""
    located = nearby(frame, box) if roads else ()
    if not located:
        return []
    _, reviews = catalogue()
    ports = {ap.code for ap, _ in located}
    sources = sources or {}
    runs = [(fid, spec, np.asarray(line, float), _tags(sources.get(fid))) for fid, spec, line, _ in roads
            if len(line) >= 2 and spec.cls in PUBLIC_ROADS and spec.kind == 'paved']
    reviewed = _reviewed(frame, box, runs, way_ids, ports, reviews)
    plans = [*reviewed, *_live(box, runs, located, {r.way for r in reviews}, way_ids)]
    if not plans:
        return []
    from frlocaldirections import barrier_context

    pavement = signplacement.pavement([(spec.width / 2., line) for _, spec, line, _ in roads]
                                       + [(half, line) for line, half in decks], pavement_rings)
    barriers = barrier_context(guardrails)
    obstacles = obstacles or signplacement.Context()
    occupied = [(np.asarray(p[:2]), 2.3) for p in occupied]
    records, already = [], set()
    for plan in plans:
        code, panels, arrow, (fid, _, _, _), _, direction, provenance = plan
        key = (code, fid, direction)
        if key in already or len(records) >= 5:
            continue
        fit = _mount(plan, ground, pavement, obstacles, barriers, occupied, country_at)
        if fit is None:
            continue
        pos, into = fit
        if not geotiles.box_owns(box, *pos[:2]):
            continue
        if len(mesh.p) + 6000 > sm.MAX_VERTICES:
            break
        already.add(key)
        occupied.append((np.asarray(pos[:2]), 42.))
        _draw(mesh, pos, into, code, panels, arrow)
        records.append({'kind': 'fr-airport-wayfinding', 'airport': code, 'pos': list(pos), 'into': into.tolist(),
                        'labels': [label for _, label in panels], 'roles': [role for role, _ in panels],
                        'direction': 'ahead' if arrow else None, 'way': way_ids.get(fid), 'source': provenance})
    return records

"""City service arrow panels on verified exits from French roundabouts."""

from collections import defaultdict
import heapq
from itertools import count
import json
import math
import re

import numpy as np

import dnp
import frdestinations
import furniture
import mapgeom
import signmesh

SOURCE_MARGIN_M = 480.
ROUTE_REACH_M = 325.
ACCESS_M = 23.
MIN_RING_AREA_M2 = 260.
LARGE_RING_AREA_M2 = 520.
SERVICE_ROADS = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary'}
MAX_ARMS_PER_EXIT = 48
MAX_SERVICES_PER_EXIT = 3
FACILITIES = {
    'town_centre': ('centre', None), 'city_center': ('centre', None),
    'town_center': ('centre', None), 'city_centre': ('centre', None),
    'tourist_information': ('information', 'information'), 'visitor_center': ('information', 'information'),
    'tourist_information_center': ('information', 'information'),
    'hospital': ('hospital', 'hospital'),
    'parking': ('parking', 'parking'), 'parking_lot': ('parking', 'parking'),
    'parking_garage': ('parking', 'parking'), 'parking_structure': ('parking', 'parking'),
    'cathedral': ('culture', 'monument'), 'museum': ('culture', 'monument'), 'monument': ('culture', 'monument'),
    'castle': ('culture', 'chateau'), 'historic_monument': ('culture', 'monument'),
    'library': ('library', None), 'public_library': ('library', None),
    'stadium': ('sport', None), 'arena': ('sport', None),
    'university': ('education', None), 'college': ('education', None),
    'port': ('port', None), 'seaport': ('port', None), 'harbour': ('port', None), 'harbor': ('port', None),
    'ferry_terminal': ('port', 'ferry'),
    'airport': ('airport', 'airport'), 'aerodrome': ('airport', 'airport'), 'airport_terminal': ('airport', 'airport'),
    'train_station': ('transport', None), 'railway_station': ('transport', None),
    'suburb': ('district', None), 'quarter': ('district', None),
}
DISABLED = {'no', 'private', 'customers', 'employees', 'permit', 'closed', 'permanently_closed',
            'temporarily_closed', 'disused', 'abandoned'}
WORSHIP = {'church', 'place_of_worship'}
FACILITY_TAGS = re.compile('|'.join(map(re.escape, (*FACILITIES, *sorted(WORSHIP), '"information"',
                                                  'centre-ville', 'centre ville', 'railway', '"aeroway"'))), re.IGNORECASE)

# Sign faces in the supplied photos, anchored to the outgoing OSM branches.
# Road geometry © OpenStreetMap contributors, ODbL 1.0.
BAYONNE_CENTRE = (-1.48226, 43.48822)
BAYONNE_EXITS = (
    ('bayonne-saint-leon-paulmy', (23577363, 812929232), (-1.4819948, 43.4885703), (-1.4822544, 43.4888735), (
        {'names': ['CENTRE VILLE', 'HIRI BARNEA', 'CÒR DE VILA']},
        {'names': ['office de tourisme', 'turismo bulegoa', 'ofici de torisme'], 'symbol': 'information'},
        {'names': ['zone portuaire', 'portua-port']},
        {'names': ['arènes', 'zezen plaza-arenas']},
        {'names': ['Paulmy-Glacis', 'Champ de Foire'], 'symbol': 'parking'},
    )),
    ('bayonne-saint-leon-pampelune', (46761175,), (-1.4817376, 43.4882508), (-1.4814129, 43.4882154), (
        {'names': ['BAYONNE-Cathédrale', 'BAIONA-Katedrala', 'BAYOUNE-Catedrala']},
        {'names': ['Porte d’Espagne', 'Lautrec', 'Tour de Sault'], 'symbol': 'parking'},
        {'names': ['Château Neuf - I.U.T.']},
    )),
)


def _value(feats, key, i):
    col = feats.attrs.get(key)
    if col is not None and col[i] is not None:
        value = str(col[i]).strip()
        if value.casefold() not in ('nan', 'null', 'none'):
            return value
    return ''


def _token(value):
    return str(value or '').strip().lower().replace('-', '_').replace(' ', '_')


def _legend_key(value):
    return frdestinations.key(value).removeprefix('PARKING ').removeprefix('PARC DE STATIONNEMENT ')


def _classified(feats, i, tags):
    if (any(_token(value) in DISABLED for value in (tags.get('access'), _value(feats, 'operating_status', i)))
            or any(tags.get(key) == 'yes' for key in ('disused', 'abandoned'))):
        return None
    name = signmesh.clean(tags.get('name:fr') or tags.get('name') or _value(feats, 'name', i), False)
    if not name:
        return None
    values = [_token(value) for value in (
        tags.get('amenity'), tags.get('tourism'), tags.get('historic'), tags.get('leisure'),
        tags.get('building'), tags.get('class'), tags.get('industrial'), tags.get('place'), tags.get('aeroway'),
        _value(feats, 'basic_category', i), _value(feats, 'taxonomy', i), _value(feats, 'class', i))]
    if tags.get('tourism') == 'information' and tags.get('information') in ('office', 'visitor_centre'):
        values.insert(0, 'tourist_information')
    if tags.get('railway') == 'station':
        values.insert(0, 'railway_station')
    aeroway = _token(tags.get('aeroway'))
    if aeroway == 'terminal':
        values.insert(0, 'airport_terminal')
    name_key = frdestinations.key(name)
    if name_key in ('CENTRE VILLE', 'CENTRE HISTORIQUE'):
        values.insert(0, 'town_centre')
    if name_key.startswith('CATHEDRALE ') and WORSHIP.intersection(values):
        values.insert(0, 'cathedral')
    kind = next((value for value in values if value in FACILITIES), None)
    if kind is None:
        return None
    if kind in ('airport', 'airport_terminal', 'aerodrome'):
        if (aeroway and aeroway not in ('aerodrome', 'terminal') or
                _token(tags.get('operator:type')) == 'military' or
                _token(tags.get('military')) not in ('', 'no') or name_key.startswith('BASE AERIENNE')):
            return None
        # An airport area can span several kilometres. Its centre is no evidence of public road access.
        if feats.kind[i] != mapgeom.POINT and kind != 'airport_terminal':
            return None
    if kind.startswith('parking'):
        # Generic stubs, tiny private lots and single handicapped bays do not
        # warrant direction signs at the whole roundabout.
        capacity = str(tags.get('capacity', '')).strip()
        if capacity.isdigit() and int(capacity) < 24:
            return None
        if name_key in ('PARKING', 'PARKING PUBLIC', 'PARKING PRIVE'):
            return None
        name = name.removeprefix('Parking ').removeprefix('parking ')
    category, symbol = FACILITIES[kind]
    labels = list(dict.fromkeys(signmesh.clean(label, False) for label in
                                (name, tags.get('name:eu'), tags.get('name:oc'), tags.get('name:br'))
                                if isinstance(label, str) and label.strip()))
    return i, tuple(label[:75] for label in labels[:3]), category, symbol


def place_candidates(feats):
    """Keep compact named facility information from the raw places layer."""
    stored = feats.__dict__.get('_fr_city_services')
    if stored is not None:
        return stored
    possible = np.zeros(len(feats), bool)
    for col in ('basic_category', 'taxonomy', 'class'):
        if (values := feats.attrs.get(col)) is not None:
            possible |= np.isin(values, (*FACILITIES, *WORSHIP))
    if (tags := feats.attrs.get('tags')) is not None:
        possible |= np.fromiter((FACILITY_TAGS.search(str(raw)) is not None for raw in tags),
                                bool, count=len(feats))
    rows = []
    for i in np.flatnonzero(possible):
        try:
            values = json.loads(str(tags[i])) if tags is not None else {}
        except (TypeError, ValueError):
            values = {}
        row = _classified(feats, int(i), values if isinstance(values, dict) else {})
        if row:
            rows.append(row)
    return rows


def _sites(frame, layers, centre):
    """One georeferenced point per nearby named facility, preferring source geometry."""
    places = {}
    for feats in layers:
        if feats is None or not len(feats):
            continue
        rows = place_candidates(feats)
        if not rows:
            continue
        boxes = feats.boxes(frame)
        for i, labels, category, symbol in rows:
            if (not labels or feats.kind[i] not in (mapgeom.POINT, mapgeom.POLYGON)
                    or feats.own is not None and feats.kind[i] == mapgeom.POINT and not feats.own[i]):
                continue
            point = (boxes[i, :2] + boxes[i, 2:]) / 2
            reach = float(np.linalg.norm(point - centre))
            identity = category, _legend_key(labels[0])
            if 25. <= reach <= ROUTE_REACH_M + ACCESS_M and (identity not in places or reach < places[identity][0]):
                places[identity] = reach, point, labels, category, symbol
    return tuple(places.values())


def _route_matches(graph, leave, sites, *, local_only=False, reach=ROUTE_REACH_M, max_arms=MAX_ARMS_PER_EXIT):
    """Follow outbound traffic through nearby, same-level roads from one exit."""
    import frlocaldirections as directions

    ordered = count()
    queue = [(0., next(ordered), leave)]
    visited = set()
    found = {}
    coords = np.asarray([site[1] for site in sites])
    while queue and len(visited) < max_arms:
        travelled, _, arm = heapq.heappop(queue)
        if travelled >= reach:
            break
        if arm.key in visited or local_only and (arm.spec.link or arm.spec.cls not in directions.LOCAL):
            continue
        visited.add(arm.key)
        nearby = np.all((coords >= arm.line[:, :2].min(0) - ACCESS_M)
                        & (coords <= arm.line[:, :2].max(0) + ACCESS_M), axis=1)
        idx = np.flatnonzero(nearby)
        if len(idx):
            station = furniture._project(arm.line, coords[idx])
            point, _ = furniture._at(arm.line, station)
            gap = dnp.hypot(*(point[:, :2] - coords[idx]).T)
            for i, length, offset in zip(idx, station, gap):
                cost = travelled + length + 2.5 * offset
                if offset <= ACCESS_M and 24. <= cost <= reach and cost < found.get(i, math.inf):
                    found[i] = cost
        arc = furniture._arclen(arm.line)
        for j in np.flatnonzero((arc > 1.) & (travelled + arc <= reach)):
            point = arm.line[j]
            incoming = point[:2] - arm.line[j-1, :2]
            for onward in graph.arms(point[:2], 1.8):
                if (onward.part == arm.part or onward.ring or onward.key in visited or not onward.allows(True)
                        or abs(onward.vertex[2] - point[2]) > 1.15
                        or directions._length(onward.vertex[:2] - point[:2]) > (1.8 if onward.end else .20)):
                    continue
                ray = onward.line[1, :2] - onward.vertex[:2]
                # Reject immediate reversals, including a parallel lane of the road just left.
                if float(dnp.dot(ray, incoming)) >= -.62 * directions._length(ray) * directions._length(incoming):
                    heapq.heappush(queue, (travelled + arc[j], next(ordered), onward))
    return found


def _reviewed(frame, path, exits, centre):
    import frlocaldirections as directions

    def xy(point):
        return np.asarray(frame.geodetic_to_enu(point[1], point[0], 0.)[:2])

    if (directions._length(centre - xy(BAYONNE_CENTRE)) > 42.
            or not ({23501918, 364193920, 789683694} & {arm.way for arm in path})):
        return {}
    result = {}
    for ident, ways, at, toward, panels in BAYONNE_EXITS:
        fork = xy(at)
        options = [arm for arm in exits if arm.way in ways and directions._length(arm.vertex[:2] - fork) < 3.2]
        edge = directions._match(options, fork, xy(toward), None, True)
        if edge is not None:
            result[edge.key] = (edge, [dict(p, source='reviewed', local=True, survey_stack=ident,
                                          city_service=True, preserve_colour=True, stack_rows=True,
                                          preferred_turn='right') for p in panels])
    return result


def supplement(frame, graph, rings, box, french, urban, sources):
    """Return roundabout exit stacks augmented by checked local network connections."""
    import frlocaldirections as directions

    result = []
    layers = None
    for path, known in rings:
        poly = np.concatenate([arm.line[:-1, :2] for arm in path])
        centre = poly.mean(axis=0)
        q = poly - centre
        area = abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])) * .5
        if (area < MIN_RING_AREA_M2 or not french(*centre, 0.)
                or not any(directions._near_box(box, point, directions.ADVANCE_REACH_M) for point in poly)):
            result.append((path, known))
            continue
        legs = list(directions._ring_legs(graph, path))
        exits = [arm for arm in legs if arm.allows(True)]
        reviewed = _reviewed(frame, path, exits, centre)
        current = [(arm, panel) for arm, panel in known
                   if arm.key not in reviewed or panel['source'] in ('relation', 'road')]
        for arm, panels in reviewed.values():
            current.extend((arm, panel) for panel in panels)
        # Intermediate circles can sign facilities too. Require a through
        # corridor when the island is small enough to be a local street circle.
        enough_road = area >= LARGE_RING_AREA_M2 or sum(arm.spec.cls in SERVICE_ROADS for arm in exits) >= 2
        # A board on the approach can be owned by an earlier tile than the exit.
        nearby = (any(directions._near_box(box, arm.vertex, 32.) for arm in exits)
                  or any(arm.allows(False) and directions._near_box(box, arm.vertex, directions.ADVANCE_REACH_M)
                         for arm in legs))
        if (sources is None or len(exits) < 3 or not enough_road or not any(urban(arm) for arm in exits)
                or not nearby):
            result.append((path, current))
            continue
        if layers is None:
            layers = [layer for batch in sources() for layer in batch]
        sites = _sites(frame, layers, centre)
        if not sites:
            result.append((path, current))
            continue
        votes = defaultdict(list)
        for arm in exits:
            for i, distance in _route_matches(graph, arm, sites).items():
                votes[i].append((distance, arm))
        existing = {_legend_key(name) for _, panel in current for name in panel['names']}
        choices = defaultdict(list)
        for i, options in votes.items():
            ranked = sorted(options, key=lambda v: (v[0], v[1].key))
            cost, arm = ranked[0]
            if arm.key in reviewed or (len(ranked) > 1 and ranked[1][0] - cost < max(24., .14 * cost)):
                continue
            _, point, labels, category, symbol = sites[i]
            name = _legend_key(labels[0])
            if name in existing or not french(*point, 0.):
                continue
            choices[arm.key].append((cost, name, category, arm, labels, symbol))
        for rows in choices.values():
            chosen = set()
            for _, name, category, arm, labels, symbol in sorted(rows, key=lambda row: row[:3]):
                if category in chosen or name in existing:
                    continue
                current.append((arm, {'names': labels, 'source': 'route', 'local': True, 'city_service': True,
                                      'preserve_colour': True, 'stack_rows': True, 'symbol': symbol}))
                chosen.add(category)
                existing.add(name)
                if len(chosen) >= MAX_SERVICES_PER_EXIT:
                    break
        result.append((path, current))
    return result

"""Build directed parking-approach evidence from complete OSM way geometry.

Run offline on disjoint or overlapping Overpass responses. No parking area
centroid is a routing endpoint. See server/data/fr_parking_approaches.NOTICE.md.
"""
import argparse
from collections import defaultdict, namedtuple
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
import sys

import npyfirst  # noqa: F401  # Before importing countrybounds.

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))

LOCAL = {'service', 'unclassified', 'living_street', 'residential'}
VISIT = {'visitor', 'visitors'}
PUBLIC = {'', 'yes', 'permissive', 'public', 'designated', 'destination'} | VISIT
Edge = namedtuple('Edge', 'start end way length')


def ll(p):
    return round(p['lon'] * 1.e7), round(p['lat'] * 1.e7)


def distance(a, b):
    return math.hypot((b[0]-a[0])*math.cos(math.radians(a[1]/1.e7)), b[1]-a[1])*.011132


def inside(point, ring):
    x, y = point
    odd = False
    for (ax, ay), (bx, by) in zip(ring, ring[1:]):
        if (ay > y) != (by > y) and ax+(y-ay)*(bx-ax)/(by-ay) > x:
            odd = not odd
    return odd


def public(tags):
    return (all(tags.get(k, '') in PUBLIC for k in ('access', 'vehicle', 'motor_vehicle', 'motorcar'))
            and not any(k.endswith(':conditional') and not k.startswith('foot:') for k in tags)
            and tags.get('construction') is None)


def one_way(t):
    mode = t.get('oneway:motor_vehicle', t.get('oneway', ''))
    if mode in ('yes', 'true', '1'):
        return 1
    if mode == '-1':
        return -1
    if mode in ('no', 'false', '0', '') and not t.get('junction'):
        return 0


def _eligible(tags):
    return (tags.get('highway') in LOCAL and public(tags)
            and tags.get('service', '') in ('', 'driveway', 'access')
            and tags.get('tunnel', 'no') == 'no' and tags.get('bridge', 'no') == 'no'
            and tags.get('surface') not in ('dirt', 'earth', 'grass', 'ground', 'unpaved')
            and not tags.get('junction'))


def _lot(t):
    return (t.get('amenity') == 'parking' and public(t)
            and t.get('parking', 'surface') == 'surface' and t.get('fee', 'no') == 'no'
            and t.get('park_ride', 'no') == 'no' and not t.get('parking:disc')
            and (not t.get('capacity', '').isdigit() or int(t['capacity']) >= 6))


def _paths(incoming, outgoing, tags, first):
    """Upstream from the entrance. Stop at a real choice, an earlier lot,
    a merge or a change to a through road. A crossing without a shared OSM
    node cannot enter the graph. Aisles ending here aren't entrances.
    """
    path, seen, length = [], {first.end}, 0.
    edge = first
    while edge.start not in seen and length < 300. and _eligible(tags[edge.way]):
        path.append(edge)
        length += edge.length
        seen.add(edge.start)
        prev = [p for p in incoming[edge.start] if p.start != edge.end
                and tags[p.way].get("service") != "parking_aisle"]
        if len(prev) != 1:
            break
        choices = [p for p in outgoing[edge.start] if p.end != prev[0].start]
        if len(choices) != 1:
            break
        edge = prev[0]
    return path


def _at(path, xy, distance_m):
    for e in path:
        if distance_m <= e.length + .001:
            f = min(1., distance_m/e.length)
            p = [round(a+f*(b-a)) for a, b in zip(xy[e.end], xy[e.start])]
            return e.way, p
        distance_m -= e.length
    raise ValueError('No connected station')


def _starts_ban(edge, incoming, tags):
    t = tags[edge.way]
    if t.get('foot') != 'no' or any(k.startswith('foot:') for k in t):
        return False
    prev = [p for p in incoming[edge.start] if p.start != edge.end]
    if len(prev) != 1 or prev[0].way == edge.way:
        return False
    previous = tags[prev[0].way]
    return (_eligible(previous) and previous.get('foot', '') in ('', 'yes', 'designated', 'permissive')
            and not any(k.startswith('foot:') for k in previous))


def _approach(path, xy, tags, incoming, lot, aisle):
    # An explicit foot=no transition can anchor a shared pole. Don't move
    # a legal restriction upstream onto a pedestrian-permitted way.
    s, signed = 0., None
    for e in path:
        s += e.length
        if 55. <= s <= 300. and _starts_ban(e, incoming, tags):
            signed = s - 1.
            break
    # Keep ordinary advance signs inside the unambiguous approach, away
    # from the branching point at its upstream end.
    metres = signed or next((v for v in (200., 150., 100., 50.) if s >= v+14.), None)
    if metres is None:
        return
    way, p = _at(path, xy, metres)
    _, ray = _at(path, xy, metres-8.)
    if distance(p, ray) < 6.:
        return
    route, rest = [], metres
    for e in path:
        if not route or route[-1] != e.way:
            route.append(e.way)
        rest -= e.length
        if rest <= 0.:
            break
    return [*p, *ray, way, round(100.*metres), signed is not None, lot, aisle, route[::-1]]


def records(elements, restrictions=None):
    """A parking aisle must share a boundary node or enter a mapped
    surface lot. The first legal aisle turn is the distance endpoint.
    """
    xy, tags, areas, lots, roads = {}, {}, [], [], []
    pedestrian_nodes = set()
    for row in elements:
        if row['type'] != 'way' or len(row.get('nodes', ())) < 2:
            continue
        wid, ns, t = row['id'], row['nodes'], row.get('tags', {})
        points = list(map(ll, row['geometry']))
        if len(points) != len(ns):
            raise ValueError('incomplete way geometry')
        if (t.get('highway') in ('footway', 'pedestrian', 'path') and t.get('foot') != 'no'
                and t.get('access', '') in PUBLIC):
            pedestrian_nodes.update(ns)
        if ns[0] == ns[-1] and t.get('highway') in ('rest_area', 'services'):
            areas.append(points)
        elif ns[0] == ns[-1] and _lot(t):
            named = re.search(r'\b(visiteurs?|touristique|belvédère|plage)\b', t.get('name', ''), re.I)
            lots.append((wid, ns, points, t.get('access') in VISIT or bool(named)))
        elif (t.get('highway') in LOCAL and public(t) and t.get('area') != 'yes'
              and one_way(t) is not None):
            xy.update(zip(ns, points))
            roads.append((wid, ns))
            tags[wid] = t
    boundaries, rings = defaultdict(list), defaultdict(list)
    for wid, ns, ring, visitor in lots:
        # Only service/rest area parking or explicitly marked visitor lots.
        if not visitor and not any(inside(ring[0], area) for area in areas):
            continue
        for n in ns:
            boundaries[n].append(wid)
        xs, ys = zip(*ring)
        for x in range(min(xs)//100000, max(xs)//100000+1):
            for y in range(min(ys)//100000, max(ys)//100000+1):
                rings[x, y].append((wid, ring))
    incoming, outgoing, targets, bans = defaultdict(list), defaultdict(list), {}, []
    for wid, ns in sorted(roads):
        t = tags[wid]
        sense = one_way(t)
        for direction in (1, -1):
            if sense and sense != direction:
                continue
            nodes = ns[::direction]
            directed = []
            for a, b in zip(nodes, nodes[1:]):
                length = distance(xy[a], xy[b])
                if length < .01:
                    continue
                e = Edge(a, b, wid, length)
                directed.append(e)
                incoming[b].append(e)
                outgoing[a].append(e)
            if (directed and t.get('foot') == 'no' and _eligible(t)
                    and t.get('service') != 'driveway' and not t.get('busway')):
                bans.append(directed)
            if t.get('service') != 'parking_aisle':
                continue
            # Never follow an outgoing aisle in reverse just because
            # the end of that way also touches a closed polygon.
            dist = 0.
            for i, n in enumerate(nodes):
                if i:
                    dist += distance(xy[nodes[i-1]], xy[n])
                if dist > 45.:
                    break
                x, y = xy[n]
                matches = boundaries[n] or [lot for lot, ring in rings[x//100000, y//100000]
                                             if inside((x, y), ring)]
                if matches:
                    targets.setdefault(nodes[0], (min(matches), wid))
                    break
    # These controls can occur far from a parking area. They require a
    # directed transition on a public local road, not just a footway or
    # the absence of a sidewalk. A continuous ban isn't repeated on splits.
    if restrictions is not None:
        for path in bans:
            length = sum(e.length for e in path)
            t = tags[path[0].way]
            # Without a shared pedestrian approach, require explicitly
            # public access. Avoid a sign on a parallel mapped sidewalk.
            if (path[0].start not in pedestrian_nodes and t.get('access') not in ('yes', 'public')):
                continue
            if any(k.startswith('sidewalk') and v in ('both', 'yes', 'left', 'right')
                   for k, v in t.items()):
                continue
            if length < 20. or not _starts_ban(path[0], incoming, tags):
                continue
            way, p = _at(path[::-1], xy, length-1.)
            _, ray = _at(path[::-1], xy, length-9.)
            if distance(p, ray) >= 6.:
                restrictions.append([*p, *ray, way])
    for node in sorted(targets):
        for e in incoming[node]:
            path = _paths(incoming, outgoing, tags, e)
            if path:
                row = _approach(path, xy, tags, incoming, *targets[node])
                if row:
                    yield row


def main():
    from countrybounds import BandIndex
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--borders', required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'server/data/fr_parking_approaches.json.gz')
    args = parser.parse_args()
    borders = BandIndex(args.borders)
    metadata, controls, restrictions = {}, {}, {}
    for source in sorted(args.inputs):
        raw = source.read_bytes()
        data = json.loads(raw)
        if data.get('remark'):
            raise ValueError(f'Incomplete source {source}: {data["remark"]}')
        metadata[source.name] = [data['osm3s']['timestamp_osm_base'], hashlib.sha256(raw).hexdigest()]
        bans = []
        rows = list(records(data['elements'], bans))
        for row, country in zip(bans, borders.codes_at([(y/1.e7, x/1.e7) for x, y, *_ in bans])):
            if country == 'FR':
                restrictions[tuple(row)] = row
        countries = borders.codes_at([(y/1.e7, x/1.e7) for x, y, *_ in rows])
        for row, country in zip(rows, countries):
            if country == 'FR':
                controls.setdefault(tuple(row[:5]), row)
    ordered = sorted(controls.values())
    print(f'{len(ordered)} approaches, {sum(r[6] for r in ordered)} with pedestrian prohibition')
    for row in ordered:
        if row[6]:
            restrictions.pop(tuple(row[:5]), None)
    print(f'{len(restrictions)} additional standalone pedestrian prohibitions')
    data = dict(format=1, license='ODbL-1.0', inputs=metadata, approaches=ordered,
                restrictions=sorted(restrictions.values()))
    args.output.write_bytes(gzip.compress(json.dumps(data, separators=(',', ':')).encode(), mtime=0))


if __name__ == '__main__':
    main()

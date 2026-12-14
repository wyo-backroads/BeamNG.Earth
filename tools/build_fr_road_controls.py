"""Build the supplemental ODbL French legal-control catalogue from complete
Overpass JSON responses. See server/data/fr_road_controls.NOTICE.md.
No online lookup happens during map generation.
"""
from collections import Counter
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import npyfirst  # noqa: F401  # Install the guard before countrybounds imports NumPy.

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))

MOTOR = {'primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'living_street',
         'trunk', 'road', 'service', 'primary_link', 'secondary_link', 'tertiary_link', 'trunk_link'}
TURN = {'no_left_turn': 'B2A', 'no_right_turn': 'B2B'}
PARKING = {'no_parking': 'B6A1', 'no_stopping': 'B6D'}
SENSE = {'forward': 1, 'backward': -1}


def ll(p):
    return (round(p['lon'] * 1.e7), round(p['lat'] * 1.e7))


def distance(a, b):
    return math.hypot((a[0]-b[0])*math.cos(math.radians(a[1]/1e7)), a[1]-b[1])*.011132


def ends(path):
    return {path[0], path[-1]}


def toward(path, node):
    if node == path[0]:
        path = path[::-1]
    if len(path) < 2 or path[-1] != node or node == path[0]:
        return
    for p in reversed(path[:-1]):
        if distance(node, p) >= 9.:
            return p
    if distance(node, path[0]) >= 3.:
        return path[0]


def turn(row, identifiers_only=False):
    """Keep the two directed approach rays and each via endpoint. Never
    turn a vehicle-specific or implicit rule into an unconditional sign."""
    t = row.get('tags', {})
    code = TURN.get(t.get('restriction'))
    if not code or t.get('type') != 'restriction':
        return
    if any(k.startswith(('restriction:', 'except', 'vehicle', 'conditional', 'hour_', 'day_', 'opening_hours'))
           or k in ('date_on', 'date_off') or k.endswith(':conditional') for k in t):
        return
    if (t.get('implicit', 'no') != 'no' or t.get('traffic_sign') == 'no'
            or any(re.search(r'implicit|physical|unsign|no sign|géométr|geometry|impossible', str(v), re.I)
                   for k, v in t.items() if k.startswith(('source', 'note', 'description')))):
        return
    legs = row.get('members', ())
    frm = [r for r in legs if r['role'] == 'from' and r['type'] == 'way']
    to = [r for r in legs if r['role'] == 'to' and r['type'] == 'way']
    via = [r for r in legs if r['role'] == 'via']
    if (len(frm) != 1 or len(to) != 1 or frm[0]['ref'] == to[0]['ref']
            or not 1 <= len(via) <= 6 or len(legs) != len(via)+2):
        return
    chain = [frm[0], *via, to[0]]
    if identifiers_only:
        if not (all(x['type'] == 'way' for x in via) or len(via) == 1 and via[0]['type'] == 'node'):
            return
        return [code, row['id'], frm[0]['ref'], to[0]['ref'],
                [m['ref'] for m in via] if via[0]['type'] == 'way' else via[0]['ref']]
    if len(via) == 1 and via[0]['type'] == 'node':
        if 'lon' not in via[0]:
            return
        nodes = [ll(via[0])]
        chain = [frm[0], to[0]]
    elif all(x['type'] == 'way' for x in via):
        nodes = []
    else:
        return
    # A compact Overpass response contains the via geometry only. In this
    # format the runtime must match the *end* of each outer arm uniquely.
    if not frm[0].get('geometry') and not to[0].get('geometry'):
        if not nodes:
            if not all(m.get('geometry') and all(m['geometry']) for m in via):
                return
            for m in via:
                a, b = ll(m['geometry'][0]), ll(m['geometry'][-1])
                if not nodes:
                    nodes.extend((a, b))
                else:
                    if len(nodes) == 2 and nodes[0] in (a, b):
                        nodes.reverse()
                    if nodes[-1] not in (a, b):
                        return
                    nodes.append(a if nodes[-1] == b else b)
            if len(set(nodes)) != len(nodes) or sum(distance(a, b) for a, b in zip(nodes, nodes[1:])) > 95.:
                return
        return [*nodes[0], code, 'r'+str(row['id']), [m['ref'] for m in chain], nodes]
    if any(not m.get('geometry') or not all(m['geometry']) for m in chain):
        return
    paths = [[ll(p) for p in m['geometry']] for m in chain]
    if not nodes:
        for a, b in zip(paths, paths[1:]):
            common = ends(a) & ends(b)
            if len(common) != 1:
                return
            nodes.append(common.pop())
        if len(set(nodes)) != len(nodes) or sum(distance(a, b) for a, b in zip(nodes, nodes[1:])) > 95.:
            return
    before, after = toward(paths[0], nodes[0]), toward(paths[-1], nodes[-1])
    if not before or not after:
        return
    return [*nodes[0], code, 'r'+str(row['id']), [m['ref'] for m in chain], [before, *nodes, after]]


def directional(t, key):
    forward = t.get(key + ':forward')
    backward = t.get(key + ':backward')
    if forward is not None or backward is not None:
        return [(1, forward), (-1, backward)]
    return [(SENSE.get(t.get('traffic_sign:direction', t.get('direction')), 0), t.get(key))]


def records(row):
    t = row.get('tags', {})
    if row['type'] == 'relation':
        result = turn(row)
        if result:
            yield result
        return
    if any('conditional' in k or k in ('except', 'opening_hours') for k in t):
        return
    if row['type'] == 'node':
        for direction, text in directional(t, 'traffic_sign'):
            if not text:
                continue
            for code in ('C18', 'B33'):
                # Numbered B33 is already part of the explicit catalogue.
                if not re.fullmatch(r'(?:FR:)?'+code, text.strip(), re.I):
                    continue
                bearing = t.get('traffic_sign:direction', t.get('direction', ''))
                yield [*ll(row), code, 'n'+str(row['id']), direction, bearing]
        return
    if t.get('highway') not in MOTOR or not row.get('geometry') or not all(row['geometry']):
        return
    path = [ll(p) for p in row['geometry']]
    if len(path) < 2 or path[0] == path[-1]:
        return
    a, b = path[0], path[-1]
    start, end = toward(path, a), toward(path, b)
    if not start or not end:
        return
    way = row['id']
    single = t.get('oneway', '') in ('yes', '1', 'true', '-1')
    votes = {SENSE[t['priority']]} if t.get('priority') in SENSE else set()
    for side, s in SENSE.items():
        vote = t.get('priority:'+side)
        if vote in ('yes', 'no'):
            votes.add(s if vote == 'yes' else -s)
    if not single and len(votes) == 1 and t.get('lanes', '1') == '1':
        yield [*a, 'priority', 'w'+str(way), way, [start, end, b], votes.pop()]
    for side, s in (('right', 1), ('left', -1)):
        keys = {'parking:'+k+':restriction' for k in (side, 'both')} | {'parking:condition:'+k for k in (side, 'both')}
        values = {t[k] for k in keys if k in t}
        # Omit per-user, dated, zoned and alternate-side restrictions.
        if len(values) != 1 or any(k.startswith('parking:') and any(
                x in k for x in ('zone', 'except', 'time', 'maxstay', 'permit', 'residents', 'access', 'restriction:', 'condition:'+side+':', 'condition:both:')) for k in t):
            continue
        code = PARKING.get(values.pop())
        if code:
            travel = (-1 if t['oneway'] == '-1' else 1) if single else s
            if travel == 1:
                yield [*a, code, 'w'+str(way), way, [start, end, b], s*travel]
            else:
                yield [*b, code, 'w'+str(way), way, [end, start, a], s*travel]


def main():
    from countrybounds import BandIndex
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', nargs='+', type=Path)
    p.add_argument('--borders', required=True)
    p.add_argument('--relations', type=Path, help='OSM relation body rows only. No coordinates required.')
    p.add_argument('--output', type=Path, default=ROOT/'server/data/fr_road_controls.json.gz')
    args = p.parse_args()
    borders = BandIndex(args.borders)
    metadata, controls = {}, {}
    for source in args.inputs:
        content = source.read_bytes()
        data = json.loads(content)
        if data.get('remark'):
            raise ValueError(f'Incomplete source {source}: {data["remark"]}')
        metadata[source.name] = [data['osm3s']['timestamp_osm_base'], hashlib.sha256(content).hexdigest()]
        via = {(obj['type'], obj['id']): obj for obj in data['elements'] if obj['type'] in ('way','node')}
        for obj in data['elements']:
            for member in obj.get('members', ()):
                if member['role'] == 'via':
                    member.update(via.get((member['type'], member['ref']), {}))
        rows = [r for obj in data['elements'] for r in records(obj)]
        countries = borders.codes_at([(y/1.e7, x/1.e7) for x, y, *_ in rows])
        for row, country in zip(rows, countries):
            if country == 'FR':
                controls[tuple(row[:4])+(row[-1],) if row[2] in PARKING.values() else tuple(row[:4])] = row
        print(source, len(data['elements']), len(rows), len(controls), flush=True)
        del data, content
    ordered = sorted(controls.values())
    print(Counter(r[2] for r in ordered))
    relations = []
    if args.relations:
        content = args.relations.read_bytes()
        raw = json.loads(content)
        # The bounded national query emitted all relation bodies before a
        # separate, unused recursion for node coordinates exceeded its limit.
        # No partial relation or element without all references is admitted.
        if raw.get('remark') and 'timed out in "recurse"' not in raw['remark']:
            raise ValueError(raw['remark'])
        metadata[args.relations.name] = [raw['osm3s']['timestamp_osm_base'], hashlib.sha256(content).hexdigest()]
        relations = sorted(r for obj in raw['elements'] if obj['type'] == 'relation'
                           and (r := turn(obj, identifiers_only=True)))
        print('Relation references', Counter(r[0] for r in relations))
    data = dict(format=1, license='ODbL-1.0', inputs=metadata, controls=ordered, relations=relations)
    args.output.write_bytes(gzip.compress(json.dumps(data, separators=(',', ':')).encode(), compresslevel=9, mtime=0))


if __name__ == '__main__':
    main()

"""Index directed motorway choices from the trusted French sign-builder passes.

Run with the same --ways, --nodes, --country-bands and --snapshot as
build_fr_exit_fallbacks.py. Inputs are local pickles from the same extract.
Keep unresolved two-arm choices for the audit without suggesting a legend.
Only a true directed node connects roads. Coordinates are never snapped.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import chain
import json
from pathlib import Path
import pickle
import zipfile

from build_fr_exit_fallbacks import Leg, delta, directed, public, routes
from build_sign_tags import Places, _simplify
import countrybounds
import dmath as math
import exitsigns
import frdecisiondata

DATA = Path(__file__).resolve().parents[1] / 'server' / 'data'
APPROACH_M = 700.
CONNECTOR_M = 2500.
MAX_EDGES = 32
LINKS = exitsigns.LINK_CLASSES + exitsigns.EXPRESSWAY_LINKS


def _tag(leg, key):
    suffix = ':backward' if exitsigns._direction(leg.tags) < 0 else ':forward'
    return leg.tags.get(key + suffix, leg.tags.get(key, ''))


def _lanes(leg):
    value = _tag(leg, 'lanes')
    return int(value) if str(value).isdecimal() and 0 < int(value) <= 10 else 0


def _link(leg):
    return leg.tags['highway'] in LINKS


def _one(refs):
    return refs[0] if len(refs) == 1 else ''


def _names(value):
    if '|' in value:
        return []
    parts = (' '.join(v.split()) for v in value.split(';'))
    return list(dict.fromkeys(v for v in parts if v and v.casefold() not in ('none', 'unknown', '-')))[:6]


def _lane_labels(leg, branch_lanes, key):
    blocks = _tag(leg, key).split('|')
    if (len(blocks) != _lanes(leg) or 0 in branch_lanes
            or sum(branch_lanes) != len(blocks)):
        return ('', '')
    left = branch_lanes[0]
    # Never combine several inconsistent lane destinations into a single arrow.
    return tuple(_one(list(dict.fromkeys(v))) for v in (blocks[:left], blocks[left:]))


def _span(leg, start, end):
    speed = str(_tag(leg, 'maxspeed')).removesuffix(' km/h')
    kmh = int(speed) if speed.isdecimal() and 5 <= int(speed) <= 130 else None
    return dict(way=leg.way, start=start, end=end, lanes=_lanes(leg), link=_link(leg), kmh=kmh,
                bridge=leg.tags.get('bridge', 'no') != 'no', tunnel=leg.tags.get('tunnel', 'no') != 'no')


class Graph:
    def __init__(self, main, links, places):
        self.point = lru_cache(maxsize=200000)(places.point)
        self.prev, self.next = defaultdict(list), defaultdict(list)
        self.blocked = {int(n) for _, refs, t in chain(main, links)
                        if public(t) and not exitsigns._direction(t) for n in refs}
        legs = list(directed(chain(main, links)))
        ends = {n for leg in legs for n in (leg.nodes[0], leg.nodes[-1])}
        for leg in legs:
            # A branch may start halfway along a through way. Keep its exact
            # index so neither the through arrow nor the upstream trace flips.
            start = 0
            for i, node in enumerate(leg.nodes[1:], 1):
                if node in ends or node in self.blocked:
                    arm = Leg(leg.way, leg.nodes[start:i+1], leg.tags)
                    self.next[arm.nodes[0]].append(arm)
                    self.prev[node].append(arm)
                    start = i

    def walk(self, leg, reverse=False):
        """Untangled incoming chain or a branch up to its first mainline or next fork."""
        visited = set()
        for _ in range(MAX_EDGES):
            n = leg.nodes[0 if reverse else -1]
            if n in visited:
                break
            visited.add(n)
            yield leg
            if n in self.blocked or len(self.next.get(n, ())) != 1:
                break
            if reverse:
                if len(self.prev.get(n, ())) != 1:
                    break
                leg = self.prev[n][0]
            elif _link(leg):
                leg = self.next[n][0]
            else:
                break

    def approach(self, leg):
        """Clip at the lead distance. Preserve the exact boundaries of every source span."""
        p = self.point(leg.nodes[-1])
        left, parts = APPROACH_M, []
        for arm in self.walk(leg, reverse=True):
            points = [p]
            for n in reversed(arm.nodes[:-1]):
                q = self.point(n)
                if q is None:
                    left = 0.
                    break
                d = math.hypot(*delta(p, q))
                if d < .01:
                    continue
                if d > left:
                    q = tuple(x + (y - x) * left / d for x, y in zip(p, q))
                points.append(q)
                p, left = q, left - d
                if left < .01:
                    break
            if len(points) > 1:
                parts.append((arm, _simplify(points[::-1], tol_m=.25).round(7).tolist()))
            if left < .01:
                break
        path, spans = [], []
        for arm, coords in reversed(parts):
            first = max(0, len(path) - 1)
            path.extend(coords[1:] if path else coords)
            spans.append(_span(arm, first, len(path) - 1))
        return path, spans

    def follow(self, arm):
        """Follow a connector without choosing a side at an intermediate junction."""
        path = [self.point(arm.nodes[0])]
        arms, nodes, distance = [], set(), 0.
        for leg in self.walk(arm):
            arms.append(leg)
            for n in leg.nodes[1:]:
                p = self.point(n)
                if p is None:
                    return arms, nodes, path
                distance += math.hypot(*delta(path[-1], p))
                nodes.add(n)
                path.append(p)
                if distance >= (CONNECTOR_M if _link(leg) else 85.):
                    return arms, nodes, path
        return arms, nodes, path

    def forks(self):
        for n, arms in self.next.items():
            incoming = self.prev.get(n, ())
            if n in self.blocked or len(incoming) != 1 or len(arms) != 2:
                continue
            leg = incoming[0]
            if (leg.tags['highway'] not in exitsigns.MAIN_CLASSES + exitsigns.LINK_CLASSES
                    and not exitsigns.is_expressway(leg.tags)):
                continue
            if self.point(n) is not None:
                yield n, leg, arms


def _bearing(points, distance):
    """Local chord up to the specified station along a curved arm."""
    origin = points[0]
    for p, q in zip(points, points[1:]):
        length = math.hypot(*delta(p, q))
        if length >= distance:
            q = tuple(a + (b-a) * distance / length for a, b in zip(p, q))
            break
        distance -= length
    x, y = delta(origin, q)
    return math.atan2(y, x)


def _angle(theta):
    return math.atan2(math.sin(theta), math.cos(theta))


def _branch(legs, names, lane_ref, relations):
    first, end = legs[0], legs[-1]
    names = _names(names)
    proof = 'destination:lanes' if names else ''
    route = _one(routes({'ref': lane_ref}))
    route_proof = 'destination:ref:lanes' if route else ''
    for arm in legs:
        if not names:
            names = _names(_tag(arm, 'destination') or _tag(arm, 'destination:street'))
            if names:
                proof = 'destination' if arm is first else 'onward_destination'
        if not route:
            refs = _tag(arm, 'destination:ref')
            if '|' not in refs:
                route = _one(routes({'ref': refs}))
                if route:
                    route_proof = 'destination:ref'
    if not route and not _link(end):
        route = _one(routes(end.tags))
        if route:
            route_proof = 'mainline_ref' if end is first else 'connected_route'
    directions = {row.get('direction') for row in relations.get(end.way, ()) if row.get('direction')}
    direction = _one(sorted(directions))
    source = 'mapped' if names or route_proof.startswith('destination') else 'inferred' if route else 'missing'
    return dict(way=first.way, route=route, names=names, lanes=_lanes(first), source=source,
                evidence=proof, route_source=route_proof, direction=direction,
                path=list(dict.fromkeys(arm.way for arm in legs)))


def _reversed(names, left, right):
    """If both labelled lanes point to the opposite arms, leave the choice for audit."""
    if not all(names):
        return False

    def keys(raw):
        return {name.casefold() for name in _names(raw)}

    a, b = map(keys, names)
    lnames, rnames = (keys(_tag(arm, 'destination')) for arm in (left, right))
    return bool((a & rnames) and (b & lnames) and not (a & lnames) and not (b & rnames))


def _decision(graph, node, leg, arms, relations, verified):
    approach, spans = graph.approach(leg)
    if len(approach) < 2 or spans[-1]['way'] != leg.way:
        return
    flows = [graph.follow(arm) for arm in arms]
    if any(len(path) < 2 for _, _, path in flows):
        return
    # A short island that rejoins before any new route choice isn't a decision.
    if flows[0][1] & flows[1][1]:
        return
    heading = _bearing(approach[::-1], 25.) + math.pi
    turns = [_angle(_bearing(path, 35.) - heading) for _, _, path in flows]
    if max(map(abs, turns)) > math.radians(85.):
        return
    order = sorted(range(2), key=lambda i: -turns[i])
    left, right = order
    straight = int(abs(turns[left]) > abs(turns[right]))
    if _link(arms[left]) != _link(arms[right]):
        straight = int(_link(arms[left]))
    widths = [_lanes(arms[i]) for i in order]
    names = _lane_labels(leg, widths, 'destination:lanes')
    refs = _lane_labels(leg, widths, 'destination:ref:lanes')
    branches = [_branch(flows[i][0], names[j], refs[j], relations) for j, i in enumerate(order)]
    # The approach inventory retains the reviewed text, arrows and toll flags.
    known = verified.get(leg.way)
    reviewed = known and math.hypot(*delta(known['approach'][-1], approach[-1])) < 4.
    if reviewed:
        straight = known['straight']
        for branch, label in zip(branches, known['branches']):
            branch.update(label, source='verified', evidence='entry_inventory', route_source='entry_inventory')
    a, b = branches
    reason = ''
    if not reviewed:
        if abs(turns[left] - turns[right]) < math.radians(.65):
            reason = 'ambiguous_direction'
        elif _reversed(names, arms[left], arms[right]):
            reason = 'conflicting_lanes'
        elif 'missing' in (a['source'], b['source']):
            reason = 'missing_destination'
        elif a['route'] == b['route'] and (not a['names'] or not b['names']
                                          or set(a['names']) == set(b['names'])):
            reason = 'ambiguous_destination'
    if _link(leg):
        kind = 'connector'
    elif _link(arms[left]) != _link(arms[right]):
        kind = 'lane_drop' if all(widths) and sum(widths) == _lanes(leg) else 'exit'
    else:
        kind = 'fork'
    return dict(id=node, way=leg.way, ref=_one(routes(leg.tags)), approach=approach,
                spans=spans, branches=branches, straight=straight, kind=kind, eligible=not reason,
                reason=reason, verified=bool(reviewed))


def catalogue(main, links, places, countries, relations=None, inventory=()):
    graph = Graph(main, links, places)
    verified = {row['way']: row for row in inventory}
    forks = sorted(graph.forks())
    codes = countries.codes_at([graph.point(n)[::-1] for n, _, _ in forks])
    return [row for (n, leg, arms), code in zip(forks, codes) if code == 'FR'
            if (row := _decision(graph, n, leg, arms, relations or {}, verified))]


def write(path, rows, snapshot, inputs_sha256):
    cells = defaultdict(list)
    for row in rows:
        cells[frdecisiondata.key(*row['approach'][-1])].append(row)
    meta = dict(format=frdecisiondata.FORMAT, cell_deg=frdecisiondata.CELL_DEG,
                source=snapshot, inputs_sha256=inputs_sha256, count=len(rows),
                license='© OpenStreetMap contributors, ODbL 1.0')
    with zipfile.ZipFile(path, 'w') as z:
        z.comment = json.dumps(meta, sort_keys=True, ensure_ascii=False).encode()
        for (x, y), batch in sorted(cells.items()):
            info = zipfile.ZipInfo(f'{x}_{y}.json', (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            body = json.dumps(batch, ensure_ascii=False, separators=(',', ':')).encode()
            if len(body) > frdecisiondata.MAX_CELL:
                raise ValueError('Oversized motorway decision cell')
            z.writestr(info, body, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    if path.stat().st_size > frdecisiondata.MAX_ARCHIVE:
        raise ValueError('Oversized motorway decision archive')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ways', required=True, type=Path, help='trusted sign-builder first pass')
    parser.add_argument('--nodes', required=True, type=Path, help='matching coordinate pass')
    parser.add_argument('--country-bands', required=True, type=Path)
    parser.add_argument('--snapshot', required=True, help='Geofabrik OSM extract URL')
    parser.add_argument('--out', type=Path, default=frdecisiondata.DATA)
    args = parser.parse_args()
    inventory = DATA / 'fr_entry_gantries.json'
    with args.ways.open('rb') as f:
        mainline, links, _, _, relations, *_ = pickle.load(f)
    with args.nodes.open('rb') as f:
        places = Places(*pickle.load(f))
    rows = catalogue(mainline, links, places, countrybounds.BandIndex(args.country_bands), relations,
                     json.loads(inventory.read_bytes())['entries'])
    inputs = dict(ways=args.ways, nodes=args.nodes, countries=args.country_bands, inventory=inventory)
    hashes = {}
    for key, path in inputs.items():
        with path.open('rb') as f:
            hashes[key] = hashlib.file_digest(f, 'sha256').hexdigest()
    write(args.out, rows, args.snapshot, hashes)
    print(len(rows), Counter(row['kind'] for row in rows), Counter(row['reason'] for row in rows),
          args.out.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()

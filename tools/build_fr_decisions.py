"""Index directed motorway choices from the trusted French sign-builder passes.

Run with the same --ways, --nodes, --country-bands and --snapshot as
build_fr_exit_fallbacks.py. Inputs are local pickles from the same extract.
Keep unresolved two-arm choices for the audit without suggesting a legend.
Only a true directed node connects roads. Coordinates are never snapped.
"""
try:
    import npyfirst  # noqa: F401  (apply the server's numerical guard before NumPy)
except ModuleNotFoundError as exc:
    if exc.name != "npyfirst":
        raise
    if __package__:
        from . import npyfirst  # noqa: F401
    elif __name__ == "__main__":
        raise

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import chain
import json
from pathlib import Path
import pickle
import zipfile

from extract_fr_direction_network import is_public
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
    reverse = leg.tags.get('_two_way') == 'backward' or exitsigns._direction(leg.tags) < 0
    suffix = ':backward' if reverse else ':forward'
    return leg.tags.get(key + suffix, leg.tags.get(key, ''))


def _lanes(leg):
    if leg.tags.get('_two_way'):
        # A total across both carriageway directions cannot justify a lane arrow.
        value = leg.tags.get('lanes:' + leg.tags['_two_way'], '')
    else:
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
    return dict(**({'bidirectional': True} if leg.tags.get('_two_way') else {}),
                way=leg.way, start=start, end=end, lanes=_lanes(leg), link=_link(leg), kmh=kmh,
                bridge=leg.tags.get('bridge', 'no') != 'no', tunnel=leg.tags.get('tunnel', 'no') != 'no')


class Graph:
    def __init__(self, main, links, places, *, rules=None):
        self.rules = rules
        self.two_way = defaultdict(list)
        if rules is not None:
            def supplement(rows):
                for wid, nodes, tags in rows:
                    yield wid, nodes, rules.supplement(wid, tags)
            main, links = list(supplement(main)), list(supplement(links))
        self.point = lru_cache(maxsize=200000)(places.point)
        self.prev, self.next = defaultdict(list), defaultdict(list)
        self.blocked = {int(n) for _, refs, t in chain(main, links)
                        if public(t) and not exitsigns._direction(t) for n in refs}
        # Keep two-way links out of fork discovery. A directed traversal of
        # a two-way feeder may still supply a real approach to a short stem.
        for wid, refs, tags in links:
            if len(refs) < 2 or exitsigns._direction(tags) or not public(tags):
                continue
            for step, heading in ((1, 'forward'), (-1, 'backward')):
                ns = tuple(map(int, refs[::step]))
                self.two_way[ns[-1]].append(Leg(int(wid), ns, dict(tags, _two_way=heading)))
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

    def permitted(self, leg):
        return (is_public(leg.tags) and public(leg.tags)
                and (self.rules is None or leg.way not in self.rules.blocked
                     and not any(n in self.rules.barriers for n in leg.nodes)))

    def allowed(self, before, after, traversed=()):
        joint = before.nodes[-1]
        return (joint == after.nodes[0] and before.nodes[-2] != after.nodes[1]
                and self.permitted(before) and self.permitted(after)
                and (not self.rules or self.rules.allows(before.way, joint, after.way, traversed)))

    def restriction(self, before, after):
        """Retain which movement failed and distinguish absent data from a mapped ban."""
        for leg in (before, after):
            why = getattr(self.rules, 'block_reasons', {}).get(leg.way)
            if why:
                return dict(way=leg.way, reason=why)
            if self.rules and any(n in self.rules.barriers for n in leg.nodes):
                return dict(way=leg.way, reason='access_barrier')
            if not self.permitted(leg):
                return dict(way=leg.way, reason='non_public')
        if before.nodes[-2] == after.nodes[1]:
            return dict(way=after.way, reason='return')
        return dict(way=after.way, reason='turn_restriction')

    def walk(self, leg, reverse=False):
        """Untangled incoming chain or a branch up to its first mainline or next fork."""
        visited, traversed = set(), []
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
                if not self.allowed(self.prev[n][0], leg):
                    break
                leg = self.prev[n][0]
            elif _link(leg):
                if not self.allowed(leg, self.next[n][0], tuple(traversed)):
                    break
                traversed.append(leg.way)
                leg = self.next[n][0]
            else:
                break

    def _predecessors(self, leg):
        node = leg.nodes[0]
        following = [arm for arm in self.next.get(node, ()) if self.permitted(arm)]
        reverse = self.two_way.get(node, ())
        # Each two-way incoming leg also represents an outgoing movement.
        if node in self.blocked and not reverse:
            return []
        if len(following) + len(reverse) > 2 or len(following) > 1:
            return []
        options = []
        for prior in chain(self.prev.get(node, ()), reverse):
            if not self.allowed(prior, leg):
                continue
            if any(other.way not in (leg.way, prior.way) for other in reverse):
                continue
            if any(other != leg and self.allowed(prior, other) for other in following):
                continue
            a, b, c = map(self.point, (prior.nodes[-2], node, leg.nodes[1]))
            if a is None or b is None or c is None:
                continue
            u, v = delta(a, b), delta(b, c)
            if u[0]*v[0] + u[1]*v[1] < 0:
                continue  # A returning exit cannot own guidance for this entrance.
            options.append(prior)
        return sorted(options, key=lambda a: (a.way, a.nodes))

    def approaches(self, leg):
        """One common suffix and separate inbound paths through the last true merge."""
        stem = list(self.walk(leg, reverse=True))
        path, spans = self._geometry(stem)
        if not path or not _link(leg):
            return path, spans, []
        def distance(line):
            return sum(math.hypot(*delta(a, b)) for a, b in zip(line, line[1:]))
        # An ordinary diagram needs five seconds plus room before the first
        # support. Do not follow the predecessor of a previous divergence.
        speed = spans[-1]['kmh'] or 70
        limit = speed * 5 / 3.6 + 20
        for _ in range(MAX_EDGES):
            if distance(path) >= limit:
                break
            choices = self._predecessors(stem[-1])
            if not choices or any(p.nodes[0] in {a.nodes[-1] for a in stem} for p in choices):
                break
            if len(choices) == 1:
                stem.append(choices[0])
                path, spans = self._geometry(stem)
                continue
            if len(choices) == 2 and all(_link(p) for p in choices):
                feeders = []
                for p in choices:
                    # The earlier split (if any) belongs to its own decision.
                    upstream = (p,) if p.tags.get('_two_way') else self.walk(p, reverse=True)
                    line, runs = self._geometry(chain(stem, upstream))
                    if len(runs) == len(spans):
                        return path, spans, []
                    feeders.append(dict(approach=line, spans=runs))
                return path, spans, feeders
            break
        return path, spans, []

    def approach(self, leg):
        return self.approaches(leg)[:2]

    def _geometry(self, legs):
        """Clip at the lead distance. Preserve the exact boundaries of every source span."""
        legs = iter(legs)
        leg = next(legs)
        p = self.point(leg.nodes[-1])
        left, parts = APPROACH_M, []
        for arm in chain((leg,), legs):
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

    def omitted(self, indexed, countries):
        """Keep higher-order and geometrically uncertain choices in the offline audit.
        Do not treat plain merges, continuations or non-public accesses as unsigned forks.
        """
        for node, arms in sorted(self.next.items()):
            if len(arms) < 2 or self.point(node) is None:
                continue
            lon, lat = self.point(node)
            for before in self.prev.get(node, ()):
                if ((node, before.way) in indexed or not self.permitted(before)
                        or (before.tags['highway'] not in exitsigns.MAIN_CLASSES + exitsigns.LINK_CLASSES
                            and not exitsigns.is_expressway(before.tags))):
                    continue
                legal = [a for a in arms if self.allowed(before, a)]
                if len(legal) < 2 or countries.at(lat, lon) != 'FR':
                    continue
                reason = ('multi_exit' if len(legal) > 2 else 'mixed_two_way' if node in self.blocked
                          else 'multiple_incoming' if len(self.prev[node]) > 1 else 'geometry_or_rejoin')
                yield dict(id=node, way=before.way, point=[lon, lat], arms=sorted(a.way for a in legal),
                           reason=reason)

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
    origin = {}
    route = _one(routes({'ref': lane_ref}))
    route_proof = 'destination:ref:lanes' if route else ''
    for arm in legs:
        if not names:
            names = _names(_tag(arm, 'destination') or _tag(arm, 'destination:street'))
            if names:
                proof = 'destination' if arm is first else 'onward_destination'
                if arm is not first:
                    origin['onward_way'] = arm.way
        if not route:
            refs = _tag(arm, 'destination:ref')
            if '|' not in refs:
                route = _one(routes({'ref': refs}))
                if route:
                    route_proof = 'destination:ref'
                    origin['route_way'] = arm.way
    if not route and not _link(end):
        route = _one(routes(end.tags))
        if route:
            route_proof = 'mainline_ref' if end is first else 'connected_route'
    directions = {row.get('direction') for row in relations.get(end.way, ()) if row.get('direction')}
    direction = _one(sorted(directions))
    source = 'mapped' if names or route_proof.startswith('destination') else 'inferred' if route else 'missing'
    return dict(way=first.way, route=route, names=names, lanes=_lanes(first), source=source,
                evidence=proof, route_source=route_proof, direction=direction,
                path=list(dict.fromkeys(arm.way for arm in legs)), **origin)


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
    approach, spans, feeders = graph.approaches(leg)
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
    if any(not graph.allowed(leg, arm) for arm in arms):
        reason = 'restricted_movement'
        for branch, index in zip(branches, order):
            if not graph.allowed(leg, arms[index]):
                branch['withheld'] = graph.restriction(leg, arms[index])
    elif not reviewed:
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
    balanced = all(widths) and sum(widths) == _lanes(leg)
    confidence = ('verified' if reviewed else 'mapped' if balanced and (all(names) or all(refs))
                  else 'balanced' if balanced else 'unknown')
    return dict(**({'feeders': feeders} if feeders else {}), lane_confidence=confidence,
                direction='backward' if exitsigns._direction(leg.tags) < 0 else 'forward',
                id=node, way=leg.way, ref=_one(routes(leg.tags)), approach=approach,
                spans=spans, branches=branches, straight=straight, kind=kind, eligible=not reason,
                reason=reason, verified=bool(reviewed))


def catalogue(main, links, places, countries, relations=None, inventory=(), *, rules=None, snapshot='',
              schemes=False, overture=None, local=None, report=None):
    graph = Graph(main, links, places, rules=rules)
    verified = {row['way']: row for row in inventory}
    forks = sorted(graph.forks())
    codes = countries.codes_at([graph.point(n)[::-1] for n, _, _ in forks])
    rows = [row for (n, leg, arms), code in zip(forks, codes) if code == 'FR'
            if (row := _decision(graph, n, leg, arms, relations or {}, verified))]
    if snapshot:
        from fr_corridor_resolver import resolve
        counts = resolve(graph, rows, snapshot=snapshot, schemes=schemes, overture=overture,
                         restrictions=rules, local=local)
        if report is not None:
            excluded = list(graph.omitted({(r['id'], r['way']) for r in rows}, countries))
            withheld = [dict(id=r['id'], incoming=r['way'], outgoing=b['way'], **b['withheld'])
                        for r in rows for b in r['branches'] if 'withheld' in b]
            report.update(withheld=withheld, restriction_reasons=Counter(w['reason'] for w in withheld),
                          sources=counts, kept=len(rows), status=Counter(
                r['reason'] or 'requires_replay' for r in rows), omitted=excluded,
                omitted_reasons=Counter(r['reason'] for r in excluded))
    return rows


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
    parser.add_argument('--rules', type=Path, help='extract_fr_movement_rules.py passenger-car supplement')
    parser.add_argument('--overture', type=Path, help='offline directed destination evidence')
    parser.add_argument('--network', type=Path, help='regional priority road index for local exit routing')
    parser.add_argument('--schemes', action='store_true', help='rank on the bundled French liaison table')
    parser.add_argument('--report', type=Path, help='also report unresolved and excluded source choices')
    args = parser.parse_args()
    inventory = DATA / 'fr_entry_gantries.json'
    with args.ways.open('rb') as f:
        mainline, links, _, _, relations, *_ = pickle.load(f)
    with args.nodes.open('rb') as f:
        places = Places(*pickle.load(f))
    inputs = dict(ways=args.ways, nodes=args.nodes, countries=args.country_bands, inventory=inventory)
    rules = overture = local = None
    if args.rules:
        from extract_fr_movement_rules import MovementRules
        inputs['restrictions'] = args.rules
        rules = MovementRules(args.rules)
    if args.overture:
        from overture_destinations import load_index
        inputs['overture'] = args.overture
        overture = load_index(args.overture)
    if args.network:
        import numpy as np
        from build_fr_local_directions import Graph as LocalGraph
        inputs.update(network=args.network/'roads.npz', notes=args.network/'notes.json')
        notes = json.loads(inputs['notes'].read_bytes())
        with np.load(inputs['network'], allow_pickle=False) as arrays:
            local = LocalGraph(arrays, notes, include_highways=True), notes
    if args.schemes:
        import fr_liaisons
        inputs['liaisons'] = fr_liaisons.DATA
    report = {} if args.report else None
    rows = catalogue(mainline, links, places, countrybounds.BandIndex(args.country_bands), relations,
                     json.loads(inventory.read_bytes())['entries'], rules=rules, schemes=args.schemes,
                     local=local, overture=overture, snapshot=args.snapshot, report=report)
    hashes = {}
    for key, path in inputs.items():
        with path.open('rb') as f:
            hashes[key] = hashlib.file_digest(f, 'sha256').hexdigest()
    write(args.out, rows, args.snapshot, hashes)
    if report is not None:
        report.update(inputs=hashes, snapshot=args.snapshot, license='© OpenStreetMap contributors, ODbL 1.0',
                      scope='Offline directed motorway and expressway source candidates only')
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        print(report['sources'], report['omitted_reasons'])
    print(len(rows), Counter(row['kind'] for row in rows), Counter(row['reason'] for row in rows),
          args.out.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()

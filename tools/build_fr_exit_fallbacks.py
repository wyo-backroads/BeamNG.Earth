"""Compile additive French guide legends from exact directed OSM ramp connections.

The trusted inputs are the ordinary sign builder's matching ways and nodes
pickles. No settlement proximity, sibling exit numbers, or external services
infer a legend. Runtime uses these rows only after explicit and reviewed data.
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
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import pickle
import re

import numpy as np

from build_sign_tags import Places, _head, _simplify, exits
import countrybounds
import exitsigns
import frrouteinfo
import throughsigns


SERVER = Path(__file__).resolve().parents[1] / 'server'
MAIN_CLASSES = exitsigns.MAIN_CLASSES + exitsigns.EXPRESSWAY_CLASSES
ROUTE_REF = re.compile(r'[AMNDT]\d{1,4}(?:[A-Z]|BIS|TER)?')
MAX_CONNECTOR_M = 1800.
MAX_CONNECTOR_WAYS = 8
RESTRICTED = {'private', 'no', 'customers', 'delivery', 'permit', 'destination',
              'agricultural', 'forestry', 'emergency'}


def public(tags):
    access = next((tags[k] for k in ('motorcar', 'motor_vehicle', 'vehicle', 'access') if tags.get(k)), '')
    return access not in RESTRICTED and tags.get('service') not in ('emergency_access', 'driveway', 'parking_aisle')


def routes(tags):
    return tuple(dict.fromkeys(ref for token in str(tags.get('ref') or '').split(';')
                               if ROUTE_REF.fullmatch(ref := ''.join(token.upper().split()))))


def legend(node, tags):
    return exitsigns.labels(node, tags, exitsigns._direction(tags) < 0) or dict(ref='', names=[], routes=[])


def mapped_legend(tags):
    """Only whole-road destination text; a chosen lane needs its own evidence."""
    backwards = exitsigns._direction(tags) < 0
    suffix = ':backward' if backwards else ':forward'
    keys = ('destination', 'destination:street', 'destination:ref', 'destination:ref:to',
            'destination:symbol')
    selected = {key: tags.get(key + suffix, tags.get(key, '')) for key in keys}
    if any('|' in selected[key] for key in keys[:-1]):
        return None
    label = exitsigns.labels({}, selected)
    return frrouteinfo.with_destination_refs(label, tags, -1 if backwards else 1)


def delta(a, b):
    return ((b[0] - a[0]) * 111320. * math.cos(math.radians((a[1] + b[1]) * .5)),
            (b[1] - a[1]) * 110540.)


def direction(a, b):
    x, y = delta(a, b)
    length = math.hypot(x, y)
    return (x / length, y / length) if length > .01 else (0., 0.)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


@dataclass(frozen=True)
class Leg:
    way: int
    nodes: tuple
    tags: dict


@dataclass(frozen=True)
class Split:
    ramp: Leg
    start: tuple
    main: Leg
    through: Leg
    through_index: int
    heading: tuple
    label: dict


def directed(ways):
    for wid, refs, tags in ways:
        if len(refs) >= 2 and public(tags) and (d := exitsigns._direction(tags)):
            path = tuple(map(int, refs[::d]))
            if len(path) == len(set(path)):
                yield Leg(int(wid), path, tags)


class Network:
    def __init__(self, main, links, places):
        self.point = lru_cache(maxsize=300000)(places.point)
        self.links = {leg.way: leg for leg in directed(links)}
        self.scans = defaultdict(list)
        taps = set()
        for leg in self.links.values():
            taps.update(leg.nodes)
            for i, node in enumerate(leg.nodes[:-1]):
                self.scans[node].append((leg, i))
        self.incoming = defaultdict(list)
        self.outgoing = defaultdict(list)
        # A known bidirectional link at a connector node can introduce a
        # second onward turn. The one-way scan cannot prove its continuation.
        self.blocked = {int(n) for _, refs, tags in links
                        if public(tags) and not exitsigns._direction(tags)
                        for n in refs if int(n) in taps}
        for wid, refs, tags in main:
            d = exitsigns._direction(tags)
            if not d or not public(tags) or tags.get('highway') not in MAIN_CLASSES:
                self.blocked.update(int(n) for n in refs if int(n) in taps)
                continue
            if tags['highway'] in exitsigns.EXPRESSWAY_CLASSES and not exitsigns.is_expressway(tags):
                continue
            leg = Leg(int(wid), tuple(map(int, refs[::d])), tags)
            for i, n in enumerate(leg.nodes):
                if n in taps:
                    if i:
                        self.incoming[n].append((leg, i))
                    if i + 1 < len(leg.nodes):
                        self.outgoing[n].append((leg, i))

    def tangent(self, a, b):
        p, q = self.point(a), self.point(b)
        return direction(p, q) if p is not None and q is not None else (0., 0.)

    def split(self, leg, junctions):
        n = leg.nodes[0]
        if n in self.blocked or n not in self.incoming or n not in self.outgoing:
            return None
        start = self.point(n)
        if start is None or self.point(leg.nodes[-1]) is None:
            return None
        ramp_dir = self.tangent(n, leg.nodes[min(2, len(leg.nodes) - 1)])
        incoming = []
        for main, i in self.incoming[n]:
            heading = self.tangent(main.nodes[i - 1], n)
            if (alignment := dot(ramp_dir, heading)) >= .45:
                incoming.append((alignment, main, heading))
        incoming.sort(key=lambda row: (-row[0], row[1].way))
        if not incoming or len(incoming) > 1 and incoming[0][0] - incoming[1][0] < .12:
            return None
        _, main, heading = incoming[0]
        node_tags = junctions.get(n, {})
        if (leg.tags['highway'] in exitsigns.EXPRESSWAY_LINKS and not
                (exitsigns.is_expressway(main.tags) or node_tags.get('highway') == 'motorway_junction')):
            return None
        choices = []
        for through, i in self.outgoing[n]:
            if through.way != main.way and not set(routes(main.tags)).intersection(routes(through.tags)):
                continue
            if (aligned := dot(heading, self.tangent(n, through.nodes[i + 1]))) >= .83:
                choices.append((aligned, through, i))
        choices.sort(key=lambda row: (-row[0], row[1].way))
        if not choices or len(choices) > 1 and choices[0][0] - choices[1][0] < .10:
            return None
        _, through, index = choices[0]
        return Split(leg, start, main, through, index, heading, legend(node_tags, leg.tags))

    def path(self, split):
        """Follow only the unique outward road, ending before any split or unknown geometry."""
        leg, index = split.ramp, 0
        visited = {leg.nodes[0]}
        steps, ways, distance = [], {leg.way}, 0.
        while len(ways) <= MAX_CONNECTOR_WAYS:
            a, b = leg.nodes[index:index + 2]
            p, q = self.point(a), self.point(b)
            if p is None or q is None or b in visited:
                return (), None, 'invalid'
            distance += math.hypot(*delta(p, q))
            if distance > MAX_CONNECTOR_M:
                return steps, a, 'limit'
            visited.add(b)
            steps.append((leg.way, a, b))
            if b in self.blocked:
                return steps, b, 'blocked'
            if b in self.outgoing or b in self.incoming:
                return steps, b, 'main'
            options = self.scans.get(b, ())
            if len(options) != 1:
                return steps, b, 'fork' if options else 'end'
            leg, index = options[0]
            ways.add(leg.way)
        return steps, b, 'limit'

    def side(self, split, steps):
        """Measure the true outgoing carriageway, including its bend at the split."""
        conv = np.asarray([111320. * math.cos(math.radians(split.start[1])), 110540.])

        def ribbon(nodes):
            points = []
            for n in nodes:
                p = self.point(n)
                if p is None:
                    break
                points.append(p)
                if math.hypot(*delta(split.start, p)) >= 150.:
                    break
            return (np.asarray(points) - split.start) * conv

        ramp = ribbon((steps[0][1], *(b for _, _, b in steps)))
        road = ribbon(split.through.nodes[split.through_index:])
        if len(ramp) < 2 or len(road) < 2:
            return None
        dr = np.diff(ramp, axis=0)
        ds = np.linalg.norm(dr, axis=1)
        station = np.r_[0., np.cumsum(ds)]
        dd = np.diff(road, axis=0)
        lengths = np.linalg.norm(dd, axis=1)
        if any(lengths <= .01):
            return None
        sides = []
        for at in (18., 32., 55., 85., 115., 140.):
            if at > station[-1]:
                break
            i = np.searchsorted(station, at, side='right') - 1
            if i >= len(dr) or ds[i] <= .01:
                continue
            p = ramp[i] + dr[i] * ((at - station[i]) / ds[i])
            u = np.clip(np.sum((p - road[:-1]) * dd, axis=1) / (lengths * lengths), 0., 1.)
            offset = p - (road[:-1] + u[:, None] * dd)
            j = int(np.argmin(np.sum(offset * offset, axis=1)))
            if j == len(dd) - 1 and u[j] == 1.:
                break
            lateral = (offset[j, 0] * dd[j, 1] - offset[j, 1] * dd[j, 0]) / lengths[j]
            if abs(lateral) >= 2.25:
                sides.append(1 if lateral > 0. else -1)
                if len(sides) == 2:
                    return sides[0] if sides[0] == sides[1] else None
        return None


def _proof(kind, label, source):
    # A junction number is scoped to its original ramp even when both approaches merge.
    return kind, {k: v for k, v in label.items() if k != 'ref'}, tuple(source)


def candidates(network, junctions, countries):
    splits = [split for leg in network.links.values() if (split := network.split(leg, junctions))]
    where = countries.codes_at([(s.start[1], s.start[0]) for s in splits])
    splits = [s for s, country in zip(splits, where) if country == 'FR']
    flows, donors = {}, defaultdict(list)
    for split in splits:
        path = network.path(split)
        flows[split.ramp.way] = path
        if split.label['names'] or split.label['routes']:
            # Do not use a junction name or ref as if it were an explicitly mapped destination.
            explicit = mapped_legend(split.ramp.tags)
            if explicit:
                for edge in path[0]:
                    donors[edge].append((split, explicit))

    for split in splits:
        path, endpoint, stop = flows[split.ramp.way]
        if split.label['names'] or split.label['routes'] or not path or stop not in ('end', 'main'):
            continue
        if (side := network.side(split, path)) is None:
            continue
        proof = None
        for wid in dict.fromkeys(edge[0] for edge in path[1:] if edge[0] != split.ramp.way):
            onward = mapped_legend(network.links[wid].tags)
            if onward:
                proof = _proof('onward_destination', onward, (wid,))
                break
        if proof is None and stop == 'end':
            matches = {}
            for edge in path:
                for donor, label in donors.get(edge, ()):
                    if (set(routes(split.main.tags)).intersection(routes(donor.main.tags))
                            and dot(split.heading, donor.heading) < -.55
                            and math.hypot(*delta(split.start, donor.start)) <= 1800.
                            and flows[donor.ramp.way][1:] == (endpoint, 'end')):
                        matches[donor.ramp.way] = (label, edge[0])
            keys = {(tuple(label['names']), tuple(label['routes']), tuple(label.get('fr_posted_route_refs', ())))
                    for label, _ in matches.values()}
            if len(keys) == 1:
                wid = min(matches)
                label, shared_way = matches[wid]
                proof = _proof('shared_connector', label, (*sorted(matches), shared_way))
        if proof is None and stop == 'main':
            own = set(routes(split.main.tags))
            targets = {routes(leg.tags): leg.way for leg, _ in network.outgoing.get(endpoint, ())}
            if own and len(targets) == 1:
                refs, way = next(iter(targets.items()))
                if len(refs) == 1 and not own.intersection(refs):
                    proof = _proof('connected_route', dict(names=[], routes=list(refs)), (way,))
        if proof:
            yield split, side, proof


def catalogue(main, links, junctions, relations, places, countries):
    # First discover exact ramp topology and provenance. Then use the ordinary
    # index to trace the same real upstream carriageway and preserve identities.
    checked = {s.ramp.way: (s, side, proof) for s, side, proof in
               candidates(Network(main, links, places), junctions, countries)}
    synthetic = []
    for rid, (split, _, (_, label, _)) in checked.items():
        d = exitsigns._direction(split.ramp.tags)
        suffix = ':backward' if d < 0 else ':forward'
        tags = dict(split.ramp.tags)
        tags['destination' + suffix] = ';'.join(label['names'])
        tags['destination:ref' + suffix] = ';'.join(label['routes'])
        synthetic.append((rid, np.asarray(split.ramp.nodes[::d], np.int64), tags))
    rows = []
    for obj in exits(main, synthetic, junctions, relations, places, include_german=False):
        src = obj['ways'][0]
        split, side, (method, label, proof_ids) = checked[src['ramp_id']]
        if src['main_id'] != split.main.way:
            continue
        src.update(label=dict(label, ref=split.label['ref']), side=side,
                   fr_only=True, fr_mapped_fallback=True, fr_inferred_destination=method,
                   fr_destination_source=list(proof_ids), fr_continuation_id=split.through.way)
        src['fr_continuation_tags'] = split.through.tags
        if through := throughsigns.label(split.through.tags):
            src['fr_through_label'] = through
        src['ramp_tags'] = split.ramp.tags
        src['approach'] = _simplify(src['approach']).round(7).tolist()
        src['ramp'] = _simplify(_head(src['ramp'], 320.)).round(7).tolist()
        rows.append(dict(id=obj['id'], lon=obj['lon'], lat=obj['lat'], exit=src))
    return sorted(rows, key=lambda row: row['id'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ways', type=Path, required=True, help='trusted sign-builder first-pass pickle')
    ap.add_argument('--nodes', type=Path, required=True, help='matching node-coordinate pickle')
    ap.add_argument('--country-bands', type=Path, required=True)
    ap.add_argument('--snapshot', required=True, help='exact Geofabrik OpenStreetMap extract URL')
    ap.add_argument('--out', type=Path, default=SERVER / 'data' / 'fr_exit_fallbacks.json.gz')
    args = ap.parse_args()
    with args.ways.open('rb') as src:
        main, links, junctions, _, relations, *_ = pickle.load(src)
    with args.nodes.open('rb') as src:
        places = Places(*pickle.load(src))
    rows = catalogue(main, links, junctions, relations, places, countrybounds.BandIndex(args.country_bands))
    hashes = {}
    for name, path in [('ways', args.ways), ('nodes', args.nodes), ('country_bands', args.country_bands)]:
        with path.open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    counts = dict(sorted(Counter(row['exit']['fr_inferred_destination'] for row in rows).items()))
    data = dict(format=1, source=args.snapshot, inputs_sha256=hashes,
                license='© OpenStreetMap contributors, ODbL 1.0', counts=counts, exits=rows)
    body = json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode()
    args.out.write_bytes(gzip.compress(body, mtime=0))
    print(f'{len(rows):,} French directed ramp fallbacks ({counts}); {args.out.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()

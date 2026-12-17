"""Build French through guides from mapped bridge and lane legends and matching directed routes."""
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
import sys
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT/'server'
sys.path.insert(0, str(SERVER))

import countrybounds
import exitsigns
import railtags
import throughsigns
from build_sign_tags import Places


MIN_GAP_M = 300.
MAX_GAP_M = 3200.
MAX_MATCHING_GAP_M = 6400.
MAX_GAP_WAYS = 36
NEXT_DESTINATION_M = 650.
UPSTREAM_CHECK_M = 1300.
RAMP_CLEAR_M = 205.
FORWARD_DOT = .80
LOCAL_PATH_M = 80.
DEFAULT_SOURCE = 'https://download.geofabrik.de/europe/france/france-261128.osm.pbf'
DEFAULT_SNAPSHOT = '2026-11-28T21:20:38Z'
OPEN = ('', 'no', 'false', '0')
MAIN_TAGS = ('highway', 'ref', 'int_ref', 'oneway', 'lanes', 'motorroad', 'expressway')


@dataclass(frozen=True)
class Way:
    nodes: tuple
    tags: dict
    route: tuple
    names: tuple | None
    blank: bool


def _ref(tags):
    refs = {''.join(v.upper().split()) for v in throughsigns.values(tags.get('ref'))}
    if any(not re.fullmatch(r'[ANDMET]\d{1,4}(?:[A-Z]|BIS|TER)?', v) for v in refs):
        return ()
    # A shared European route can begin or end on the same numbered road.
    return tuple(sorted(v for v in refs if not v.startswith('E')))


def _public(tags):
    access = next((tags[k] for k in ('motorcar', 'motor_vehicle', 'vehicle', 'access') if tags.get(k)), '')
    return access not in ('private', 'no', 'customers', 'delivery', 'permit')


def _content(tags):
    # Never use a way with a disputed or lane-dependent legend as a blank gap.
    has_tags = any(k == 'destination' or k.startswith('destination:') for k, v in tags.items() if v)
    content = throughsigns.label(tags) if has_tags else None
    if not content:
        return None, not has_tags
    # throughsigns intentionally bounds display names, but compare the full tags
    # so a disagreement outside the displayed rows still blocks interpolation.
    suffix = ':backward' if exitsigns._direction(tags) < 0 else ':forward'
    normal = tags.get('destination'+suffix, tags.get('destination'))
    lanes = tags.get('destination:lanes'+suffix, tags.get('destination:lanes'))
    if lanes:
        names = [throughsigns.values(v) or throughsigns.values(normal) for v in str(lanes).split('|')]
        return ((tuple(names[0]), False) if names and all(v == names[0] for v in names) else (None, False))
    return tuple(throughsigns.values(normal)), False


def _key(names):
    return tuple(unicodedata.normalize('NFC', v).casefold() for v in names)


def _topology(main, links):
    ways, ins, outs, counts = {}, defaultdict(list), defaultdict(list), Counter()
    for wid, raw, tags in main:
        if len(raw) < 2 or not _public(tags):
            continue
        wid = int(wid)
        direct = exitsigns._direction(tags)
        nodes = tuple(map(int, raw[::direct or 1]))
        first, last = nodes[0], nodes[-1]
        outs[first].append(wid)
        ins[last].append(wid)
        if not direct:
            outs[last].append(wid)
            ins[first].append(wid)
        counts.update(nodes)
        lane = tags.get('highway')
        if (direct and (lane in exitsigns.MAIN_CLASSES or exitsigns.is_expressway(tags))
                and all(tags.get(k, '') in OPEN for k in ('tunnel', 'covered'))
                and first != last and len(set(nodes)) == len(nodes) and (refs := _ref(tags))):
            names, blank = _content(tags)
            ways[wid] = Way(nodes, tags, refs, names, blank)
    ramp_refs = defaultdict(set)
    for _, raw, tags in links:
        if _public(tags):
            refs = _ref(tags)
            for n in raw:
                if (node := int(n)) in counts:
                    # None keeps ordinary unnumbered ramps in the clearance test.
                    ramp_refs[node].update(refs or (None,))
    return ways, ins, outs, counts, ramp_refs


def _path(points):
    ll = np.asarray(points, float)
    if not np.isfinite(ll).all():
        return None
    scale = np.array([111320.*math.cos(math.radians(float(ll[:, 1].mean()))), 111320.])
    distance = np.linalg.norm(np.diff(ll, axis=0)*scale, axis=1)
    if (distance <= .01).any():
        return None
    return ll, np.r_[0., distance.cumsum()], scale


def _at(points, arc, station):
    i = min(len(points)-2, int(np.searchsorted(arc, station, side='right'))-1)
    t = (station-arc[i])/(arc[i+1]-arc[i])
    return i, points[i]*(1.-t)+points[i+1]*t


def _tangent(geom, end):
    ll, arc, scale = geom
    if end:
        delta = (ll[-1]-_at(ll, arc, max(0., arc[-1]-24.))[1])*scale
    else:
        delta = (_at(ll, arc, min(24., arc[-1]))[1]-ll[0])*scale
    length = np.linalg.norm(delta)
    return delta/max(length, .01)


def _record(ways, first, chain, last, geometry, countries, ramps):
    source = ways[first if first is not None else last]
    steps = [geometry(wid)[0] for wid in chain]
    geom = _path(np.vstack([steps[0], *(part[1:] for part in steps[1:])]))
    if geom is None:
        return None
    ll, arc, scale = geom
    if first is not None:
        station = float(arc[-1]/2.)
        check_start = 0.
        start = _tangent(geometry(first), True)
    else:
        station = float(arc[-1]-NEXT_DESTINATION_M)
        check_start = float(max(0., arc[-1]-UPSTREAM_CHECK_M))
        start = (_at(ll, arc, check_start+24.)[1]-_at(ll, arc, check_start)[1])*scale
        start /= max(np.linalg.norm(start), .01)
    finish = _tangent(geometry(last), False)
    # A junction-by-junction heading check alone could follow a tight loop made
    # from short ways. The entire blank interval also keeps forward progress.
    direction = start+finish
    if np.linalg.norm(direction) < 1. or np.dot(start, finish) < FORWARD_DOT:
        return None
    direction /= np.linalg.norm(direction)
    step = (np.diff(ll, axis=0)*scale)[arc[1:] >= check_start]
    if np.any(step@direction < .35*np.linalg.norm(step, axis=1)):
        return None
    joined = [ways[chain[0]].nodes[0], *(node for wid in chain for node in ways[wid].nodes[1:])]
    for node, distance in zip(joined, arc):
        if refs := ramps.get(node):
            if abs(station-distance) < RAMP_CLEAR_M or (distance >= check_start and refs.intersection(source.route)):
                return None
    points = [*ll[arc >= check_start], _at(ll, arc, check_start)[1], geometry(last)[0][1]]
    if first is not None:
        points.append(geometry(first)[0][-2])
    if countries is not None and any(code != 'FR' for code in countries.codes_at(np.asarray(points)[:, ::-1])):
        return None
    k, point = _at(ll, arc, station)
    lo, a = _at(ll, arc, station-LOCAL_PATH_M)
    hi, b = _at(ll, arc, station+LOCAL_PATH_M)
    approach = np.vstack([a, ll[(arc > station-LOCAL_PATH_M) & (arc < station+LOCAL_PATH_M)], b])
    by_segment = [wid for wid, part in zip(chain, steps) for _ in range(len(part)-1)]
    current = ways[by_segment[k]].tags
    evidence = (first, *chain, last)
    digest = hashlib.blake2b(json.dumps(evidence).encode(), digest_size=7, person=b'fr-through').digest()
    identifier = -(1 << 58)-int.from_bytes(digest, 'little')
    names = list(source.names)
    # These are shown as carried-forward names. Distances, cardinals, symbols
    # and lane claims on the bounding ways say nothing about this station.
    routes = throughsigns.values(current['ref']) + throughsigns.values(current.get('int_ref'))
    label = dict(ref='', names=names[:3], routes=list(dict.fromkeys(routes))[:4], direction='')
    if len(names) > 3:
        label['fr_full_names'] = names[:6]
    main_tags = {key: current[key] for key in MAIN_TAGS if key in current}
    method = 'agreeing_anchors' if first is not None else 'direct_continuation'
    anchors = [first, last] if first is not None else [last]
    return dict(id=identifier, lat=float(point[1]), lon=float(point[0]),
                through=dict(approach=approach.tolist(), point=point.tolist(), main_ids=sorted(set(by_segment[lo:hi+1])),
                             label=label, main_tags=main_tags, fr_bundled=True, fr_inferred_destination=True,
                             fr_inference=method, fr_source_ways=anchors))


def records(main, links, coords, countries=None):
    """Sign unambiguous continuous mainlines using their actual adjacent legends."""
    ways, ins, outs, counts, ramps = _topology(main, links)

    @lru_cache(maxsize=None)
    def geometry(wid):
        nodes = ways[wid].nodes
        return _path([coords[n] for n in nodes]) if all(n in coords for n in nodes) else None

    def continuation(wid, forward):
        node = ways[wid].nodes[-1 if forward else 0]
        primary, secondary = (ins[node], outs[node]) if forward else (outs[node], ins[node])
        if primary != [wid] or len(secondary) != 1 or counts[node] != 2:
            return None
        following = secondary[0]
        a, b = ways[wid], ways.get(following)
        if b is None or a.route != b.route or a.tags['highway'] != b.tags['highway']:
            return None
        q = geometry(following)
        if q is None or float(np.dot(_tangent(geometry(wid), forward), _tangent(q, not forward))) < FORWARD_DOT:
            return None
        return following

    out, accepted = [], set()
    anchors = [wid for wid in sorted(ways) if ways[wid].names and geometry(wid) is not None]
    for first in anchors:
        chain, seen, length = [], {first}, 0.
        wid = continuation(first, True)
        while wid is not None and wid not in seen:
            following = ways[wid]
            if not following.blank:
                if length >= MIN_GAP_M and following.names and _key(ways[first].names) == _key(following.names):
                    row = _record(ways, first, chain, wid, geometry, countries, ramps)
                    if row is not None:
                        out.append(row)
                        accepted.update(chain)
                break
            if (len(chain) >= MAX_GAP_WAYS or any(counts[n] != 1 for n in following.nodes[1:-1])):
                break
            length += float(geometry(wid)[1][-1])
            if length > MAX_MATCHING_GAP_M:
                break
            chain.append(wid)
            seen.add(wid)
            wid = continuation(wid, True)
    # A label on the next directed way is supported only by a short advance
    # on that same road. Require twice that distance behind the boundary to
    # ensure the nearby prior road is genuinely blank, with no conflicting
    # or ambiguous posted legend at either side of the proposed location.
    for last in anchors:
        chain, seen, length = [], {last}, 0.
        proof = None
        wid = continuation(last, False)
        while wid is not None and wid not in seen and len(chain) < MAX_GAP_WAYS:
            previous = ways[wid]
            if wid in accepted or (not previous.blank and
                    (not previous.names or _key(previous.names) != _key(ways[last].names))):
                proof = None
                break
            if not previous.blank or any(counts[n] != 1 for n in previous.nodes[1:-1]):
                break
            chain.append(wid)
            seen.add(wid)
            length += float(geometry(wid)[1][-1])
            if proof is None and length >= UPSTREAM_CHECK_M:
                proof = chain[::-1]
            # If the same connected road has a conflicting earlier legend,
            # retain no fallback even beyond the shorter coverage proof.
            if length >= MAX_GAP_M:
                break
            wid = continuation(wid, False)
        if proof:
            row = _record(ways, None, proof, last, geometry, countries, ramps)
            if row is not None:
                out.append(row)
    return sorted(out, key=lambda row: row['id'])


def _mapped_records(ways, coords, countries, exits, relations, kind, *, allow_lane_groups=False):
    tags_by_way = {wid: tags for wid, _, tags in ways}
    records = throughsigns.index_records(ways, coords, exits, relations, allow_bridges=True,
                                         allow_lane_groups=allow_lane_groups, french=True)
    for obj in records:
        extra = obj['ways'][0]
        if countries is not None:
            points = np.asarray(extra['approach'])[:, ::-1]
            if any(code != 'FR' for code in countries.codes_at(points)):
                continue
        source = tags_by_way[extra['main_ids'][0]]
        main_tags = {key: source[key] for key in MAIN_TAGS if key in source}
        if extra['label'].get('fr_mapped_lane_count'):
            main_tags['lanes'] = str(extra['label']['fr_mapped_lane_count'])
        yield dict(id=obj['id'], lat=obj['lat'], lon=obj['lon'],
                   through=dict(extra, main_tags=main_tags, fr_bundled=True, fr_inference=kind))


def mapped_bridges(main, coords, countries=None, *, exits=(), relations=None):
    """Index explicit bridge legends for placement on the matching deck."""
    ways = [row for row in main if row[2].get('bridge', '') not in OPEN and _public(row[2])]
    return _mapped_records(ways, coords, countries, exits, relations, 'mapped_bridge')


def mapped_lane_groups(main, coords, countries=None, *, exits=(), relations=None):
    """Index mapped lanes where the current route and a single destination list agree."""
    relations = relations or {}
    ways = []
    for row in main:
        wid, _, tags = row
        if _public(tags) and any(key.startswith('destination:ref:lanes') for key in tags):
            label = throughsigns.label(tags, relations.get(wid, ()), allow_lane_groups=True, french=True)
            if label and label.get('fr_through_lane_count'):
                ways.append(row)
    return _mapped_records(ways, coords, countries, exits, relations, 'mapped_lane_group', allow_lane_groups=True)


def paired_exit_guides(folder):
    """Paired through boards already cover some stretches of the published French overlay."""
    index = railtags.SignTags(None, None, local=str(folder))
    for row in index.query(-5.6, 41., 10., 51.5, kinds=('exit',)):
        extra = row['exit']
        if label := extra.get('through_label') or extra.get('fr_through_label'):
            yield dict(row, ways=[dict(extra, through_label=label)])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ways', type=Path, required=True, help='trusted signed-road build intermediate')
    cli.add_argument('--nodes', type=Path, required=True, help='matching coordinate build intermediate')
    cli.add_argument('--country-bands', type=Path, required=True)
    cli.add_argument('--overlay', type=Path, default=SERVER/'data'/'fr_signs')
    cli.add_argument('--source-url', default=DEFAULT_SOURCE)
    cli.add_argument('--snapshot', default=DEFAULT_SNAPSHOT)
    cli.add_argument('--out', type=Path, default=SERVER/'data'/'fr_through_fallbacks.json.gz')
    args = cli.parse_args()
    with args.ways.open('rb') as stream:
        main_ways, links, _, _, relations, *_ = pickle.load(stream)
    with args.nodes.open('rb') as stream:
        places = Places(*pickle.load(stream))
    coords = places.coords(np.concatenate([ns for _, ns, _ in main_ways]))
    countries = countrybounds.BandIndex(args.country_bands)
    paired = list(paired_exit_guides(args.overlay))
    through = list(mapped_bridges(main_ways, coords, countries, exits=paired, relations=relations))
    through += list(mapped_lane_groups(main_ways, coords, countries, exits=paired, relations=relations))
    through += records(main_ways, links, coords, countries)
    with args.country_bands.open('rb') as stream:
        bands_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    counts = Counter(obj['through']['fr_inference'] for obj in through)
    data = dict(format=1, source=dict(provider='Geofabrik', url=args.source_url,
                                     replication_timestamp=args.snapshot, country_bands_sha256=bands_sha),
                license='OpenStreetMap contributors, ODbL 1.0', counts=dict(sorted(counts.items())), through=through)
    args.out.write_bytes(gzip.compress(json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode(), mtime=0))
    print(f'{len(through)} French through-destination records: {dict(sorted(counts.items()))}')


if __name__ == '__main__':
    main()

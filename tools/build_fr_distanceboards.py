"""Build regular French motorway confirmation stations from mapped roads.

The published index keeps only stations, their source ways, posted through
legends and estimated kilometres. Distances follow directed OSM mainlines and
links, with a short final connection to an exact matching OSM place centre.

Run with an OSM extract or the trusted local sign-builder ways/nodes pickles.
Requires numpy, scipy, and osmium for the extract mode.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

TOOLS = Path(__file__).resolve().parent
SERVER = TOOLS.parent / 'server'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(SERVER))

import countrybounds
import exitsigns
import frdestinations
import frdistanceboards
import frhighway_refs
import frrouterefs
import throughsigns
import townsigns
from build_sign_tags import first_pass, _rail


LOOKAHEAD_M = 32000.
NEAR_STATION_M = 80.
LOCALITY_CLASSES = {'city': 3, 'town': 2, 'village': 1}
ACCESS_RADIUS = {'city': 5700., 'town': 2800., 'village': 1500.}


def metres(a, b):
    lon = (a[..., 0] - b[..., 0]) * 111320. * np.cos(np.radians((a[..., 1] + b[..., 1]) / 2.))
    lat = (a[..., 1] - b[..., 1]) * 111132.
    return np.hypot(lon, lat)


def sphere(points):
    lon, lat = np.radians(np.asarray(points).T)
    return 6371008.8 * np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def directions(tags):
    direction = exitsigns._direction(tags)
    return (direction,) if direction else (1, -1)


def route_key(tags):
    cls = tags['highway']
    if not exitsigns._direction(tags) or (cls not in exitsigns.MAIN_CLASSES and not exitsigns.is_expressway(tags)):
        return None
    refs = [ref for ref in frrouterefs.compact(tags.get('ref')) if not ref.startswith('S')]
    return (cls, refs[0]) if refs else None


def network(main, links, places):
    ids, lon, lat = places
    points = np.column_stack((lon, lat))
    counts = np.zeros(len(ids), dtype=np.int16)
    ways = []
    for is_link, group in ((False, main), (True, links)):
        for oid, refs, tags in group:
            if len(refs) < 2 or tags.get('access') in ('private', 'no') or tags.get('service') == 'emergency_access':
                continue
            ix = np.searchsorted(ids, refs)
            if np.any(ix >= len(ids)) or np.any(ids[ix] != refs):
                continue
            np.add.at(counts, ix, 1)
            ways.append((oid, ix, tags, is_link))
    junctions = counts > 1
    for _, ix, _, _ in ways:
        junctions[ix[[0, -1]]] = True
    graph_points = points[junctions]
    vertex = np.cumsum(junctions, dtype=np.int32) - 1
    start, end, costs, signed = [], [], [], []
    ramp_ends, main_junctions, ramp_names = set(), set(), defaultdict(set)
    for oid, ix, tags, is_link in ways:
        coords = points[ix]
        arc = np.r_[0., np.cumsum(metres(coords[1:], coords[:-1]))]
        cuts = np.flatnonzero(junctions[ix])
        vertices = vertex[ix[cuts]]
        if not is_link:
            main_junctions.update(vertices)
        for travel in directions(tags):
            # Store the reversed graph so each named locality is routed once.
            a, b = vertices[:-1], vertices[1:]
            start.extend(b if travel > 0 else a)
            end.extend(a if travel > 0 else b)
            costs.extend(np.diff(arc[cuts]))
            if is_link:
                terminal = int(vertices[-1 if travel > 0 else 0])
                ramp_ends.add(terminal)
                label = exitsigns.labels({}, tags, travel < 0, name_limit=6)
                for name in label['names'] if label else ():
                    ramp_names[frdestinations.key(name)].add(terminal)
        key = None if is_link else route_key(tags)
        if key is None:
            continue
        if exitsigns._direction(tags) < 0:
            coords = coords[::-1]
            arc = arc[-1] - arc[::-1]
            cuts = len(coords) - 1 - cuts[::-1]
            vertices = vertices[::-1]
        signed.append(dict(id=oid, route=key, arc=arc, coords=coords, cuts=cuts, vertices=vertices,
                           label=throughsigns.label(tags, allow_lane_groups=True, french=True),
                           ground=all(tags.get(k, 'no') in ('no', '0', 'false', '')
                                      for k in ('bridge', 'tunnel', 'covered'))))
    # Match city centres to the outward end of an exit, or the end of the major
    # road itself. A motorway segment passing nearby without access is insufficient.
    road_ends = set(start).difference(end)
    access = np.asarray(sorted((ramp_ends - main_junctions) | road_ends), dtype=np.int32)
    return graph_points, (start, end, costs), signed, (access, ramp_names)


def chains(ways):
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for i, way in enumerate(ways):
        route, vertices = way['route'], way['vertices']
        outgoing[(route, vertices[0])].append(i)
        incoming[(route, vertices[-1])].append(i)

    def follows(i):
        end = ways[i]['route'], ways[i]['vertices'][-1]
        after = outgoing[end]
        return after[0] if len(incoming[end]) == len(after) == 1 else None

    ordered = sorted(range(len(ways)), key=lambda i: ways[i]['id'])
    starts = []
    for i in ordered:
        way = ways[i]
        before = incoming[(way['route'], way['vertices'][0])]
        if len(before) != 1 or follows(before[0]) != i:
            starts.append(i)
    seen = set()
    for i in starts + ordered:
        chain = []
        while i is not None and i not in seen:
            seen.add(i)
            chain.append(ways[i])
            i = follows(i)
        if chain:
            yield chain


def measured_sources():
    by_way = defaultdict(list)
    labelled_through = [s['source'] for s in frhighway_refs.addon_catalogue()['through']]
    for path in (SERVER / 'data' / 'fr_signs').glob('*/*.json.gz'):
        with gzip.open(path, 'rt', encoding='utf-8') as file:
            labelled_through.extend(r['d'] for r in json.load(file)['objects']
                                    if r['k'] == 'through' and r['d']['label'].get('distances'))
    for source in labelled_through:
        if source['label'].get('distances'):
            for wid in source['main_ids']:
                by_way[wid].append(np.asarray(source['point']))
    return by_way


def on_way(way, station):
    arc, coords = way['arc'], way['coords']
    a, b = max(0., station - NEAR_STATION_M), min(float(arc[-1]), station + NEAR_STATION_M)
    targets = np.r_[a, arc[(arc > a) & (arc < b)], b]
    point = np.asarray([np.interp(station, arc, coords[:, i]) for i in range(2)])
    path = np.column_stack([np.interp(targets, arc, coords[:, i]) for i in range(2)])
    return point, path


def potential_stations(ways, measured):
    for chain in chains(ways):
        ends = np.cumsum([w['arc'][-1] for w in chain])
        begins = np.r_[0., ends[:-1]]
        labelled = [i for i, way in enumerate(chain) if way['label'] and not way['label'].get('distances')]
        if not labelled:
            continue
        surveyed = np.asarray([point for way in chain for point in measured.get(way['id'], ())])
        # A break in mapped continuity starts a new interval. Waiting the full
        # interval avoids adding boards on either side of short map gaps.
        for station in np.arange(frdistanceboards.SPACING_M, ends[-1], frdistanceboards.SPACING_M):
            i = int(np.searchsorted(ends, station, side='right'))
            way = chain[i]
            if not way['ground']:
                continue
            j = bisect_left(labelled, i)
            if j >= len(labelled) or begins[labelled[j]] - station > LOOKAHEAD_M:
                continue
            posted = chain[labelled[j]]['label']
            s = station - begins[i]
            point, approach = on_way(way, s)
            if len(surveyed) and np.any(metres(surveyed, point) <= frdistanceboards.MEASURED_GAP_M):
                continue
            after = int(np.searchsorted(way['arc'][way['cuts']], s, side='right'))
            cost = float(way['arc'][way['cuts'][after]] - s)
            yield dict(way=way['id'], kind=way['route'][0], route=way['route'][1],
                       point=point, approach=approach, vertex=int(way['vertices'][after]), cost=cost,
                       names=posted.get('fr_full_names', posted['names']),
                       routes=[ref for ref in frrouterefs.compact(posted['routes']) if not ref.startswith('S')],
                       posted=posted if i == j else {})


def locality_names(candidates, wanted):
    grouped = defaultdict(list)
    for candidate in candidates:
        name = frdestinations.key(candidate['name'])
        kind = candidate.get('place')
        if name in wanted and kind in LOCALITY_CLASSES:
            grouped[name].append((LOCALITY_CLASSES[kind], int(candidate['id']), kind,
                                  np.array([candidate['lon'], candidate['lat']])))
    for name, options in sorted(grouped.items()):
        options.sort(key=lambda row: (-row[0], row[1]))
        rank, _, kind, point = options[0]
        if any(row[0] == rank and metres(point, row[-1]) > 1500. for row in options[1:]):
            continue
        yield name, kind, point


def access_points(graph_points, access, localities):
    exits, ramp_names = access
    if not len(exits):
        return
    tree = cKDTree(sphere(graph_points[exits]))
    for name, kind, point in localities:
        radius = ACCESS_RADIUS[kind]
        near = exits[tree.query_ball_point(sphere([point])[0], radius)]
        named = np.asarray(sorted(ramp_names.get(name, ())), dtype=np.int32)
        if len(named):
            named = np.intersect1d(named, exits)
            named = named[metres(graph_points[named], point) <= radius * 1.5]
        near = np.union1d(named, near)
        if len(near):
            weights = metres(graph_points[near], point)
            yield name, point, near, weights


def route_distances(graph_points, edges, access, stations, places):
    wanted = defaultdict(list)
    for i, item in enumerate(stations):
        for name in item['names']:
            wanted[frdestinations.key(name)].append(i)
    start, end, weights = edges
    named = {}
    for name, point, terminals, costs in access_points(graph_points, access, locality_names(places, wanted)):
        seed = len(graph_points) + len(named)
        start.extend([seed] * len(terminals))
        end.extend(terminals)
        weights.extend(costs)
        named[name] = seed, point
    start, end, weights = map(np.asarray, (start, end, weights))
    order = np.lexsort((end, start))
    start, end, weights = (arr[order] for arr in (start, end, weights))
    unique = np.flatnonzero(np.r_[True, (start[1:] != start[:-1]) | (end[1:] != end[:-1])])
    n = len(graph_points) + len(named)
    graph = csr_matrix((np.minimum.reduceat(weights, unique), (start[unique], end[unique])), shape=(n, n))
    km = defaultdict(dict)
    for name, (seed, point) in named.items():
        distances = dijkstra(graph, indices=seed, limit=1_400_000.)
        for i in wanted[name]:
            station = stations[i]
            distance = distances[station['vertex']] + station['cost']
            direct = metres(point, station['point'])
            if not 1200. <= distance <= min(1_400_000., direct * 3. + 18000.):
                continue
            km[i][name] = int(math.floor(distance / 1000. + .5))
    return km


def build(main, links, coords, places, countries, measured):
    graph, edges, ways, access = network(main, links, coords)
    potential = list(potential_stations(ways, measured))
    codes = countries.codes_at([(r['point'][1], r['point'][0]) for r in potential])
    stations = [r for r, code in zip(potential, codes) if code == 'FR']
    print(f'{len(ways):,} directed route ways, {len(graph):,} junctions, {len(stations):,} candidate stations', flush=True)
    if not stations:
        return []
    routed = route_distances(graph, edges, access, stations, places)
    rows = []
    for i, station in enumerate(stations):
        distances, names, seen = [], [], set()
        for name in station['names']:
            key = frdestinations.key(name)
            if key in routed[i] and key not in seen:
                seen.add(key)
                names.append(name)
                distances.append(str(routed[i][key]))
        if not names:
            continue
        point = np.round(station['point'], 7).tolist()
        uid = f'{station["way"]}:{point}'
        routes = list(frrouterefs.compact((station['route'], *station['routes'])))
        label = dict(ref='', names=names, routes=routes, distances=distances, colour='blue', fr_estimated_distances=True)
        for field in ('fr_posted_route_refs', 'fr_itineraries'):
            if field in station['posted']:
                label[field] = station['posted'][field]
        rows.append({'id': -(1 << 59) - int.from_bytes(hashlib.blake2b(uid.encode(), digest_size=7).digest(), 'little'),
                     'class': station['kind'], 'point': point, 'approach': np.round(station['approach'], 7).tolist(),
                     'main_ids': [station['way']], 'label': label})
    return sorted(rows, key=lambda row: (row['point'], row['id']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--snapshot', type=Path, help='trusted local sign-builder ways.pickle/nodes.pickle directory')
    source.add_argument('--planet', help='path to the map extract used for the ordinary sign index')
    parser.add_argument('--country-bands', required=True, type=Path)
    parser.add_argument('--source-label', required=True, help='versioned source data identity for attribution')
    parser.add_argument('--out', default=frdistanceboards.DATA, type=Path)
    args = parser.parse_args()
    if args.snapshot:
        with (args.snapshot / 'ways.pickle').open('rb') as file:
            main_ways, links, *_ = pickle.load(file)
        with (args.snapshot / 'nodes.pickle').open('rb') as file:
            coords = pickle.load(file)
    else:
        main_ways, links, *_ = first_pass(args.planet)
        ids = np.unique(np.concatenate([refs for _, refs, _ in main_ways + links]))
        coords = _rail().second_pass(args.planet, ids)
    countries = countrybounds.BandIndex(args.country_bands)
    rows = build(main_ways, links, coords, townsigns.bundled().places, countries, measured_sources())
    out = dict(format=1, spacing_m=int(frdistanceboards.SPACING_M), source=args.source_label,
               places=townsigns.bundled().metadata['source'], license='ODbL-1.0 (OpenStreetMap contributors)',
               stations=rows)
    raw = json.dumps(out, ensure_ascii=False, separators=(',', ':')).encode()
    pending = args.out.with_suffix(args.out.suffix + '.part')
    pending.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    pending.replace(args.out)
    print(f'{len(rows):,} estimated boards, {args.out.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()

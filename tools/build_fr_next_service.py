"""Measure the route from an occasional board to the next mapped French service area."""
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
from collections import defaultdict
import gzip
import json
from pathlib import Path
import pickle

import numpy as np

from build_fr_distanceboards import SERVER, chains, metres, on_way, route_key
from build_fr_service_areas import elements
import countrybounds
import exitsigns


SITE_CLEARANCE_M = 1400.
MIN_DESTINATION_M = 4500.
MAX_DESTINATION_M = 90000.
MIN_SPACING_M = 12000.


def _public(tags):
    access = next((tags[k] for k in ('motorcar', 'motor_vehicle', 'vehicle', 'access') if tags.get(k)), '')
    return access not in ('private', 'no', 'customers', 'delivery', 'permit')


def _roads(main, places):
    ids, lon, lat = places
    output = []
    for way, refs, tags in main:
        route = route_key(tags)
        if route is None or len(refs) < 2 or not _public(tags):
            continue
        ns = np.asarray(refs)[::exitsigns._direction(tags)]
        ii = np.searchsorted(ids, ns)
        if (ii >= len(ids)).any() or not np.array_equal(ids[ii], ns):
            continue
        road = np.column_stack((lon[ii], lat[ii]))
        arc = np.r_[0., np.cumsum(metres(road[1:], road[:-1]))]
        if arc[-1] < .1:
            continue
        output.append(dict(id=int(way), route=route, vertices=ns[[0, -1]], nodes=ns, coords=road, arc=arc,
                           ground=all(tags.get(k, 'no') in ('no', '0', 'false', '') for k in ('bridge', 'tunnel'))))
    return output


def _facilities(paths):
    sites = {}
    for path in paths:
        for osm_type, ident, tags, points in elements(path):
            kind = tags.get('highway')
            if kind in ('services', 'rest_area') and _public(tags):
                sites[f'{osm_type[0]}{ident}'] = kind, np.asarray(points)
    return sites


def _matches(roads, links, sites):
    """Attach each existing service approach to the very node where its one-way ramp leaves."""
    by_way = {way['id']: way for way in roads}
    ramps = {wid: refs[0 if direction > 0 else -1] for wid, refs, tags in links
             if len(refs) > 1 and _public(tags) and (direction := exitsigns._direction(tags))}
    matches = defaultdict(list)
    for row in sites:
        node = ramps.get(row['ramp_id'])
        if node is None:
            continue
        q = np.asarray(row['junction'])
        for ident in row['main_ids']:
            road = by_way.get(ident)
            if road is None:
                continue
            for i in np.flatnonzero(road['nodes'] == node):
                path = road['coords']
                if metres(path[i], q) > 8.:
                    continue
                a, b = path[max(0, i-1)], path[min(i+1, len(path)-1)]
                tangent = (b-a)*[np.cos(np.radians(q[1])), 1.]
                if np.dot(row['travel'], tangent) > .80*np.linalg.norm(tangent):
                    matches[ident].append((float(road['arc'][i]), row))
    return matches


def _next_rows(chain, candidates, boundaries):
    arc = np.r_[0., np.cumsum([way['arc'][-1] for way in chain])]
    last = -np.inf
    for (start, past), (end, ahead) in zip(candidates, candidates[1:]):
        if past['facility'] is None or ahead['facility'] is None or past['osm_site'] == ahead['osm_site']:
            continue
        if past['name'].casefold() == ahead['name'].casefold() or end-start < SITE_CLEARANCE_M+MIN_DESTINATION_M:
            continue
        kind, _ = ahead['facility']
        _, shape = past['facility']
        clear = max(SITE_CLEARANCE_M, float(metres(shape, np.asarray(past['junction'])).max())+600.)
        earliest = max(start+clear, last+MIN_SPACING_M)
        for extra in (0., 120., 240., 400., 600.):
            s = earliest+extra
            if not MIN_DESTINATION_M <= end-s <= MAX_DESTINATION_M:
                continue
            w = int(np.searchsorted(arc, s, side='right'))-1
            way = chain[w]
            if not way['ground']:
                continue
            point, approach = on_way(way, s-arc[w])
            if np.any(metres(approach[[0, -1]], point) < 17.) or boundaries.at(point[1], point[0]) != 'FR':
                continue
            if boundaries.at(ahead['junction'][1], ahead['junction'][0]) != 'FR':
                continue
            cls, ref = way['route']
            yield dict(id=-ahead['ramp_id'], point=point.round(7).tolist(), approach=approach.round(7).tolist(),
                       main_ids=[way['id']], **{'class': cls}, ref=ref, name=ahead['name'], kind=kind,
                       distance_m=round(end-s), next_ramp=ahead['ramp_id'], after_ramp=past['ramp_id'],
                       osm_site=ahead['osm_site'])
            last = s
            break


def stations(main, links, places, sites, facilities, boundaries):
    roads = _roads(main, places)
    matches = _matches(roads, links, sites)
    result = {}
    for chain in chains(roads):
        visits, travelled = {}, 0.
        for road in chain:
            for s, row in matches.get(road['id'], ()):
                visits.setdefault(row['ramp_id'], (s+travelled, dict(row, facility=facilities.get(row.get('osm_site')))))
            travelled += road['arc'][-1]
        ordered = sorted(visits.values(), key=lambda value: (value[0], value[1]['ramp_id']))
        for row in _next_rows(chain, ordered, boundaries):
            result.setdefault(row['id'], row)
    return [result[i] for i in sorted(result)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('facilities', nargs='+', type=Path, help='pinned OSM area footprint or tagged-node extracts')
    ap.add_argument('--ways', type=Path, required=True, help='trusted signed-road index build intermediate')
    ap.add_argument('--nodes', type=Path, required=True, help='matching node coordinate intermediate')
    ap.add_argument('--country-bands', type=Path, required=True)
    ap.add_argument('--snapshot', required=True, help='Geofabrik France snapshot timestamp')
    ap.add_argument('--out', type=Path, default=SERVER / 'data' / 'fr_next_service.json.gz')
    args = ap.parse_args()
    with args.ways.open('rb') as stream:
        roads, ramps, *_ = pickle.load(stream)
    with args.nodes.open('rb') as stream:
        places = pickle.load(stream)
    sites = json.loads((SERVER / 'data' / 'fr_service_areas.json').read_bytes())['sites']
    rows = stations(roads, ramps, places, sites, _facilities(args.facilities), countrybounds.BandIndex(args.country_bands))
    data = dict(format=1, source=f'Geofabrik France OpenStreetMap snapshot {args.snapshot} and bundled service approaches.',
                license='OpenStreetMap contributors, ODbL 1.0', distance='Directed road metres to next access ramp',
                stations=rows)
    args.out.write_bytes(gzip.compress(json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode(), mtime=0))
    print(f'{len(rows)} measured next-service stations')


if __name__ == '__main__':
    main()

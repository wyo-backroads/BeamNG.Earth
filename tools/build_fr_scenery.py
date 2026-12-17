"""Refresh emergency-refuge sign sites from the French OSM signed-road index inputs."""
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
from datetime import date
import json
from pathlib import Path
import pickle

import numpy as np

from build_fr_distanceboards import SERVER, chains, metres
from build_fr_next_service import _roads
import countrybounds


SPACING_M = 2400.
LEAD_M = (105., 90., 120., 135.)


def emergency_bays(path):
    import osmium

    points = osmium.FileProcessor(str(path), osmium.osm.NODE).with_filter(osmium.filter.KeyFilter('highway'))
    return {node.id: (node.location.lon, node.location.lat) for node in points
            if node.tags.get('highway') == 'emergency_bay' and node.location.valid()}


def approach(chain, limits, event, feature):
    for lead in LEAD_M:
        station = event - lead
        if station < 21.:
            continue
        i = int(np.searchsorted(limits, station, side='right')) - 1
        road = chain[i]
        s = station - limits[i]
        arc, coords = road['arc'], road['coords']
        if not road['ground'] or min(s, arc[-1] - s) < 21.:
            continue
        samples = np.column_stack([np.interp([s-20., s, s+20.], arc, line) for line in coords.T])
        point = samples[1]
        scale = np.array([np.cos(np.radians(point[1])), 1.])
        travel = (samples[-1]-samples[0])*scale
        length = np.linalg.norm(travel)
        if length <= 0.:
            continue
        travel /= length
        delta = (feature-point)*scale*111132.
        if np.dot(delta, travel) >= 54. and np.dot(delta, [travel[1], -travel[0]]) >= -1.4:
            return road, samples, travel


def refuge_sites(roads, bays, bounds):
    candidates = {}
    for chain in chains(roads):
        limits = np.r_[0., np.cumsum([road['arc'][-1] for road in chain])]
        if limits[-1] < 110.:
            continue
        for i, road in enumerate(chain):
            if not road['ground']:
                continue
            for j, node in enumerate(road['nodes']):
                if node in candidates or node not in bays:
                    continue
                feature = np.asarray(bays[node])
                if metres(feature, road['coords'][j]) > 1.:
                    continue
                carrier = approach(chain, limits, limits[i]+road['arc'][j], feature)
                if carrier is None:
                    continue
                way, samples, travel = carrier
                candidates[node] = dict(id=f'bay-n{node}', kind='pull_over', point=samples[1].round(7).tolist(),
                                        travel=travel.round(6).tolist(), road_ids=[way['id']], route=way['route'][1],
                                        approach=samples.round(7).tolist(), feature_point=feature.tolist(),
                                        source=[dict(url=f'https://www.openstreetmap.org/node/{node}', feature=f'n{node}',
                                                     tags={'highway': 'emergency_bay'})])

    ordered = sorted(candidates.values(), key=lambda row: (*row['point'][::-1], row['id']))
    nearby = defaultdict(list)
    for row, country in zip(ordered, bounds.codes_at([row['point'][::-1] for row in ordered])):
        if country != 'FR':
            continue
        point = np.asarray(row['point'])
        x, y = np.floor(point / .04).astype(int)
        route = row['route']
        others = [prior for a in range(x-1, x+2) for b in range(y-1, y+2) for prior in nearby[route, a, b]]
        if any(np.dot(prior['travel'], row['travel']) > .60 and metres(np.asarray(prior['point']), point) < SPACING_M
               for prior in others):
            continue
        nearby[route, x, y].append(row)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('extract', type=Path, help='same French OSM PBF snapshot used to build the road index')
    parser.add_argument('--ways', type=Path, required=True, help='trusted signed-road index build intermediate')
    parser.add_argument('--nodes', type=Path, required=True, help='matching node coordinate intermediate')
    parser.add_argument('--country-bands', type=Path, required=True)
    parser.add_argument('--snapshot', type=date.fromisoformat, required=True, help='Geofabrik France snapshot date (YYYY-MM-DD)')
    parser.add_argument('--out', type=Path, default=SERVER / 'data' / 'fr_scenery_sites.json')
    args = parser.parse_args()
    with args.ways.open('rb') as stream:
        main_roads, *_ = pickle.load(stream)
    with args.nodes.open('rb') as stream:
        places = pickle.load(stream)
    data = json.loads(args.out.read_bytes())
    reviewed = [row for row in data['sites'] if row['kind'] != 'pull_over']
    measured = list(refuge_sites(_roads(main_roads, places), emergency_bays(args.extract),
                                 countrybounds.BandIndex(args.country_bands)))
    snapshot = args.snapshot.strftime('%y%m%d')
    data.update(sites=reviewed + measured, emergency_bay_snapshot=args.snapshot.isoformat(),
                emergency_bay_source=f'https://download.geofabrik.de/europe/france/france-{snapshot}.osm.pbf',
                emergency_bay_spacing_m=int(SPACING_M))
    args.out.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':'))+'\n', encoding='utf-8')
    print(f'{len(reviewed)} reviewed sites and {len(measured)} emergency-refuge sites')


if __name__ == '__main__':
    main()

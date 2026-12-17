"""Measure periodic French speed reminders on directed OSM motorway runs."""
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
from itertools import groupby
import json
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_fr_distanceboards import SERVER, chains, metres, on_way
from build_fr_next_service import _public, _roads
import countrybounds
import exitsigns


CADENCE_M = 2000.
MERGE_M = 300.  # same motorway entrance offset as earthfast.speed_sign_place
CHANGE_M = 5.
FINAL_CLEARANCE_M = 1000.
ALTERNATES_M = (0., 70., -70., 160., -160., 300., -300., 480., -480.)


def _speed(tags, direction):
    side = 'backward' if direction < 0 else 'forward'
    if (any(tags.get(key) for key in ('maxspeed:conditional', f'maxspeed:{side}:conditional'))
            or tags.get('maxspeed:variable') not in (None, '', 'no', 'false', '0')):
        return None
    value = tags.get(f'maxspeed:{side}', tags.get('maxspeed', ''))
    if value.isascii() and value.isdecimal():
        kmh = int(value)
        lanes = tags.get(f'maxspeed:lanes:{side}', tags.get('maxspeed:lanes', ''))
        if 30 <= kmh <= 130 and kmh % 5 == 0 and all(v.strip() in ('', value) for v in lanes.split('|')):
            return kmh
    return None


def _merges(links, places):
    ids, lon, lat = places
    joined = defaultdict(list)
    for _, refs, tags in links:
        direction = exitsigns._direction(tags)
        if (not direction or tags['highway'] not in ('motorway_link', 'trunk_link') or len(refs) < 2
                or not _public(tags)):
            continue
        a, b = refs[-2:] if direction > 0 else refs[:2][::-1]
        i, j = np.searchsorted(ids, [a, b])
        if j >= len(ids) or i >= len(ids) or ids[i] != a or ids[j] != b:
            continue
        tangent = _axis(np.array([lon[i], lat[i]]), np.array([lon[j], lat[j]]))
        if tangent is not None:
            joined[b].append(tangent)
    return joined


def _axis(a, b):
    delta = (b-a) * [np.cos(np.radians(a[1])), 1.]
    length = np.linalg.norm(delta)
    return delta / length if length > 1e-8 else None


def _merge_stations(chain, arc, joined):
    result = set()
    for i, way in enumerate(chain):
        if not way['ground']:
            continue
        coords = way['coords']
        for j, node in enumerate(way['nodes']):
            if node not in joined or (i == 0 and j == 0):
                continue
            tangent = _axis(coords[max(0, j-1)], coords[min(len(coords)-1, j+1)])
            if tangent is not None and any(np.dot(tangent, t) >= .55 for t in joined[node]):
                result.add(round(float(arc[i]+way['arc'][j])+MERGE_M, 2))
    return sorted(result)


def _stations(chain, arc, start, end, anchors, kmh, boundaries, coverage):
    bounds = [*anchors[anchors.searchsorted(start):anchors.searchsorted(end)], end]
    for initial, limit in zip(bounds, bounds[1:]):
        previous = initial
        for planned in np.arange(initial+CADENCE_M, limit-FINAL_CLEARANCE_M, CADENCE_M):
            for offset in ALTERNATES_M:
                station = planned+offset
                if station >= limit-FINAL_CLEARANCE_M or station-previous < CADENCE_M-480.:
                    continue
                i = int(arc.searchsorted(station, side='right'))-1
                way = chain[i]
                if not way['ground']:
                    continue
                p, approach = on_way(way, station-arc[i])
                if np.any(metres(approach[[0, -1]], p) < 15.) or boundaries.at(p[1], p[0]) != 'FR':
                    continue
                yield dict(point=p.round(7).tolist(), approach=approach.round(7).tolist(), main_ids=[way['id']],
                           **{'class': way['route'][0]}, route=way['route'][1], kmh=kmh,
                           since_initial_m=round(station-initial))
                previous = station
                break
        if previous > initial and coverage is not None:
            # Collect whole source ways within the known repeat interval. Partial
            # pieces stay on the existing speed-sign logic at a change or junction.
            lo, hi = int(arc.searchsorted(initial)), int(arc.searchsorted(limit, side='right'))-1
            coverage.update((kmh, way['id']) for way in chain[lo:hi])


def stations(main, links, coords, tags, boundaries, coverage=None):
    roads = _roads(main, coords)
    source = {wid: direction for wid, _, t in main if (direction := exitsigns._direction(t))}
    for r in roads:
        raw = tags.get(r['id'], {})
        r['speed'] = _speed(raw, source[r['id']]) if _public(raw) else None
    joined = _merges(links, coords)
    for chain in chains(roads):
        arc = np.r_[0., np.cumsum([w['arc'][-1] for w in chain])]
        if arc[-1] < CADENCE_M+FINAL_CLEARANCE_M:
            continue
        merges = _merge_stations(chain, arc, joined)
        runs = []
        first = 0
        for speed, rows in groupby(chain, key=lambda r: r['speed']):
            end = first + sum(1 for _ in rows)
            runs.append((first, end, speed))
            first = end
        for first, end, speed in runs:
            if speed is None or arc[end]-arc[first] < CADENCE_M+FINAL_CLEARANCE_M:
                continue
            events = [x for x in merges if arc[first]+25. <= x < arc[end]]
            if first and chain[first-1]['speed'] is not None and chain[first]['ground']:
                events.append(arc[first] + CHANGE_M)
            anchors = np.asarray(sorted(set(events)))
            yield from _stations(chain, arc, arc[first], arc[end], anchors, speed, boundaries, coverage)


def way_tags(source, wanted):
    """Read only the retained roadway IDs and speed/access tags from a full or way-only PBF."""
    import osmium

    reader = osmium.FileProcessor(osmium.io.File(source, 'pbf'), osmium.osm.WAY)
    for w in reader.with_filter(osmium.filter.KeyFilter('highway')):
        if w.id in wanted:
            yield w.id, {t.k: t.v for t in w.tags if t.k.startswith('maxspeed') or
                         t.k in ('access', 'motorcar', 'motor_vehicle', 'vehicle')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ways', type=Path, required=True, help='trusted road index build intermediate')
    parser.add_argument('--nodes', type=Path, required=True, help='matching node coordinate intermediate')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--way-speeds', type=Path, help='JSON speed tags keyed by OSM way ID from the same snapshot')
    group.add_argument('--extract', help='France OSM PBF path, or an empty name for a PBF stream on stdin')
    parser.add_argument('--country-bands', type=Path, required=True)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--out', type=Path, default=SERVER/'data'/'fr_rappel.json.gz')
    args = parser.parse_args()
    with args.ways.open('rb') as f:
        main, links, *_ = pickle.load(f)
    with args.nodes.open('rb') as f:
        coords = pickle.load(f)
    tags = ({int(k): v for k, v in json.loads(args.way_speeds.read_bytes()).items()} if args.way_speeds else
            dict(way_tags(args.extract, {wid for wid, _, _ in main})))
    coverage = set()
    rows = sorted(stations(main, links, coords, tags, countrybounds.BandIndex(args.country_bands), coverage),
                  key=lambda r: (r['point'], r['main_ids'], r['kmh']))
    doc = dict(format=1, source=f'Geofabrik France OpenStreetMap snapshot {args.snapshot}',
               license='OpenStreetMap contributors, ODbL 1.0', cadence_m=int(CADENCE_M), stations=rows,
               coverage=sorted(coverage))
    args.out.write_bytes(gzip.compress(json.dumps(doc, separators=(',', ':')).encode(), mtime=0))
    print(f'{len(rows)} direction-verified {CADENCE_M:.0f} m RAPPEL stations')


if __name__ == '__main__':
    main()

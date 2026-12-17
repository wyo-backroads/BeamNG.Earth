"""Compile French numbered PR markers from IGN BD TOPO and mapped OSM milestones."""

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
import csv
import json
import math
from pathlib import Path
import pickle
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'server'))

import countrybounds
import frkilometermarkers as markers


IGN = 'https://data.geopf.fr/wfs/ows?service=WFS&version=2.0.0&request=DescribeFeatureType&typeNames=BDTOPO_V3:point_de_repere'
EXPORT = 'https://www.data.gouv.fr/datasets/point-de-repere-des-routes-departementales-nationales-et-autoroutes'
OSM = 'https://download.geofabrik.de/europe/france/france-261128.osm.pbf'
METROPOLITAN = re.compile(r'(?:0[1-9]|[1-8][0-9]|9[0-5]|2[AB])')


def _pr(value):
    match = re.fullmatch(r'(\d{1,4})(?:[.,]0+)?\s*(?:km)?', str(value or '').strip())
    return int(match[1]) if match else None


def _bearing(text):
    try:
        value = float(text)
    except (ValueError, TypeError):
        return -1
    return round(value) % 360 if 0. <= value <= 360. else -1


def _location(lon, lat):
    try:
        lon, lat = float(lon), float(lat)
    except (ValueError, TypeError):
        return None
    if -6. <= lon <= 10.1 and 41. <= lat <= 51.5:
        return round(lon*1e7), round(lat*1e7)
    return None


def mapped_rows(milestones):
    for node, (lon, lat, tags) in milestones.items():
        route = markers.route_ref(tags.get('ref'))
        location = _location(lon, lat)
        pr = _pr(tags.get('distance'))
        if route and location is not None and pr is not None:
            # Numeric OSM direction tags describe which way the face points.
            facing = _bearing(tags.get('direction'))
            yield markers.Marker(*location, route, pr, int(node), (facing+180) % 360 if facing >= 0 else -1)


def _read_ign(path):
    if path.suffix == '.json':
        doc = json.loads(path.read_text(encoding='utf-8'))
        for feature in doc['features']:
            geom = feature.get('geometry') or {}
            if geom.get('type') == 'Point':
                yield geom['coordinates'][:2], feature['properties']
    else:
        with path.open(encoding='utf-8-sig', newline='') as source:
            for row in csv.DictReader(source):
                yield (row['X'], row['Y']), row


def _metres(a, b):
    return (b.lon-a.lon)*.011132*math.cos(math.radians(.5e-7*(a.lat+b.lat))), (b.lat-a.lat)*.011054


def _directions(rows):
    for i, current in enumerate(rows):
        vectors = []
        for delta in (-1, 1):
            if not 0 <= i+delta < len(rows):
                continue
            other = rows[i+delta]
            x, y = _metres(current, other)
            length = math.hypot(x, y)
            if abs(other.km-current.km) == 1 and 150. <= length <= 1850.:
                vectors.append((delta*x/length, delta*y/length))
        if vectors and (len(vectors) == 1 or sum(a*b for a, b in zip(*vectors)) > .70):
            yield round(math.degrees(math.atan2(*map(sum, zip(*vectors))))) % 360
        else:
            yield -1


def ign_rows(paths):
    groups = defaultdict(set)
    for path in paths:
        for xy, row in _read_ign(path):
            route = markers.route_ref(row.get('route'))
            dep = str(row.get('code_insee_du_departement') or '').upper().zfill(2)
            pr = _pr(row.get('numero'))
            if (not route or route[0] == 'A' or not METROPOLITAN.fullmatch(dep) or pr is None or pr in (0, 999)
                    or row.get('type_de_pr') != 'PR' or row.get('statut') != 'PR valide'):
                continue
            if point := _location(*xy):
                key = dep, route, row.get('identifiant_de_section') or '', row.get('cote') or 'U'
                groups[key].add(markers.Marker(*point, route, pr))
    for key, matches in sorted(groups.items()):
        _, route, _, side = key
        ordered = sorted(matches, key=lambda row: (row.km, row.lon, row.lat))
        all_directions = list(_directions(ordered)) if side in ('D', 'G') else [-1]*len(ordered)
        # Keep all national stations and one in three departmental stations.
        # A short departmental section still gets one of its published points.
        stride = 3 if route.startswith('D') else 1
        for idx in [i for i, row in enumerate(ordered) if row.km % stride == 0] or [len(ordered)//2]:
            heading = all_directions[idx]
            if side == 'G' and heading >= 0:
                heading = (heading+180) % 360
            yield ordered[idx]._replace(heading=heading)


def select(mapped, official, countries=None):
    seen = defaultdict(list)
    rows = [*sorted(mapped), *sorted(official)]
    codes = countries.codes_at([(row.lat*1e-7, row.lon*1e-7) for row in rows]) if countries else ['FR']*len(rows)
    for row, country in zip(rows, codes):
        if country != 'FR':
            continue
        key = row.route, row.km
        x, y = row.lon//50000, row.lat//50000
        others = (other for i in range(x-1, x+2) for j in range(y-1, y+2) for other in seen[key, i, j])
        if any(bool(row.node) == bool(other.node) and math.hypot(*_metres(row, other)) <= 5. for other in others):
            continue
        seen[key, x, y].append(row)
        yield row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ways', type=Path, required=True, help='Trusted French OSM sign-shard first pass')
    ap.add_argument('--ign', type=Path, nargs='+', required=True, help='March 2025 or April 2026 export, optional WFS GeoJSON')
    ap.add_argument('--country-bands', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=markers.DATA)
    opts = ap.parse_args()
    with opts.ways.open('rb') as source:
        _, _, _, milestones, *_ = pickle.load(source)
    rows = list(select(mapped_rows(milestones), ign_rows(opts.ign), countrybounds.BandIndex(opts.country_bands)))
    cells = defaultdict(list)
    for row in sorted(rows):
        cells[row.lon//markers.GRID, row.lat//markers.GRID].append(row)
    counts = {f'{"OSM" if node else "IGN"}-{prefix}': count for (node, prefix), count in
              sorted(Counter((bool(row.node), row.route[0]) for row in rows).items())}
    doc = dict(sources=[{'url': IGN, 'export': EXPORT, 'attribution': 'IGN BD TOPO®',
                         'license': 'Licence Ouverte 2.0', 'files': [path.name for path in opts.ign]},
                        {'url': OSM, 'attribution': 'OpenStreetMap contributors', 'license': 'ODbL 1.0'}], counts=counts)
    keys = sorted(cells)
    route_ids = {ref: i for i, ref in enumerate(sorted({row.route for row in rows}))}
    points = np.asarray([(r.lon, r.lat, route_ids[r.route], r.km, r.node, r.heading)
                         for key in keys for r in cells[key]], dtype=markers.POINT_DTYPE)
    offsets = np.r_[0, np.cumsum([len(cells[key]) for key in keys])].astype(np.int32)
    np.savez_compressed(opts.out, version=np.asarray(1), cells=np.asarray(keys, dtype=np.int16),
                        offsets=offsets, routes=np.array(tuple(route_ids)), points=points,
                        metadata=np.asarray(json.dumps(doc, ensure_ascii=False, separators=(',', ':'))))
    print(f'{len(rows):,} points in {len(cells):,} grid cells, {opts.out.stat().st_size:,} bytes: {counts}')


if __name__ == '__main__':
    main()

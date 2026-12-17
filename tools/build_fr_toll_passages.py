"""Match mapped public toll crossings to explicitly open roofs and OSM building passages.

Supply a local OSM JSON export (elements with id, type, version, way nodes and tags)
and a populated Overture PMTiles cache for the pinned release. No live map requests.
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
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))

import frtollsource
import geodesy
import mapcells
import netfetch
import pmtiles
import signplacement


def roofs(reader, rows):
    by_key = {}
    for node, lon, lat, _ in rows:
        by_key.setdefault(mapcells.cell_of(lat, lon), []).append((node, lon, lat))
    for key in sorted(by_key):
        layer = reader.query('buildings', key)[0]
        if not len(layer):
            continue
        layer.localize(geodesy.EnuFrame(*key.center()))
        for node, lon, lat in by_key[key]:
            frame = geodesy.EnuFrame(lat, lon)
            bounds = layer.boxes(frame)
            for i in np.flatnonzero((bounds[:, :2] < 0).all(axis=1) & (bounds[:, 2:] > 0).all(axis=1)):
                for part in layer.parts(i):
                    xy = part[0]
                    x, y, _ = frame.geodetic_to_enu(xy[:, 1], xy[:, 0], 0.)
                    if len(part) == 1 and signplacement.inside((0., 0.), np.column_stack((x, y))):
                        yield node, str(layer.attrs['src_record'][i])


def _open(roof):
    tags = roof.get('tags', {})
    return (tags.get('wall') != 'yes' and (tags.get('building') == 'roof' or tags.get('wall') == 'no')
            and tags.get('building:levels', '1') in ('0', '1'))


def build(reader, nodes, ways, crossings, out, archive):
    candidates = []
    for node, lon, lat, tags in crossings:
        current = nodes.get(node, {}).get('tags', {})
        if current.get('barrier') != 'toll_booth' or not frtollsource.public(current):
            continue
        links = []
        for ident in tags.get('osm_toll_ways', ()):
            road = ways.get(ident, {})
            info = road.get('tags', {})
            if (node in road.get('nodes', ()) and info.get('tunnel') == 'building_passage'
                    and info.get('highway', '').removesuffix('_link') in frtollsource.ROAD_CLASSES
                    and info.get('layer', '0') in ('0', '-1') and frtollsource.public(info)):
                links.append(f"w{ident}@{road['version']}")
        if links:
            candidates.append((node, lon, lat, links))

    canopy = {}
    for node, record in roofs(reader, candidates):
        if not (record.startswith('w') and '@' in record and record[1:].split('@')[0].isdigit()):
            continue
        ident, version = record[1:].split('@', 1)
        roof = ways.get(int(ident), {})
        if not _open(roof):
            continue
        if str(roof.get('version')) != version:
            # Overture can be one or more revisions behind the OSM snapshot.
            # Require both dated records and the exact same member sequence.
            older = archive.get(record, {})
            if not _open(older) or not older.get('nodes') or older['nodes'] != roof.get('nodes'):
                continue
        canopy.setdefault(node, set()).add((record, f"w{ident}@{roof['version']}"))
    with out.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('node', 'roof', 'passage', 'cell_x', 'cell_y', 'current_roof'))
        for node, lon, lat, links in sorted(candidates):
            if len(canopy.get(node, ())) != 1:
                continue
            key = mapcells.cell_of(lat, lon)
            dated, current = min(canopy[node])
            for link in sorted(links):
                writer.writerow((node, dated, link, key.x, key.y, current))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--release', default='2026-11-18.0')
    parser.add_argument('--osm', required=True, type=Path)
    parser.add_argument('--archive', type=Path, help='earlier versions of OSM roof ways with node memberships')
    parser.add_argument('--out', type=Path, default=frtollsource.PASSAGES)
    args = parser.parse_args()
    rows = json.loads(args.osm.read_bytes())['elements']
    nodes = {row['id']: row for row in rows if row['type'] == 'node'}
    ways = {row['id']: row for row in rows if row['type'] == 'way'}
    archived = json.loads(args.archive.read_bytes())['elements'] if args.archive else ()
    archive = {f"w{row['id']}@{row['version']}": row for row in archived if row['type'] == 'way'}
    crossings = json.loads(gzip.decompress(frtollsource.DATA.read_bytes()))['crossings']
    reader = pmtiles.Reader(args.cache, netfetch.Fetcher(offline=True), release=args.release)
    try:
        build(reader, nodes, ways, crossings, args.out, archive)
    finally:
        reader.close()


if __name__ == '__main__':
    main()

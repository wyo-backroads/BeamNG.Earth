#!/usr/bin/env python3
"""Bundle French OSM motorway service polygons and their in-boundary POIs.

Supply the national highway=services/rest_area geometry, public amenity extract,
then any fresher local .osm extracts. Later observations of an ID take priority.
"""
import argparse
import gzip
import json
import math
from pathlib import Path

from build_fr_service_areas import countrybounds, features, frservices, key


def named_ramps(rows, sites):
    """Recover long access links only with one matching posted name ahead."""
    by_name = {}
    for ident, area in sites.items():
        name = key(area['name'])
        if name:
            by_name.setdefault(name, []).append(ident)
    matches = {}
    for row in rows:
        if row.get('osm_site'):
            continue
        lon, lat = row['junction']
        east, north = row['travel']
        candidates = []
        for ident in by_name.get(key(row['name']), ()):
            ring = sites[ident]['ring'][:-1]
            x = (sum(p[0] for p in ring)/len(ring)-lon) * 111195. * math.cos(math.radians(lat))
            y = (sum(p[1] for p in ring)/len(ring)-lat) * 111195.
            distance = math.hypot(x, y)
            if distance < 1400. and x*east + y*north > .8*distance:
                candidates.append(ident)
        if len(candidates) == 1:
            matches[str(row['ramp_id'])] = candidates[0]
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('extracts', type=Path, nargs='+')
    parser.add_argument('--countries', type=Path, required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', type=Path, default=frservices.FACILITIES)
    args = parser.parse_args()
    sites = {}
    features(args.extracts, countrybounds.BandIndex(args.countries), sites)
    approaches = json.loads(frservices.DATA.read_bytes())
    extra = named_ramps(approaches['sites'], sites)
    data = dict(format=1, source=args.source, license=approaches['license'], service_sha256=frservices.version()[1],
                areas=sites, extra_ramps=extra)
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    args.out.write_bytes(gzip.compress(raw, mtime=0))
    print(len(sites), 'areas,', sum(len(a['pois']) for a in sites.values()), 'POIs,', len(extra), 'named accesses')


if __name__ == '__main__':
    main()

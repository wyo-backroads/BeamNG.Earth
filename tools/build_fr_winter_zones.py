"""Build game signposts at unambiguous French winter-equipment zone crossings.

Inputs are the Alpiroute 2026–27 prefectural-order reconciliation CSV, IGN
commune polygons as GeoJSON (optionally .gz), and OSM Overpass road extracts.
Query the desired coverage areas with way[highway~"^(secondary|tertiary)$"][ref]
and `out geom`. Shapely 2 is needed only for the offline build.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

from shapely import LineString, Point, STRtree, get_parts, union_all
from shapely.geometry import shape

from build_fr_winter_passes import _bearing, _drivable, _winter_access, distance, scale


ROOT = Path(__file__).resolve().parents[1]
VERIFIED = {'departement_entier', 'liste_arrete_lue'}
CLASSES = {'secondary': 0, 'tertiary': 1}


def _load_zones(communes, rules):
    with rules.open(encoding='utf-8', newline='') as src:
        status = {row['code_insee']: row['statut'] == 'oui' for row in csv.DictReader(src)
                  if row['verification'] in VERIFIED and row['statut'] in ('oui', 'non')}
    read = gzip.open if communes.suffix == '.gz' else open
    with read(communes, 'rt', encoding='utf-8') as src:
        features = json.load(src)['features']
    regions, active, labels = [], [], []
    for feature in features:
        code = str(feature['properties']['code'])
        if code not in status:
            continue
        geom = shape(feature['geometry'])
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty or geom.geom_type not in ('Polygon', 'MultiPolygon'):
            continue
        regions.append(geom)
        labels.append(status[code])
        if status[code]:
            active.append(geom)
    return STRtree(regions), labels, STRtree(active)


def _point_at(line, station, sx, sy):
    p = line.interpolate(station)
    return p.x/sx, p.y/sy


def _heading(line, station, sense, sx, sy):
    a, b, c = (_point_at(line, station+sense*d, sx, sy) for d in (-14., 0., 14.))
    before, after = _bearing(a, b, sx, sy), _bearing(b, c, sx, sy)
    if abs((after-before+180.) % 360.-180.) > 34.:
        return None
    return round(_bearing(c, a, sx, sy), 1) % 360.


def _crossings(feature, regions, labels, active):
    tags = feature.get('tags', {})
    if (tags.get('highway') not in CLASSES or not _drivable(tags) or not _winter_access(tags) or not tags.get('ref')
            or tags.get('oneway') not in (None, 'no', '0', 'false')
            or any(tags.get(k) not in (None, 'no') for k in ('bridge', 'tunnel'))):
        return
    geom = feature.get('geometry', ())
    if len(geom) < 2 or not all(geom):
        return
    coords = [(p['lon'], p['lat']) for p in geom]
    road = LineString(coords)
    hits = active.query(road, predicate='intersects')
    if not len(hits):
        return
    sx, sy = scale(coords[0][1])
    line = LineString([(x*sx, y*sy) for x, y in coords])

    def status(station):
        candidates = regions.query(Point(_point_at(line, station, sx, sy)), predicate='within')
        values = {labels[i] for i in candidates}
        return next(iter(values)) if len(values) == 1 else None

    boundary = union_all(active.geometries.take(hits)).boundary.intersection(road)
    for p in get_parts(boundary):
        if p.geom_type != 'Point':
            continue
        at = line.project(Point(p.x*sx, p.y*sy))
        if at < 68 or line.length-at < 68:
            continue
        before, before_near, after_near, after = (status(at+d) for d in (-65., -28., 28., 65.))
        if before is None or after is None or before != before_near or after != after_near or before == after:
            continue
        sense = 1 if after else -1
        entry, leave = at+16*sense, at-16*sense
        headings = (_heading(line, entry, sense, sx, sy), _heading(line, leave, -sense, sx, sy))
        if None in headings:
            continue
        pair = [(_point_at(line, station, sx, sy), h, tag)
                for station, h, tag in zip((entry, leave), headings, ('FR:B58', 'FR:B59'))]
        reminder = at+sense*460.
        if (28. <= reminder <= line.length-28. and all(status(at+sense*gap) is True for gap in (100., 220., 340., 460., 480.))
                and (h := _heading(line, reminder, sense, sx, sy)) is not None):
            pair.append((_point_at(line, reminder, sx, sy), h, 'FR:B58,M9z[RAPPEL]'))
        yield CLASSES[tags['highway']], tags['ref'], feature['id'], (p.x, p.y), pair


def build(communes, rules, inputs):
    regions, labels, active = _load_zones(communes, rules)
    roads, snapshots = {}, set()
    for file in inputs:
        read = gzip.open if file.suffix == '.gz' else open
        with read(file, 'rt', encoding='utf-8') as src:
            data = json.load(src)
        if data.get('remark'):
            raise ValueError(f'{file} has an incomplete road extract')
        snapshots.add(str(data.get('osm3s', {}).get('timestamp_osm_base', 'unknown')))
        for road in data['elements']:
            roads.setdefault(road['id'], road)

    entries, selected, reminders = [], [], []
    candidates = (crossing for r in roads.values() for crossing in _crossings(r, regions, labels, active))
    for rank, ref, way, boundary, pair in sorted(candidates):
        sx, sy = scale(boundary[1])
        if any(distance(boundary, other, sx, sy) < (350. if ref == old_ref else 145.)
               for old_ref, other in selected):
            continue
        selected.append((ref, boundary))
        for i, (ll, bearing, tag) in enumerate(pair):
            if i == 2:
                if any(distance(ll, prior, sx, sy) < 4800. for prior in reminders):
                    continue
                reminders.append(ll)
            lon, lat = (round(v*1e7) for v in ll)
            entries.append([f'zone-{way}-{round(boundary[0]*1e5)}-{round(boundary[1]*1e5)}-{i}',
                            lon, lat, {'traffic_sign': tag, 'direction': str(bearing)}, way])
    return {'format': 1, 'osm_snapshots': sorted(snapshots), 'sites': entries,
            'placement': 'Estimated roadside posts at confirmed winter equipment area crossings'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--communes', type=Path, required=True)
    parser.add_argument('--rules', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT / 'server/data/fr_winter_zones.json.gz')
    parser.add_argument('roads', type=Path, nargs='+')
    args = parser.parse_args()
    data = build(args.communes, args.rules, args.roads)
    if not data['sites']:
        raise ValueError('no verified zone crossings in these extracts')
    args.out.write_bytes(gzip.compress(json.dumps(data, sort_keys=True, separators=(',', ':')).encode(), mtime=0))
    print(f"{len(data['sites'])} winter equipment entry, exit and reminder signs")


if __name__ == '__main__':
    main()

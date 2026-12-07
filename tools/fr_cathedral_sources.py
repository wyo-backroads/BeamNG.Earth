"""Read French cathedral footprints and map evidence for an offline data build.

Only mapped building polygons are accepted. A historic monument can encompass
several buildings, so heritage metadata is joined by an explicit identifier.
"""

import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unicodedata
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))
from frchurchera import STYLE_KEYS, era_from


OVERPASS = 'https://overpass.openstreetmap.fr/api/interpreter'
USER_AGENT = 'BeamNG.Earth French cathedral data builder/1.0'
HERITAGE_NOTICE = 'https://pop.culture.gouv.fr/notice/merimee/'
HERITAGE_REF = re.compile(r'\bPA[0-9]{8}\b', re.I)
WIKIDATA_ID = re.compile(r'Q[1-9][0-9]*')
MIN_AREA_M2 = 240.0           # below the cathedral renderer's minimum footprint size
DEGREE_M = 111195.0
WORSHIP = {'basilica', 'cathedral', 'chapel', 'church', 'religious', 'yes'}
TITLE = r'^(con?[- ]?cath[ée]drale|cath[ée]drale|basilique[- ]cath[ée]drale|ancienne cath[ée]drale)($|[- ])'
ANNEX_NAMES = ('archeveche', 'ancien archeveche', 'cloitre', 'ancien cloitre', 'palais episcopal',
               'presbytere', 'sacristie', 'salle capitulaire')
HEIGHT = re.compile(r'([0-9]+(?:[.,][0-9]+)?)\s*(m|meters?|metres?|ft|feet)?', re.I)
TOWER_PARTS = {'bell_tower', 'spire', 'steeple', 'tower'}


def _query(date=None, parts=False):
    if date is not None and re.fullmatch(r'20[0-9]{2}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z', date) is None:
        raise ValueError('Overpass date must be a UTC timestamp, e.g. 2026-12-06T00:00:00Z')
    query = '[out:json][timeout:80]' + (f'[date:"{date}"]' if date else '') + ';'
    # The exact OSM tag has a bounded national query. Name evidence is also
    # accepted when consuming a local Overpass or OSM API extract.
    query += (
        'area["ISO3166-1"="FR"]["admin_level"="2"]->.fr;'
        'wr["building"="cathedral"](area.fr)->.cathedrals;'
        '.cathedrals out geom;'
    )
    if parts:
        query += (
            '(wr["building:part"~"^(bell_tower|spire|steeple|tower)$"]["height"](around.cathedrals:40);'
            'wr["building:part"]["roof:shape"="pyramidal"]["height"]["min_height"](around.cathedrals:40);'
            ');out geom;'
        )
    return query


def _decode(raw):
    if raw.startswith(b'\x1f\x8b'):
        raw = gzip.decompress(raw)
    data = json.loads(raw)
    if isinstance(data, dict) and data.get('remark'):
        raise ValueError(f'Incomplete Overpass response: {data["remark"]}')
    return data


def _point(row):
    lon, lat = row.get('lon'), row.get('lat')
    if not isinstance(lon, (float, int)) or not isinstance(lat, (float, int)):
        return None
    return (float(lon), float(lat)) if -180 <= lon <= 180 and -90 <= lat <= 90 else None


def _path(row, nodes):
    if 'geometry' in row:
        path = [_point(point) if isinstance(point, dict) else None for point in row['geometry'] or ()]
    else:
        path = [nodes.get(ref) for ref in row.get('nodes', ())]
    return tuple(path) if len(path) >= 2 and all(point is not None for point in path) else None


def _area_centroid(ring):
    """Signed area and centroid in degrees, calculated about a nearby origin."""
    x0, y0 = ring[0]
    twice_area = cx = cy = 0.0
    for (x, y), (u, v) in zip(ring, ring[1:]):
        x, y, u, v = x - x0, y - y0, u - x0, v - y0
        cross = x * v - u * y
        twice_area += cross
        cx += (x + u) * cross
        cy += (y + v) * cross
    if twice_area == 0:
        return 0, ring[0]
    return twice_area * 0.5, (x0 + cx / (3 * twice_area), y0 + cy / (3 * twice_area))


def _inside(point, ring):
    x, y = point
    visible = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        if min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
            if abs((x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)) < 1e-15:
                return True
        if (y1 > y) != (y2 > y) and x < x1 + (x2 - x1) * (y - y1) / (y2 - y1):
            visible = not visible
    return visible


def _contains(point, polygon):
    return _inside(point, polygon[0]) and not any(_inside(point, hole) for hole in polygon[1:])


def _stitch(segments):
    """Close all parts in the same role. Reject gaps and ambiguous branches."""
    remaining = list(segments)
    rings = []
    while remaining:
        ring = remaining.pop(0)
        while ring[-1] != ring[0]:
            matches = [i for i, edge in enumerate(remaining) if ring[-1] in (edge[0], edge[-1])]
            if len(matches) != 1:
                return None
            edge = remaining.pop(matches[0])
            ring += (edge if ring[-1] == edge[0] else edge[::-1])[1:]
        if len(set(ring)) < 3 or _area_centroid(ring)[0] == 0:
            return None
        rings.append(ring)
    return rings


def _outline(row, nodes, ways):
    if row['type'] == 'way':
        ring = _path(row, nodes)
        if not ring or ring[0] != ring[-1] or len(set(ring)) < 3:
            return [], []
        return [[ring]], []
    tags = row.get('tags', {})
    role = 'outline' if tags.get('type') == 'building' else 'outer'
    outer, inner = [], []
    for member in row.get('members', ()):
        if member.get('role', '') not in (role, 'inner', ''):
            continue
        if member.get('type') != 'way':
            return [], []
        path = _path(member, nodes) or _path(ways.get(member['ref'], {}), nodes)
        if not path:
            return [], []
        if member.get('role') == 'inner':
            inner.append(path)
        else:
            outer.append((member['ref'], path))
    rings, holes = _stitch(path for _, path in outer), _stitch(inner)
    if not rings or holes is None:
        return [], []
    polygons = [[ring] for ring in rings]
    for hole in holes:
        containers = [polygon for polygon in polygons if _inside(hole[0], polygon[0])]
        if len(containers) != 1:
            return [], []
        containers[0].append(hole)
    # An entire outer way can be an alternate Overture attribution for this outline.
    # A segmented edge or one island of a multi-outline relation is not equivalent.
    aliases = [f'w{outer[0][0]}'] if len(outer) == len(polygons) == 1 else []
    return polygons, aliases


def _height(value):
    match = HEIGHT.fullmatch(str(value).strip())
    if match:
        height = float(match[1].replace(',', '.'))
        if match[2] and match[2].lower() in ('feet', 'ft'):
            height *= 0.3048
        if 3 <= height <= 200:
            return round(height, 2)
    return None


def _normalized_name(value):
    text = unicodedata.normalize('NFKD', value.casefold())
    return ' '.join(re.findall(r'[a-z0-9]+', ''.join(c for c in text if not unicodedata.combining(c))))


def _catalogue_rows(path):
    if path.suffix == '.zip':
        with ZipFile(path) as bundle:
            items = [name for name in bundle.namelist() if name.lower().endswith('.csv')]
            if len(items) != 1:
                raise ValueError(f'{path} must contain one Mérimée CSV')
            with bundle.open(items[0]) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as source:
                yield from _csv(source)
    else:
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt', encoding='utf-8-sig', newline='') as source:
            yield from _csv(source)


def _csv(source):
    delimiter = '|' if 'Reference|' in source.readline() else ','
    source.seek(0)
    records = csv.DictReader(source, delimiter=delimiter)
    columns = set(records.fieldnames or ())
    if not ({'Reference', 'Denomination_de_l_edifice'} <= columns or {'Mérimée ID', 'Type'} <= columns):
        raise ValueError('Expected official Mérimée or French Landmarks catalogue columns')
    yield from records


def _heritage(path):
    records = set()
    if path is not None:
        for row in _catalogue_rows(Path(path)):
            ref = row.get('Reference') or row.get('Mérimée ID') or ''
            kind = row.get('Denomination_de_l_edifice') or row.get('Type') or ''
            if HERITAGE_REF.fullmatch(ref) and 'cathedrale' in {
                _normalized_name(value) for value in kind.split(';')
            }:
                records.add(ref.upper())
    return records


def _role(tags, confirmed_ref):
    building = tags.get('building', '')
    if (tags.get('building:part') not in (None, '', 'no') or tags.get('ruins') == 'yes'
            or tags.get('religion') not in (None, '', 'christian')):
        return False
    name = tags.get('name', '')
    if building == 'cathedral':
        label = _normalized_name(name)
        if any(label == prefix or label.startswith(prefix + ' ') for prefix in ANNEX_NAMES):
            return False
        if re.match(TITLE, name, re.I) or confirmed_ref or not name:
            return True
        if label.startswith(('abbaye ', 'basilique ', 'collegiale ')):
            # These titles can include a cathedral, or designate a different site.
            # A basilica can keep its map identity when a named object backs it.
            return label.startswith('basilique ') and bool(WIKIDATA_ID.fullmatch(tags.get('wikidata', '')))
        return True
    return building in WORSHIP and re.match(TITLE, name, re.I) is not None


def _candidate(row, nodes, ways, heritage):
    tags = row.get('tags', {})
    refs = set(HERITAGE_REF.findall(tags.get('ref:mhs', '').upper()))
    confirmed = refs & heritage
    if not _role(tags, len(confirmed) == 1):
        return None
    polygons, aliases = _outline(row, nodes, ways)
    if not polygons:
        return None
    area, (lon, lat) = max((abs(a), centre) for a, centre in (_area_centroid(poly[0]) for poly in polygons))
    if area * DEGREE_M ** 2 * math.cos(math.radians(lat)) < MIN_AREA_M2:
        return None
    osm_type = row['type']
    ident = osm_type[0] + str(row['id'])
    usable_refs = confirmed if heritage else refs
    ref = next(iter(usable_refs)) if len(usable_refs) == 1 else None
    wikidata = tags.get('wikidata', '')
    sources = [f'https://www.openstreetmap.org/{osm_type}/{row["id"]}']
    if ref:
        sources.append(HERITAGE_NOTICE + ref)
    return dict(
        id=ident, name=tags.get('name', '').strip(), polygons=polygons,
        style=era_from({key: tags[key] for key in STYLE_KEYS if key in tags}),
        height_m=_height(tags.get('height')), heritage_ref=ref,
        wikidata=wikidata if WIKIDATA_ID.fullmatch(wikidata) else None,
        osm_ids=[ident, *aliases], source_urls=sources, center=[round(lat, 7), round(lon, 7)],
    )


def _separate_anonymous(candidates):
    """Keep unnamed cathedral outlines unless they are likely pieces of a named one."""
    named_centres = [row['center'] for row in candidates if row['name'] or row['wikidata'] or row['heritage_ref']]
    for row in candidates:
        if not (row['name'] or row['wikidata'] or row['heritage_ref']):
            lat, lon = row['center']
            scale = math.cos(math.radians(lat))
            if any(DEGREE_M * math.hypot(lat - other_lat, (lon - other_lon) * scale) < 55.
                   for other_lat, other_lon in named_centres):
                continue
        yield row


def _part_heights(candidates, elements, nodes, ways):
    for row in elements:
        tags = row.get('tags', {})
        part = tags.get('building:part')
        height = _height(tags.get('height'))
        if row['type'] not in ('way', 'relation') or part in (None, '', 'no') or height is None:
            continue
        if part not in TOWER_PARTS and (
                tags.get('roof:shape') != 'pyramidal' or (_height(tags.get('min_height')) or 0) < 18):
            continue
        polygons, _ = _outline(row, nodes, ways)
        # Most candidate/part pairs are remote. A cheap bounding test avoids scanning bodies.
        for outline, *_ in polygons:
            _, centre = _area_centroid(outline)
            for candidate in candidates:
                lat, lon = candidate['center']
                if abs(centre[0] - lon) > 0.005 or abs(centre[1] - lat) > 0.005:
                    continue
                if any(_contains(centre, polygon) and sum(_contains(point, polygon) for point in outline[:-1])
                       >= 0.85 * (len(outline) - 1) for polygon in candidate['polygons']):
                    candidate.setdefault('part_heights_m', set()).add(height)
                    candidate['source_urls'].append(f'https://www.openstreetmap.org/{row["type"]}/{row["id"]}')
    for candidate in candidates:
        if 'part_heights_m' in candidate:
            candidate['part_heights_m'] = sorted(candidate['part_heights_m'])
            candidate['source_urls'] = list(dict.fromkeys(candidate['source_urls']))


def _candidates(data, heritage_path=None):
    if isinstance(data, list):
        return data
    if 'candidates' in data:
        return data['candidates']
    elements = data.get('elements')
    if not isinstance(elements, list):
        raise ValueError('Expected a canonical cathedral list or a complete Overpass/OSM API response')
    nodes = {row['id']: _point(row) for row in elements if row.get('type') == 'node'}
    ways = {row['id']: row for row in elements if row.get('type') == 'way'}
    heritage = _heritage(heritage_path)
    rows = [_candidate(row, nodes, ways, heritage) for row in elements if row.get('type') in ('way', 'relation')]
    aliases = {ident for row in rows if row for ident in row['osm_ids'][1:]}
    rows = [row for row in rows if row and row['id'] not in aliases]
    rows = list(_separate_anonymous(rows))
    _part_heights(rows, elements, nodes, ways)
    return sorted(rows, key=lambda row: row['id'])


def read_candidates(overpass_path, heritage_path=None):
    """Replay canonical records or parse raw JSON exported with geometry (gzip optional)."""
    return _candidates(_decode(Path(overpass_path).read_bytes()), heritage_path)


def _download(endpoint, date, parts):
    if urlsplit(endpoint).scheme != 'https':
        raise ValueError('The Overpass endpoint must use HTTPS')
    url = endpoint + '?' + urlencode({'data': _query(date, parts)})
    with urlopen(Request(url, headers={'User-Agent': USER_AGENT}), timeout=95) as source:
        return _decode(source.read())


def _verify_national(candidates):
    if len(candidates) < 70 or not any('w72680580' in row['osm_ids'] for row in candidates):
        raise ValueError(f'Expected a national Overpass response including Bayonne, got {len(candidates)} footprints')


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
    if path.suffix == '.gz':
        raw = gzip.compress(raw, mtime=0)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'{path.name}.', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(raw)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Canonical JSON or JSON.GZ accepted by the cathedral builder')
    parser.add_argument('--source', type=Path, help='Replay a saved raw Overpass response instead of fetching')
    parser.add_argument('--raw-output', type=Path, help='Preserve the raw response as JSON or JSON.GZ')
    parser.add_argument('--heritage', type=Path, help='Optional Mérimée CSV, CSV.GZ, or project catalogue ZIP')
    parser.add_argument('--endpoint', default=OVERPASS)
    parser.add_argument('--date', help='Retain the historical OSM timestamp when Overpass supports it')
    parser.add_argument('--parts', action='store_true', help='Also request tagged tower parts near the outlines')
    args = parser.parse_args()
    if args.source:
        data = _decode(args.source.read_bytes())
    else:
        data = _download(args.endpoint, args.date, args.parts)
    candidates = _candidates(data, args.heritage)
    if not args.source:
        _verify_national(candidates)
    if args.raw_output:
        _write(args.raw_output, data)
    stamp = data.get('osm3s', {}).get('timestamp_osm_base') if isinstance(data, dict) else None
    _write(args.output, {'osm_timestamp': stamp, 'candidates': candidates})
    print(f'Wrote {len(candidates)} cathedral outlines to {args.output}')


if __name__ == '__main__':
    main()

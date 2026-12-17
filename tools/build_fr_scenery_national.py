"""Build French scenic signs from pinned signed-road and OSM roadside extracts.

The ways/nodes pickles are trusted outputs of tools/build_sign_tags.py's
national passes. Feature JSON contains [id, lon, lat, tags] node rows and
[id, [node IDs], tags] way rows from the same PBF. Supply OSM XML extracts for
named waterways and escape branches whose remote nodes are absent from the
signed-road graph. Runtime placement still checks each approach and verge.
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
from collections import Counter, defaultdict
from datetime import date
import gzip
import hashlib
import json
import math
from pathlib import Path
import pickle
import re
from xml.etree import ElementTree as XML

import numpy as np

from build_fr_distanceboards import SERVER, chains, metres
from build_fr_next_service import _roads
import countrybounds
import exitsigns
import signplacement


BOARD = re.compile(r'(?:^|[;,])\s*(?:FR:)?(A24|H1[0-4]|H3[023])(?:\[([^\]]+)\])?(?=\s*(?:$|[;,]))', re.I)
COMPASS = {name: i*45. for i, name in enumerate(('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'))}
LOOK_M = 40.
SAMPLE_M = 20.
LEADS = (110., 90., 130., 75.)
RIVER_LEADS = (260., 190., 145., 110.)


def osm(kind, ident, tags=None):
    source = {'url': f'https://www.openstreetmap.org/{kind}/{ident}', 'feature': f'{kind[0]}{ident}'}
    if tags:
        source['tags'] = tags
    return source


def station(road, at, half=SAMPLE_M):
    arc, coords = road['arc'], road['coords']
    if not road['ground'] or at < half or arc[-1]-at < half:
        return None
    points = np.column_stack([np.interp([at-half, at, at+half], arc, values) for values in coords.T])
    direction = (points[-1]-points[0])*[math.cos(math.radians(points[1, 1])), 1.]
    norm = np.linalg.norm(direction)
    return (points, direction/norm) if norm > 0. else None


def record(ident, kind, carrier, fit, sources, *, name='', detail='', feature=None):
    points, travel = fit
    site = dict(id=ident, kind=kind, point=points[1].round(7).tolist(), travel=travel.round(6).tolist(),
                road_ids=[carrier['id']], route=carrier['route'][1], approach=points.round(7).tolist(),
                source=[*sources, osm('way', carrier['id'])])
    if name:
        site['name'] = name
    if detail:
        site['detail'] = detail
    if feature is not None:
        site['feature_point'] = np.asarray(feature).round(7).tolist()
    return site


def scenic_detail(name):
    label = name.casefold()
    for match, detail in (
        (('château', 'chateau', 'forteresse'), 'chateau'),
        (('vignoble', 'viticole'), 'vineyard'),
        (('canal',), 'canal'),
        (('col de', 'montagne', 'massif', 'pic de'), 'mountain'),
    ):
        if any(term in label for term in match):
            return detail
    return ''


def sign_bearing(tags):
    for key in ('direction', 'traffic_sign:direction'):
        value = str(tags.get(key, '')).strip().upper()
        if not value:
            continue
        if value in COMPASS:
            bearing = COMPASS[value]
        else:
            try:
                bearing = float(value.removesuffix('°'))
            except ValueError:
                return False, None
        if not 0. <= bearing <= 360.:
            return False, None
        angle = math.radians(bearing)
        return True, np.array([math.sin(angle), math.cos(angle)])
    return True, None


def mapped_signs(nodes):
    for ident, lon, lat, tags in nodes:
        found = BOARD.search(tags.get('traffic_sign', ''))
        if found is None:
            continue
        valid, direction = sign_bearing(tags)
        if not valid:
            continue
        code, inscription = found[1].upper(), found[2]
        if code == 'A24':
            kind, name = 'crosswind', ''
            if re.search(r'vent\s+latéral', tags['traffic_sign'], re.I):
                name = 'Vent latéral'
        else:
            kind = 'tourist'
            name = ' '.join((tags.get('inscription') or inscription or tags.get('name') or '').split())
            if not any(c.isalpha() for c in name) or len(name) > 90:
                continue
        yield int(ident), np.array([lon, lat]), direction, kind, name, tags


def nearest_station(road, q):
    scale = np.array([111320.*math.cos(math.radians(q[1])), 111132.])
    xy = (road['coords']-q)*scale
    a, d = xy[:-1], np.diff(xy, axis=0)
    t = np.clip(-np.sum(a*d, axis=1)/np.maximum(np.sum(d*d, axis=1), 1e-6), 0., 1.)
    foot = a+t[:, None]*d
    k = int(np.argmin(np.sum(foot*foot, axis=1)))
    return float(road['arc'][k]+t[k]*(road['arc'][k+1]-road['arc'][k])), float(np.linalg.norm(foot[k]))


def signs_on_roads(ways, nodes):
    rows = list(mapped_signs(nodes))
    if not rows:
        return
    loc = np.asarray([r[1] for r in rows])
    margin = np.column_stack((LOOK_M/(111320.*np.cos(np.radians(loc[:, 1]))),
                              np.full(len(rows), LOOK_M/111132.)))
    picks = defaultdict(list)
    for road in ways:
        if not road['ground']:
            continue
        lo, hi = road['coords'].min(axis=0), road['coords'].max(axis=0)
        near = np.flatnonzero(np.all((loc+margin >= lo) & (loc-margin <= hi), axis=1))
        for index in near:
            _, q, bearing, *_ = rows[index]
            along, distance = nearest_station(road, q)
            fit = station(road, along)
            if fit is None or distance > LOOK_M:
                continue
            points, travel = fit
            if bearing is not None and travel @ bearing < .90:
                continue
            delta = (q-points[1])*[111320.*math.cos(math.radians(q[1])), 111132.]
            right = float(delta @ [travel[1], -travel[0]])
            if 1.5 <= right <= LOOK_M:
                picks[index].append((distance, road['id'], road, fit))
    for ix, (_, q, _, kind, name, tags) in enumerate(rows):
        if not picks[ix]:
            continue
        distance, _, road, fit = min(picks[ix], key=lambda x: x[:2])
        # Multiple ribbons within the positional uncertainty could be a
        # parallel local road or a signed lane on the other carriageway.
        if any(other != road['id'] and alt-distance <= 5. for alt, other, _, _ in picks[ix]):
            continue
        ident = rows[ix][0]
        yield record(f'{kind}-n{ident}', kind, road, fit, [osm('node', ident, {'traffic_sign': tags['traffic_sign']})],
                     name=name, detail=scenic_detail(name), feature=q)


def find_escapes(roads, members, known):
    starts = defaultdict(list)
    for ident, ids, tags in members:
        if tags.get('highway') != 'escape' or len(ids) < 2:
            continue
        direction = exitsigns._direction(tags)
        options = (ids[::-1],) if direction < 0 else (ids,) if direction > 0 else (ids, ids[::-1])
        for path in options:
            starts[int(path[0])].append((int(ident), path[1:]))
    matches = defaultdict(list)
    for road in roads:
        if not road['ground']:
            continue
        for index, node in enumerate(road['nodes']):
            if int(node) not in starts or road['arc'][index] < 75.:
                continue
            split = road['coords'][index]
            tangent = station(road, road['arc'][index]-4., half=3.)
            if tangent is None and index == len(road['nodes'])-1:
                tangent = station(road, road['arc'][index]-7., half=5.)
            if tangent is None:
                continue
            travel = tangent[1]
            for ident, branch in starts[int(node)]:
                side = None
                for nxt in branch:
                    if nxt not in known:
                        break
                    delta = (known[nxt]-split)*[111320.*math.cos(math.radians(split[1])), 111132.]
                    lateral, forward = float(delta @ [travel[1], -travel[0]]), float(delta @ travel)
                    if np.linalg.norm(delta) > 90. or forward < -2.:
                        break
                    if abs(lateral) >= .8 and forward >= 1.:
                        side = 'right' if lateral > 0. else 'left'
                        break
                if side is None:
                    continue
                fit = next((fit for lead in LEADS if (fit := station(road, road['arc'][index]-lead)) is not None), None)
                if fit is not None:
                    row = record(f'escape-w{ident}', 'escape_ramp', road, fit,
                                 [osm('way', ident, {'highway': 'escape'}), osm('node', int(node))],
                                 name='Voie de détresse', detail=side, feature=split)
                    row['feature_road_id'] = ident
                    matches[ident].append(row)
    for alternatives in matches.values():
        if len(alternatives) == 1:
            yield alternatives[0]


def bridge_kind(tags):
    name = ' '.join(tags.get('name', '').split())
    if not name or len(name) > 90 or tags.get('bridge') in ('', None, 'no', '0', 'false'):
        return None
    if re.search(r'\bviadu[ck][t]?', name, re.I) or tags.get('bridge') == 'viaduct' and re.match(r'^(pont|passage)\b', name, re.I):
        return name
    return None


def advance_fit(chain, cumulative, begin, leads=LEADS):
    for lead in leads:
        position = begin-lead
        if position < SAMPLE_M:
            continue
        i = int(np.searchsorted(cumulative, position, side='right'))-1
        if (fit := station(chain[i], position-cumulative[i])) is not None:
            return chain[i], fit
    return None


def bridge_sites(roads, tags_by_id):
    for chain in chains(roads):
        offsets = np.r_[0., np.cumsum([r['arc'][-1] for r in chain])]
        previous = None
        for idx, road in enumerate(chain):
            tags = tags_by_id[road['id']]
            name = bridge_kind(tags)
            if name is not None and previous != name.casefold() and (match := advance_fit(chain, offsets, offsets[idx])):
                carrier, fit = match
                yield record(f'viaduct-w{road["id"]}', 'viaduct', carrier, fit,
                             [osm('way', road['id'], {'bridge': tags['bridge'], 'name': name})],
                             name=name, feature=road['coords'][0])
            previous = name.casefold() if name is not None else None


def extra_geometry(paths, needed):
    coords, rivers, sources = {}, {}, []
    for path in sorted(paths, key=lambda p: p.name):
        content = path.read_bytes()
        root = XML.fromstring(content)
        points = {int(n.get('id')): np.array([float(n.get('lon')), float(n.get('lat'))])
                  for n in root.findall('node') if n.get('lon') is not None}
        coords.update((key, xy) for key, xy in points.items() if key in needed)
        source = dict(file=path.name, sha256=hashlib.sha256(content).hexdigest())
        bounds = root.find('bounds')
        if bounds is not None:
            box = ','.join(bounds.get(k) for k in ('minlon', 'minlat', 'maxlon', 'maxlat'))
            source['url'] = f'https://api.openstreetmap.org/api/0.6/map?bbox={box}'
        elif points.keys() & needed:
            ids = ','.join(str(i) for i in sorted(points.keys() & needed))
            source['url'] = f'https://api.openstreetmap.org/api/0.6/nodes?nodes={ids}'
        sources.append(source)
        for element in root.findall('way'):
            tags = {t.get('k'): t.get('v') for t in element.findall('tag')}
            if tags.get('waterway') != 'river' or not tags.get('name'):
                continue
            ids = [int(n.get('ref')) for n in element.findall('nd')]
            if len(ids) >= 2 and all(i in points for i in ids):
                rivers[int(element.get('id'))] = (tags['name'], np.asarray([points[i] for i in ids]))
    return coords, rivers, sources


def river_crossing(road, water):
    u, v = road[:-1], water[:-1]
    d, e = np.diff(road, axis=0), np.diff(water, axis=0)
    cross = signplacement.cross
    den = cross(d[:, None], e)
    move = v[None]-u[:, None]
    valid = abs(den) > 1e-14
    divisor = np.where(valid, den, 1.)
    t = cross(move, e)/divisor
    s = cross(move, d[:, None])/divisor
    hits = np.argwhere(valid & (0. <= t) & (t <= 1.) & (0. <= s) & (s <= 1.))
    return None if not len(hits) else u[hits[0,0]]+d[hits[0,0]]*t[tuple(hits[0])]


def river_sites(roads, tags_by_id, rivers):
    if not rivers:
        return
    water = [(wid, name, xy) for wid, (name, xy) in sorted(rivers.items())]
    low, high = (np.asarray([ring.min(axis=0) for _, _, ring in water]),
                 np.asarray([ring.max(axis=0) for _, _, ring in water]))
    for chain in chains(roads):
        offsets = np.r_[0., np.cumsum([r['arc'][-1] for r in chain])]
        for idx, road in enumerate(chain):
            raw = tags_by_id[road['id']].get('bridge')
            if raw in ('', None, 'no', '0', 'false'):
                continue
            coords = road['coords']
            lo, hi = coords.min(axis=0), coords.max(axis=0)
            intersects = np.all((hi >= low) & (lo <= high), axis=1)
            for candidate in np.flatnonzero(intersects):
                wid, name, river = water[candidate]
                q = river_crossing(coords, river)
                if q is None or not (match := advance_fit(chain, offsets, offsets[idx], RIVER_LEADS)):
                    continue
                carrier, fit = match
                yield record(f'river-w{wid}-w{road["id"]}', 'river', carrier, fit,
                             [osm('way', wid, {'waterway': 'river', 'name': name}),
                              osm('way', road['id'], {'bridge': raw})], name=name, feature=q)


def keep_sites(groups, reviewed, bounds):
    kept = defaultdict(list)
    events = set()
    for site in reviewed:
        kept[site['kind']].append(site)
        events.update(site_events(site))
    for group in groups:
        for site in sorted(group, key=lambda r: r['id']):
            lon, lat = site['point']
            if bounds.at(lat, lon) != 'FR':
                continue
            identity = site_events(site)
            if identity & events:
                continue
            # Preserve reviewed scenery and prefer an explicitly mapped sign
            # over another generated face in the same driving direction.
            if any(metres(np.asarray(row['point']), np.asarray(site['point'])) < 320.
                   and np.dot(row['travel'], site['travel']) > .75 for row in kept[site['kind']]):
                continue
            kept[site['kind']].append(site)
            events.update(identity)
            yield site


def site_events(site):
    kind = site['kind']
    if kind == 'escape_ramp' and site.get('feature_road_id') is not None:
        return {(kind, int(site['feature_road_id']))}
    if kind in ('tourist', 'crosswind'):
        return {(kind, source['url']) for source in site['source']
                if source['url'].startswith('https://www.openstreetmap.org/node/')}
    return set()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ways', type=Path, required=True)
    p.add_argument('--nodes', type=Path, required=True)
    p.add_argument('--sign-nodes', type=Path, required=True)
    p.add_argument('--scenery-ways', type=Path, required=True)
    p.add_argument('--osm-geometry', type=Path, action='append', default=[])
    p.add_argument('--country-bands', type=Path, required=True)
    p.add_argument('--snapshot', type=date.fromisoformat, required=True)
    p.add_argument('--out', type=Path, default=SERVER/'data'/'fr_scenery_national.json.gz')
    args = p.parse_args()
    with args.ways.open('rb') as stream:
        main_roads, *_ = pickle.load(stream)
    with args.nodes.open('rb') as stream:
        locations = pickle.load(stream)
    sign_nodes = json.loads(args.sign_nodes.read_bytes())
    way_features = json.loads(args.scenery_ways.read_bytes())
    ids, lon, lat = locations
    extra_nodes = {int(n) for _, member, tags in way_features if tags.get('highway') == 'escape' for n in member}
    coords, water, geometry_sources = extra_geometry(args.osm_geometry, extra_nodes)
    selected = np.flatnonzero(np.isin(ids, list(extra_nodes)))
    coords.update({int(ids[i]): np.array([lon[i], lat[i]]) for i in selected})
    roads = _roads(main_roads, locations)
    tags = {int(ident): props for ident, _, props in main_roads}
    reviewed = json.loads((SERVER/'data'/'fr_scenery_sites.json').read_bytes())['sites']
    sources = [signs_on_roads(roads, sign_nodes), find_escapes(roads, way_features, coords),
               bridge_sites(roads, tags), river_sites(roads, tags, water)]
    found = list(keep_sites(sources, reviewed, countrybounds.BandIndex(args.country_bands)))
    snapshot = args.snapshot.strftime('%y%m%d')
    dataset = dict(format=1, license='ODbL-1.0', snapshot=args.snapshot.isoformat(),
                   source_url=f'https://download.geofabrik.de/europe/france/france-{snapshot}.osm.pbf',
                   geometry_sources=geometry_sources,
                   sites=sorted(found, key=lambda r: r['id']))
    data = (json.dumps(dataset, ensure_ascii=False, separators=(',', ':'))+'\n').encode()
    with args.out.open('wb') as file:
        with gzip.GzipFile(filename='', mode='wb', fileobj=file, mtime=0) as compressed:
            compressed.write(data)
    print(dict(Counter(r['kind'] for r in found)), args.out.stat().st_size, 'compressed bytes')


if __name__ == '__main__':
    main()

"""Summarise audit_fr_gardens.py captures. Optional dev dependencies shapely 2 and Pillow."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely as sh
from shapely.geometry import LineString, Polygon, Point
from scipy.spatial import cKDTree

import block_profile
from audit_fr_gardens import (INNER, TYPES, boundary, frame_keys, inside, kind, panel_line, roster)

INTERIOR = sh.box(*INNER)
VIEWS = ('V4', 'Mapped only', 'V4.2')


def put(folder, filename, rows):
    rows = list(rows)
    if not rows:
        return
    with (folder / filename).open('w', encoding='utf-8', newline='') as file:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        tab = csv.DictWriter(file, fieldnames=fields)
        tab.writeheader()
        for row in rows:
            tab.writerow({k: round(v, 3) if isinstance(v, (np.floating, float)) else v for k, v in row.items()})


def load(root, label, site):
    with gzip.open(root / label / (site+'.json.gz')) as f:
        result = json.load(f)
    with gzip.open(root / label / (site+'.stone.gz')) as f:
        result['data']['panels'].extend(json.load(f))
    return result


def lines(feature):
    geometry = LineString(feature['xy']).intersection(INTERIOR)
    return [l for l in sh.get_parts(geometry) if l.geom_type == 'LineString' and l.length > .01]


def poly(xy):
    return Polygon(xy).buffer(0)


def many(gs):
    return sh.union_all(list(gs))


def points(gs):
    return np.asarray(list(gs), float).reshape(-1, 2)


def segment_cloud(pairs, step=.4):
    """Arc-length-weighted samples for alignment and overlap. At most 40 cm per sample."""
    coords, units, weight, index = [], [], [], []
    for i, (a, b) in enumerate(pairs):
        v = np.asarray(b)-a
        d = np.linalg.norm(v)
        if d < .01:
            continue
        n = int(np.ceil(d / step))
        coords.extend(a + v * ((np.arange(n)+.5)/n)[:, None])
        units.extend([v / d]*n)
        weight.extend([d/n]*n)
        index.extend([i]*n)
    return points(coords), points(units), np.asarray(weight), np.asarray(index, int)


def align(xy, uv, target, limit):
    """Target is oriented linework. The tangent must agree within 20 degrees."""
    matched = np.full(len(xy), -1, int)
    if not len(target) or not len(xy):
        return matched
    pairs = np.array(target)
    a, b = pairs[:, 0], pairs[:, 1]
    length = np.linalg.norm(b-a, axis=1)
    v = (b-a)/np.maximum(length[:, None], 1.e-6)
    q, _, _, link = segment_cloud(target)
    hits = cKDTree(xy).sparse_distance_matrix(cKDTree(q), limit+.22, output_type='coo_matrix')
    if not hits.nnz:
        return matched
    i, j = hits.row, link[hits.col]
    lane = (uv[i]*v[j]).sum(1)
    delta = xy[i]-a[j]
    u = (delta*v[j]).sum(1)
    dist = np.linalg.norm(delta-u[:, None]*v[j], axis=1)
    valid = (abs(lane) >= .94) & (u >= -.015) & (u <= length[j]+.015) & (dist <= limit)
    order = np.flatnonzero(valid)[np.argsort(-dist[valid], kind='stable')]
    matched[i[order]] = j[order]
    return matched


def boundary_detail(src, clipped, panels):
    spans = [(o, a, b) for o, l in clipped for a, b in zip(list(l.coords), list(l.coords)[1:])]
    xy, uv, weight, edge = segment_cloud([(a, b) for _, a, b in spans])
    retained = [p for p in panels if p['group'] == 'mapped']
    adds = [p for p in panels if p['group'] != 'mapped']
    # Follow the source class through its rendering. A low masonry fence panel can still represent a fence.
    owners = align(xy, uv, [panel_line(p) for p in retained], .75)
    ids = np.asarray([s[0]['fid'] for s in spans])[edge]
    tags = np.asarray([s[0]['kind'] for s in spans])[edge]
    found = owners >= 0
    # Both revisions score strictly by geometry. V4 Forest rows do not preserve source identifiers.
    result, byid = [], {}
    for k in TYPES:
        ix = tags == k
        heights = []
        for i in np.flatnonzero(found & ix):
            o = spans[edge[i]][0]
            h = block_profile.metres(o['tags'].get('height'))
            if h is not None:
                heights.append(abs(h-retained[owners[i]]['height']))
        result.append(dict(kind=k, source_m=weight[ix].sum(), represented_m=weight[found & ix].sum(),
                           sampled_height_MAE_m=np.mean(heights) if heights else None, height_samples=len(heights)))
    for fid in set(ids):
        byid[fid] = float(weight[(ids == fid) & found].sum())
    pxy, puv, pw, _ = segment_cloud([panel_line(p) for p in adds])
    in_box = np.array([inside(x) for x in pxy], bool)
    dup = align(pxy, puv, [(a, b) for _, a, b in spans], 1.5) >= 0
    return result, byid, dict(inferred_m=pw[in_box].sum(), parallel_duplicate_risk_m=pw[in_box & dup].sum())


def envelope(p):
    a, b = panel_line(p)
    if p['style'] == 'hedge':
        return Point((a+b)/2).buffer(p['width']/2)
    offset = np.array([-(b-a)[1], (b-a)[0]]) / max(np.linalg.norm(b-a), .01)
    v, w = [np.asarray(p.get(s, offset))*p['width']/2 for s in ('na', 'nb')]
    return poly([a+v, a-v, b-w, b+w])


def walk_area(data):
    return many(poly([p, q, s, r]) for a, b in data['walks']
                for p, q, r, s in zip(a, a[1:], b, b[1:])).intersection(INTERIOR)


def trees(source, generated, audit):
    nodes = {o['fid']: o['xy'][0] for o in source if o['kind'] == 'tree' and len(o['xy']) == 1
             and inside(o['xy'][0])}
    rows = {o['fid']: LineString(o['xy']) for o in source if o['kind'] == 'tree_row' and len(o['xy']) > 1
            and lines(o)}
    stems = [o for o in generated['points'] if inside(o['xy'])]
    claimed = set()
    exact = shifted = seen = 0
    for radius in (.08, 4.):
        for fid, x in nodes.items():
            if fid in claimed:
                continue
            d, i = min(((Point(x).distance(Point(o['xy'])), j) for j, o in enumerate(stems)
                        if not o['row'] and j not in claimed), default=(99., None))
            if d <= radius:
                claimed.update([i, fid])
                exact += int(radius < 1)
                shifted += int(radius > 1)
                audit.append(dict(id=fid, result='exact' if radius < 1 else 'nearby candidate', distance_m=d))
    for fid in nodes.keys() - claimed:
        audit.append(dict(id=fid, result='no matched stem' if generated['active'] else 'mapped switch off'))
    row_hits = set()
    for i, o in enumerate(stems):
        if not o['row'] or not rows:
            continue
        d, fid = min((line.distance(Point(o['xy'])), fid) for fid, line in rows.items())
        if d <= 2.:
            row_hits.add(fid)
            seen += 1
    near = cKDTree(points(o['xy'] for o in stems)).query_pairs(.08)
    return dict(active=generated['active'], nodes=len(nodes), exact_nodes=exact, nearby_only=shifted,
                emitted_individuals=sum(not o['row'] for o in stems), rows=len(rows), represented_rows=len(row_hits),
                matched_row_stems=seen, row_stems=sum(o['row'] for o in stems), coincident_pairs=len(near))


def objects(source):
    return [o for o in source if o['kind'] in ('gate', 'entrance') and len(o['xy']) and inside(o['xy'][0])]


def safety(source, data, panels, audit, blind=False):
    walked = walk_area(data)
    pieces = [envelope(p) for p in panels]
    all_panels = many(pieces).intersection(INTERIOR)
    path = many(LineString(xy).buffer(r, cap_style='flat') for xy, r in data['drives']
                if len(xy) > 1).intersection(INTERIOR)
    gates = objects(source)
    blocked = 0
    for o in gates:
        a = Point(o['xy'][0])
        radius = max(.43, (block_profile.metres(o['tags'].get('width')) or 0) / 2)
        if a.distance(all_panels) < radius:
            blocked += 1
            audit.append(dict(reason=o['kind']+' clearance', fid=o['fid'], x=a.x, y=a.y))
    overlaps = {}
    for key, band in (('drive', path), ('walk', walked)):
        if band.is_empty:
            overlaps[key+'_m2'] = 0.
            continue
        overlap = band.intersection(all_panels)
        overlaps[key+'_m2'] = overlap.area
        if blind:
            continue
        for p, footprint in zip(panels, pieces):
            hit = footprint.intersection(band)
            if hit.area > .01:
                audit.append(dict(reason=key+' overlap', fid=p.get('fid', ''), group=p['group'], style=p['style'],
                                  x=hit.centroid.x, y=hit.centroid.y, overlap_m2=hit.area))
    hedge = many(q for p, q in zip(panels, pieces) if kind(p) == 'hedge')
    return dict(access_points=len(gates), access_risk=blocked, hedge_on_walk_m2=hedge.intersection(walked).area,
                **overlaps)


def public_grounds(source):
    return many(poly(o['xy']) for o in source if o['layer'] == 'land_use' and len(o['xy']) > 2 and o['cls'] in
                ('playground', 'park', 'pitch', 'pedestrian', 'school', 'village_green', 'recreation_ground'))


def stat(series):
    return round(float(np.median(series)), 2) if len(series) else None


def describe(source, data, clipped):
    # Context proxies deliberately avoid inferring parcel ownership. Report their denominators separately.
    groups = defaultdict(dict)
    built = [poly(r) for r in data['buildings'] if len(r) >= 3 and poly(r).area > 35]
    public = public_grounds(source)
    routes = [LineString(r) for r, h, cls in data['roads'] if cls in
              ('residential', 'living_street', 'secondary', 'tertiary', 'unclassified', 'primary') and len(r) > 1]
    if not routes:
        return
    road = sh.STRtree(routes)
    centers = cKDTree(points([b.centroid.x, b.centroid.y] for b in built))

    def tag(g):
        m = g.interpolate(.5, normalized=True) if g.geom_type == 'LineString' else g
        segment = routes[road.nearest(m)]
        dist = m.distance(segment)
        if public.distance(m) < 2:
            return 'civic'
        if 3 <= len(centers.query_ball_point([m.x, m.y], 13.)) and dist > 9:
            return 'shared-court proxy'
        if g.geom_type == 'LineString':
            a, b = np.array(g.coords)[[0, -1]]
            u = segment.project(m)
            c = np.array(segment.interpolate(max(0, u-2)).coords[0])
            d = np.array(segment.interpolate(u+2).coords[0])
            parallel = abs(np.dot(b-a, d-c)) / max(np.linalg.norm(b-a)*np.linalg.norm(d-c), .01)
            if parallel < .55:
                return 'party-side proxy'
        return 'front' if dist < 12 else 'deep' if dist > 28 else 'rear proxy'

    for o, line in clipped:
        record = groups[tag(line)].setdefault(o['fid'], [o, 0.])
        record[1] += line.length
    for o in source:
        if o['kind'] in ('gate', 'tree', 'entrance') and len(o['xy']) == 1 and inside(o['xy'][0]):
            groups[tag(Point(o['xy'][0]))][o['fid']] = (o, 0.)
    for group, values in sorted(groups.items()):
        def measure(key, kinds):
            return [n for o, _ in values.values() if o['kind'] in kinds
                    and (n := block_profile.metres(o['tags'].get(key))) is not None]

        h = measure('height', TYPES)
        gate = measure('width', ('gate',))
        hedge_h, hedge_w = [measure(dim, ('hedge',)) for dim in ('height', 'width')]
        loc = points(o['xy'][0] for o, _ in values.values() if o['kind'] == 'tree')
        depth = [b.distance(routes[road.nearest(b)]) for b in built if inside(b.centroid.coords[0])
                 and tag(b.centroid) == group]
        barriers = [(o, length) for o, length in values.values() if o['kind'] in TYPES]
        mats = Counter(o['tags'].get('material', o['tags'].get('fence_type', 'unspecified')) for o, _ in barriers)
        yield dict(context=group, distinct_runs=len(barriers), mapped_m=sum(n for _, n in barriers),
                   materials=json.dumps(dict(mats), sort_keys=True), height_n=len(h), min_h=min(h, default=None),
                   max_h=max(h, default=None), gates=sum(o['kind'] == 'gate' for o, _ in values.values()),
                   gate_width_n=len(gate), gate_width_median=stat(gate), hedge_h_n=len(hedge_h), hedge_h=stat(hedge_h),
                   hedge_w_n=len(hedge_w), hedge_w=stat(hedge_w), house_n=len(depth), median_setback_to_axis=stat(depth),
                   trees=len(loc), tree_spacing=stat(cKDTree(loc).query(loc, k=2)[0][:, 1]) if len(loc)>1 else None)


def frontage(source, data):
    # Two road edges, sampled once per metre. Keep only samples with a building behind.
    candidates = [LineString(o['xy']) for o in source if boundary(o)]
    front = many(candidates)
    homes = many(poly(r) for r in data['buildings'] if len(r) > 2 and poly(r).area > 35)
    possible = covered = 0.
    for xy, half, cls in data['roads']:
        if cls not in ('residential', 'living_street', 'primary', 'tertiary', 'secondary', 'unclassified'):
            continue
        for side in (-1,1):
            for a,b in zip(np.asarray(xy), np.asarray(xy)[1:]):
                span = np.linalg.norm(b-a)
                if span <= .03:
                    continue
                unit = (b-a)/span
                normal = side*np.array([-unit[1],unit[0]])
                n = int(np.ceil(span))
                p = a+(b-a)*((np.arange(n)+.5)/n)[:,None]+normal*half
                keep = sh.contains_xy(INTERIOR,*p.T)
                p = p[keep]
                if not len(p):
                    continue
                rays = sh.linestrings(np.stack((p, p+normal*22),axis=1))
                eligible = sh.intersects(rays, homes)
                near = sh.linestrings(np.stack((p, p+normal*9),axis=1))
                possible += eligible.sum()*span/n
                covered += (eligible & sh.intersects(near, front)).sum()*span/n
    return dict(front_proxy_m=possible, enclosed_proxy_m=covered,
                open_proxy_share=1-covered/possible if possible else None)


def osm_trace(root, roster_row, source, stages):
    from audit_fr_gardens import get_layers, inventory, pmtiles, netfetch, RELEASE

    name = roster_row['id']
    frame, cells = frame_keys(roster_row)
    with (root/'raw'/(name+'.json')).open() as f:
        doc = json.load(f)
    reader = pmtiles.Reader(str(root/'cache'), netfetch.Fetcher(offline=True), release=RELEASE)
    try:
        optional = inventory(frame, get_layers(reader, frame, cells))
    finally:
        reader.close()
    labels = {'node':'n', 'way':'w', 'relation':'r'}
    index = defaultdict(list)
    for obj in source:
        index[obj['src']].append(obj)
    ids = {o['src'] for o in optional}
    # A point or complete way is ranked once. A relation has no standalone length.
    for o in doc['elements']:
        key = labels[o['type']] + str(o['id'])
        tags = o.get('tags') or {}
        category = block_profile.classify(tags)
        if category == 'other' or o['type'] == 'relation':
            continue
        ll = [o] if o['type'] == 'node' else o['geometry']
        lon, lat = np.array([(p['lon'],p['lat']) for p in ll]).T
        xy = np.column_stack(frame.geodetic_to_enu(lat, lon, 0.)[:2])
        g = LineString(xy) if len(xy) > 1 else Point(xy[0])
        covered = g.intersection(INTERIOR)
        primary = index.get(key, [])
        fields = ['height', 'width', 'fence_type', 'fence:type', 'material', 'wall', 'leaf_type', 'species']
        lost = [field for field in fields if field in tags and primary and not any(field in p['tags'] for p in primary)]
        yield dict(osm=key, version=o['version'], date=o['timestamp'][:10], category=category,
                   area=tags.get('area') == 'yes', bridge=tags.get('bridge', '') not in ('', 'no', 'false', '0'),
                   interior=not covered.is_empty, length_m=g.length, inner_m=covered.length,
                   standard_link=bool(primary), optional_PM_link=key in ids,
                   classes=' '.join(sorted({o['cls'] for o in primary})), missing_fields=' '.join(lost),
                   V4_m=sum(stages['V4'].get(p['fid'], 0) for p in primary) if category in TYPES else '',
                   candidate_m=sum(stages['V4.2'].get(p['fid'], 0) for p in primary) if category in TYPES else '')


def survey(root, ids, report):
    out = defaultdict(list)
    for site in [r for filename in ('blocks','supplement')
                 for r in roster(root/'evidence'/(filename+'.csv'), ids)]:
        name = site['id']
        anchor = dict(site=name)
        builds = [load(root, b, name) for b in ('before', 'after')]
        first, latest = builds
        src = latest['source']
        clipped = [(o, l) for o in src if boundary(o) for l in lines(o)]
        stages = {}
        out['frontage'].append(dict(**anchor, **frontage(src,latest['data'])))
        print(name, len(clipped), flush=True)
        out['context'].extend(dict(**anchor, **entry) for entry in describe(src, latest['data'], clipped))
        public = public_grounds(src).intersection(INTERIOR)
        for version, doc in zip(VIEWS, (first, latest, latest)):
            view = dict(site=name, build=version)
            data = doc['data']
            mapped = version == 'Mapped only'
            panels = [o for o in data['panels'] if not mapped or o['group'] == 'mapped']
            stats, stages[version], additions = boundary_detail(src, clipped, panels)
            out['coverage'].extend(dict(**view, **row) for row in stats)
            conflicts = []
            limits = safety(src, data, panels, conflicts)
            if not mapped:
                out['clearance_flags'].extend(dict(**view, **row) for row in conflicts)
            tree_notes = []
            stems = trees(src, data['trees'], tree_notes)
            out['trees'].append(dict(**view, **stems))
            if not mapped and name.startswith('G'):
                out['tree_trace'].extend(dict(**view, **q) for q in tree_notes)
            lawns = [] if mapped else [poly(r) for r in data['gardens']]
            lawn = many(lawns).intersection(INTERIOR)
            public_edges = sum(public.intersection(LineString(panel_line(p))).length for p in panels
                               if p['group'] != 'mapped')
            edges = Counter(p['style'] for p in panels if inside(panel_line(p).mean(0)))
            housing = [poly(r) for r in data['buildings'] if len(r) >= 3]
            kept = [h for h in housing if not h.is_empty and inside(h.centroid.coords[0])]
            out['comparison'].append(dict(**view, building_items=len(kept),
                                          source_m=sum(k['source_m'] for k in stats),
                                          represented_m=sum(k['represented_m'] for k in stats),
                                          **additions, **limits, garden_count=sum(
                                              inside(h.centroid.coords[0]) for h in lawns if not h.is_empty),
                                          lawn_union_m2=lawn.area, civic_m2=public.area,
                                          on_civic_garden_m2=public.intersection(lawn).area,
                                          on_civic_inferred_m=public_edges, mapped_tree_nodes=stems['exact_nodes'],
                                          row_stems=stems['row_stems'], panels=sum(edges.values()),
                                          style_mix=json.dumps(dict(edges), sort_keys=True),
                                          other_items=json.dumps(data['extras'],sort_keys=True) if not mapped else ''))
            if mapped:
                continue
            for run in doc['runs']:
                if run['mode'] in ('edge','block'):
                    err = []
                    risk = safety(src, data, doc[run['mode']], err, blind=True)
                    score = run['score']
                    actual, prediction = score['hidden_vs_inferred'], score['inferred_vs_hidden']
                    out['blind'].append(dict(**view, hidden=run['mode'], removed_fids=len(run['hidden']),
                                             hidden_m=actual['total_m'], aligned_m=actual['aligned_m'],
                                             same_class_m=actual['same_kind_m'], recall=actual['alignment_share'],
                                             inferred_m=prediction['total_m'], precision=prediction['alignment_share'],
                                             unmatched_m=prediction['review_unmatched_m'],
                                             duplicate_risk_m=score['inferred_vs_visible_possible_duplicate']['aligned_m'],
                                             **risk))
                else:
                    out['reentry'].append(dict(**view, **run, same_as_first=run['sha256']==doc['runs'][0]['sha256']))
        for o, line in clipped:
            if o['fid'] not in stages['V4.2']:
                continue
            tags = o['tags']
            out['mapped_trace'].append(dict(**anchor, fid=o['fid'], source=o['record'], layer=o['layer'],
                                             kind=o['kind'], cls=o['cls'], source_m=line.length,
                                             V4_m=stages['V4'].get(o['fid'],0), candidate_m=stages['V4.2'][o['fid']],
                                             style=', '.join(sorted({p['style'] for p in latest['data']['panels']
                                                                    if p.get('fid') == o['fid']})),
                                             **{key:tags.get(key,'') for key in ('height', 'material', 'fence_type',
                                                                                 'fence:type', 'width')}))
        if name.startswith('G'):
            out['osm_trace'].extend(dict(**anchor, **r) for r in osm_trace(root, site, src, stages))
    report.mkdir(exist_ok=True,parents=True)
    for key, rows in out.items():
        put(report, key+'.csv', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('ids', nargs='*')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    survey(args.root, args.ids, args.out or args.root/'evidence')


if __name__ == '__main__':
    main()

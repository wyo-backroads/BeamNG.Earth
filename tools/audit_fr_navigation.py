"""Offline navigation inventory and delivered-geometry audit for France.

Run --help for bounds and selection. GeoJSON is WGS84 longitude,latitude.
Inventory rows are evidence only. Regional replay also discovers public road
decisions with no catalogue entry. It never calls BeamNG or assumes visibility.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))
import audit_fr_decisions as motor
import audit_fr_infrastructure as infra


def selector(geometry, radius):
    """A corridor around complete segments, or a boundary including holes."""
    kind, points = geometry['type'], geometry['coordinates']
    if kind in ('MultiLineString', 'MultiPolygon'):
        parts = [selector(dict(type=kind[5:], coordinates=p), radius) for p in points]
        return lambda x, y: any(f(x, y) for f in parts)
    if kind == 'Polygon':
        def inside(x, y, ring):
            return sum(1 for a, b in zip(ring, ring[1:]) if (a[1] > y) != (b[1] > y)
                       and x < a[0] + (y-a[1])*(b[0]-a[0])/(b[1]-a[1])) % 2
        return lambda x, y: inside(x, y, points[0]) and not any(inside(x, y, p) for p in points[1:])
    if kind != 'LineString' or len(points) < 2:
        raise ValueError('Use a polygon or a route LineString')
    def corridor(x, y):
        scale = math.cos(math.radians(y))*111320.
        for a, b in zip(points, points[1:]):
            dx, dy = (b[0]-a[0])*scale, (b[1]-a[1])*111320.
            u, v = (x-a[0])*scale, (y-a[1])*111320.
            t = max(0., min(1., (dx*u+dy*v)/max(dx*dx+dy*dy, .0001)))
            if math.hypot(u-t*dx, v-t*dy) <= radius:
                return True
        return False
    return corridor


def selection(args):
    if not args.region:
        if args.town or args.department:
            raise ValueError('Supply --region with the town or department boundaries')
        w, s, e, n = args.bbox or (-6., 41., 10., 52.)
        return (w, s, e, n), lambda x, y: w <= x <= e and s <= y <= n
    obj = json.loads(args.region.read_text(encoding='utf-8'))
    features = obj['features'] if obj['type'] == 'FeatureCollection' else [obj]
    tests, bounds = [], []

    def vertices(coords):
        if isinstance(coords[0], (int, float)):
            yield coords[:2]
        else:
            for p in coords:
                yield from vertices(p)

    for f in features:
        props, shape = f.get('properties') or {}, f.get('geometry', f)
        if args.town and motor.key(args.town) != motor.key(props.get('name') or props.get('nom', '')):
            continue
        if args.department and str(args.department) != str(props.get('code') or props.get('ref')):
            continue
        points = list(vertices(shape['coordinates']))
        pad = args.radius/68000. if 'Line' in shape['type'] else 0.
        x, y = zip(*points)
        bounds.append((min(x)-pad, min(y)-pad, max(x)+pad, max(y)+pad))
        tests.append(selector(shape, args.radius))
    if not tests:
        raise ValueError('No matching boundaries')
    box = tuple(op(p) for op, p in zip((min, min, max, max), zip(*bounds)))
    return box, lambda x, y: any(f(x, y) for f in tests)


def spacing(signs):
    """Unlike duplicate detection, this also catches two *different* unreadable destinations."""
    for number in {s.get('feeder', 0) for s in signs}:
        visible = sorted(s['lead_m'] for s in signs if s['delivered'] and s.get('lead_m') is not None
                         and s.get('feeder', 0) in (0, number))
        if any(b-a < 36. for a, b in zip(visible, visible[1:])):
            return ['sign_spacing']
    return []


def check_local(row):
    signs, issues = row['signs'], set()
    for sign in signs:
        if not sign['delivered']:
            issues.add('missing_mesh')
        if sign['kind'] == 'roundabout-advance' and abs((sign.get('lead_m') or 0)-100.) > .5:
            issues.add('roundabout_station')
    if len({s['id'] for s in signs}) < len(signs):
        issues.add('duplicate')
    if row['junction'] == 'roundabout' and not any(s['kind'] == 'roundabout-advance' for s in signs):
        issues.add('missing_advance')
    if not signs:
        issues.add(row.get('reason') or 'unsigned')
    if row['junction'] == 'channelized' and signs and not any(
            s['kind'] == 'direction-advance' and s['delivered'] for s in signs):
        issues.add('missing_advance')
    for i, sign in enumerate(signs):
        if sign['delivered'] and sign.get('lead_m') is not None and any(
                other['delivered'] and other.get('lead_m') is not None and
                abs(sign['lead_m']-other['lead_m']) < 18. for other in signs[:i]):
            issues.add('sign_spacing')
    covered = set()
    for i, arm in enumerate(row['branches']):
        names = {motor.key(x) for x in arm['names']}
        if not names:
            issues.add('missing_destination')
            continue
        for sign in signs:
            for panel in sign['panels']:
                if names & {motor.key(x) for x in panel['names']}:
                    same_exit = (not panel.get('outlet') or
                                 (arm.get('fid'), arm.get('dir')) == (panel['outlet'], panel.get('outlet_dir')))
                    if panel['turn'].split('-')[0] == arm['turn'] and same_exit:
                        if sign['delivered']:
                            covered.add(i)
                    elif not any(b['turn'] == panel['turn'] and names & {motor.key(n) for n in b['names']}
                                 for b in row['branches']):
                        issues.add('wrong_direction')
    if len(covered) < len(row['branches']):
        issues.add('partial_coverage')
    row.update(issues=sorted(issues), covered_branches=sorted(covered),
               status=('signed' if not issues else 'review' if signs else
                       'missing_source' if 'missing_destination' in issues else 'unsigned'),
               expected=['D42b', 'D21'] if row['junction'] == 'roundabout' else
                        ['D42a/D43', 'D21'] if row['junction'] == 'channelized' else ['D21'],
               visibility='requires game check', lane_alignment='unverified' if any(
                   b.get('lanes') for b in row['branches']) else 'no lane assignment')


def combine(rows):
    """Reduce the observations from the owner and the approach halo once per incoming direction."""
    groups = {}
    for row in rows:
        key = (row['id'], row['incoming']['fid'], row['incoming']['dir'])
        groups.setdefault(key, []).append(row)
    for observations in groups.values():
        # A sign owner may see only a subset of the exits visible to the
        # junction owner. Keep every distinct directed exit, even when the
        # only observation of it came from a tile without a sign.
        owner = max(observations, key=lambda r: (bool(r['signs']), len(r['branches'])))
        branches = {}
        for obs in observations:
            for arm in obs['branches']:
                names = tuple(sorted(motor.key(n) for n in arm['names']))
                key = arm.get('fid'), arm.get('dir'), arm['turn'], names
                branches.setdefault(key, arm)
        row = dict(owner, signs=[s for obs in observations for s in obs['signs']],
                   branches=list(branches.values()))
        check_local(row)
        yield row


def local_tile(md, site, tile):
    """Trace the actual local sign mesh through the road tile's regional CDAE writer."""
    import blockworker
    import cdae
    import frlocaldirections
    import frroadmesh
    import furniture
    import poleprofiles
    import roadmesh
    import roads
    import roadsurf3
    cell, _, elev, q, bs, ts = site
    frame = tile.frame
    keys = roads.cells_of_tile(frame, tile, None)
    cells = [c for k in keys if (c := cell(k)) is not None]
    meshes, observations, spans = [], [], {}
    add = frlocaldirections.add

    def watch(draw):
        def wrapped(mesh, p, *args, **kwargs):
            first = len(mesh.t)
            result = draw(mesh, p, *args, **kwargs)
            spans[tuple(p)] = mesh, first, len(mesh.t)
            return result
        return wrapped

    def capture(*args, **kwargs):
        return add(*args, diagnostics=observations, **kwargs)

    def ground(x, y):
        return roadmesh.drawn_ground(frame, elev, np.c_[x, y], q)

    with ExitStack() as stack:
        stack.enter_context(patch.object(frlocaldirections, 'add', capture))
        for name in ('rural_advance', 'roundabout', 'local_direction'):
            stack.enter_context(patch.object(frroadmesh, name, watch(getattr(frroadmesh, name))))
        v3 = dict(cell_fn=cell, signal_fn=lambda ks: furniture.signals_for(md, frame, ks)) if roadsurf3.ON else None
        roads.build_tile(frame, tile, None, cells, elev, bridges=roads.ChainView(bs, frame),
                         tunnels=roads.ChainView(ts, frame), country='FR', mph=False, props=[], signs=meshes,
                         roads_out=[], walks=[], pole_profile=poleprofiles.FR_KIT,
                         route_layers=lambda ks: blockworker._de_routes(md, ks),
                         route_roads=lambda ks: blockworker._roundabout_roads(md, ks, keys), ground=ground, v3=v3)
    verts = set()
    if meshes:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'regional.cdae'
            if meshes[0][0].write(path):
                data = cdae.drawn_triangles(cdae.read(str(path))['meshes'])
                if data is not None:
                    verts = {v.tobytes() for v in data[0][np.unique(data[2])].astype('f4')}
    for obs in observations:
        signs = []
        for record in obs.pop('emitted'):
            part = spans.get(tuple(record['pos']))
            delivered, count = False, 0
            if part:
                mesh, first, last = part
                count = last-first
                delivered = bool(count and meshes and mesh is meshes[0][0] and all(
                    np.asarray(mesh.p[i], 'f4').tobytes() in verts for i in np.unique(mesh.t[first:last])))
            signs.append(dict(id=record['id'], kind=record['kind'], point=motor.point(frame, record['pos']),
                              tile=str(tile), lead_m=record.get('distance_to_entry_m'), triangles=count,
                              delivered=delivered, panels=record.get('panels', []),
                              mapped_position=bool(record.get('surveyed_position'))))
        at = obs.pop('at')
        yield dict(obs, point=motor.point(frame, at), signs=signs, network='local')


def local_area(md, dm, bounds, contains, errors, stats, halo):
    import geotiles
    w, s, e, n = bounds
    x0, y0 = geotiles.tile_of(n, w)
    x1, y1 = geotiles.tile_of(s, e)
    rows = []
    # Include the sign owners outside the requested decision area. Keep the
    # terrain and road caches bounded even for long route or department jobs.
    site = block = None
    for x in range(x0-halo, x1+halo+1):
        for y in range(y0-halo, y1+halo+1):
            tile = geotiles.GeoBox(x, y)
            try:
                if block != (x//8, y//8):
                    site = infra.build_site(md, dm, tile.frame.lat0, tile.frame.lon0)
                    block = x//8, y//8
                t = time.perf_counter()
                records = list(local_tile(md, site, tile))
                rows.extend(r for r in records if contains(*r['point']))
                stats.append(dict(tile=str(tile), observed=len(records), seconds=round(time.perf_counter()-t, 3)))
            except MemoryError:
                raise
            except Exception as error:
                errors.append(dict(tile=str(tile), error=type(error).__name__, message=str(error)[:260]))
    return list(combine(rows))


def annotate_motor(row):
    row.update(network='motorway', point=row['approach'][-1], junction=row['kind'],
               incoming=dict(way=row['way'], ref=row['ref'], **{k: row['spans'][-1].get(k)
                             for k in ('lanes', 'kmh', 'link')}), expected=['advance', 'final'],
               visibility='requires game check')
    if 'signs' in row:
        issues = set(row['issues']) | set(spacing(row['signs']))
        if row['eligible']:
            issues.update(motor.stage_issues(row['signs']))
        row['issues'] = sorted(issues)
        if issues and row['status'] == 'signed':
            row['status'] = 'review'
    return row


def overlay(rows):
    colours = dict(signed='#218c54', unsigned='#dc322f', review='#ef860c', missing_source='#8050ac')
    for row in rows:
        props = dict(id=row['id'], network=row['network'], status=row['status'],
                     issues=', '.join(row.get('issues', [])), **{'marker-color': colours.get(row['status'], '#657586')})
        for point, role in [(row['point'], 'decision'), *((s['point'], 'assembly')
                               for s in row.get('signs', []) if s['delivered'])]:
            yield dict(type='Feature', geometry=dict(type='Point', coordinates=point),
                       properties=dict(props, role=role))


def regional_sources(args, bounds, contains, route, errors):
    """Interrogate existing regional indexes only offline. Each layer is a separate
    evidence stream, so their totals cannot be summed into a junction count."""
    import regionaldata
    import netfetch
    regionaldata.configure(str(args.cache), netfetch.Fetcher(offline=not args.fetch))
    summary, records = {}, []
    w, s, e, n = bounds
    for name in ('fr_local', 'fr_priority'):
        ds = regionaldata.dataset(name)
        if not ds:
            errors.append(dict(source=name, error='missing_manifest'))
            continue
        summary[name] = dict(build=regionaldata.signature(), cells=len(ds['cells']), meta=ds.get('meta', {}))
        # The national aggregate comes directly from the build manifest. Load
        # detailed rows only for an explicitly selected corridor, route or area.
        if not (args.region or args.bbox or route):
            continue
        step = ds['cell'] / 1.e7
        for x, y in ds['cells']:
            if x*step > e or y*step > n or (x+1)*step < w or (y+1)*step < s:
                continue
            cell = regionaldata.cell(name, x, y)
            if cell is None:
                errors.append(dict(source=name, cell=[x, y], error='missing_cell'))
                continue
            for record in cell:
                point = [c/1.e7 for c in record['at']]
                if not contains(*point):
                    continue
                if route and not any(motor.key(b.get('ref', '')) == route for b in record['panels']):
                    continue
                records.append(dict(id=record['id'], network=name, incoming=dict(way=record['way']),
                                    junction=record.get('junction', 'intersection'), point=point,
                                    status='unchecked', branches=record['panels']))
    return summary, records


def run(args):
    import frdecisiondata
    bounds, contains = selection(args)
    w, s, e, n = bounds
    if not -180 <= w < e <= 180 or not -85 <= s < n <= 85:
        raise ValueError('Invalid bounds')
    errors, stats, rows = [], [], []
    route = motor.key(args.route or '')
    md = None
    manifest = {}
    if args.regional:
        if not args.cache or args.generated or args.mode == 'motorway':
            raise ValueError('--regional needs inventory mode, local roads and --cache')
        manifest, sources = regional_sources(args, bounds, contains, route, errors)
        rows.extend(sources)
    if args.generated:
        if args.cache is None or (not args.bbox and not args.region and (args.mode != 'motorway' or not route)):
            raise ValueError('For generated replay supply --cache and an area, or --mode motorway --route')
        os.environ.update(BNE_FR_ROADS='on', BNE_EU_ROAD_DETAILS='on')
        import dem
        import mapdata
        import netfetch
        md = mapdata.MapData(str(args.cache), release=args.release, use_switch=True,
                             fetcher=netfetch.Fetcher(offline=not args.fetch))
    try:
        if md:
            dm = dem.Dem(str(args.cache/'dem'), fetch_workers=2, fetcher=md.fetcher)
        if args.mode != 'local':
            for source in frdecisiondata.query(bounds):
                if not contains(*source['approach'][-1]):
                    continue
                if route and route not in {motor.key(source['ref']), *(motor.key(b['route']) for b in source['branches'])}:
                    continue
                row = dict(source, status='unchecked' if source['eligible'] else 'missing_source')
                if md:
                    row.update(motor.replay(md, dm, row, args.lead_seconds))
                rows.append(annotate_motor(row))
        if args.mode != 'motorway':
            if md:
                for row in local_area(md, dm, bounds, contains, errors, stats, args.halo):
                    if not route or any(route == motor.key(a.get('ref')) for a in [row['incoming'], *row['branches']]):
                        rows.append(row)
            else:
                with gzip.open(ROOT/'server/data/fr_direction_signs.json.gz', 'rt', encoding='utf-8') as f:
                    for sign in json.load(f)['signs']:
                        if contains(sign['lon'], sign['lat']) and (not route or motor.key(sign['ref']) == route):
                            rows.append(dict(sign, network='mapped_local', status='unchecked',
                                             point=[sign['lon'], sign['lat']]))
    finally:
        if md:
            md.close()
    return dict(mode='generated' if md else 'inventory', bounds=bounds,
                scope='Offline regional road mesh and sign replay' if md else 'Indexed motorway decisions and mapped local sign records only',
                license='© OpenStreetMap contributors, ODbL 1.0', catalogue=frdecisiondata.version(),
                regional_source_metadata=manifest, release=md.release if md else None, counts=Counter(r['status'] for r in rows),
                owner_halo=args.halo if md else None, by_network=Counter(r['network'] for r in rows), errors=errors, local_tiles=stats, decisions=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    region = parser.add_mutually_exclusive_group()
    region.add_argument('--bbox', nargs=4, type=float, metavar=('WEST', 'SOUTH', 'EAST', 'NORTH'))
    region.add_argument('--region', type=Path, help='GeoJSON boundary features or GPS route LineString')
    parser.add_argument('--town', help='name or nom in boundary properties')
    parser.add_argument('--department', help='code or ref in boundary properties')
    parser.add_argument('--halo', type=int, choices=(0, 1), default=1,
                        help='additional local sign owner tiles, 0 for a bounded partial check')
    parser.add_argument('--radius', type=float, default=100., help='route half-width in metres')
    parser.add_argument('--route')
    parser.add_argument('--mode', choices=['all', 'motorway', 'local'], default='all')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--geojson', type=Path)
    parser.add_argument('--regional', action='store_true',
                        help='inventory only, include regional index metadata and selected local source rows')
    parser.add_argument('--generated', action='store_true')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--release')
    parser.add_argument('--fetch', action='store_true')
    parser.add_argument('--lead-seconds', type=float, default=5.)
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.radius, args.lead_seconds)):
        parser.error('radius and lead time must be positive')
    report = run(args)
    args.out.write_text(json.dumps(report, ensure_ascii=False, default=motor.native, allow_nan=False)+'\n',
                        encoding='utf-8')
    if args.geojson:
        geo = dict(type='FeatureCollection', features=list(overlay(report['decisions'])), license=report['license'])
        args.geojson.write_text(json.dumps(geo, ensure_ascii=False, default=motor.native, allow_nan=False)+'\n',
                                encoding='utf-8')
    print(report['counts'], report['by_network'], len(report['errors']), 'tile errors')
    if report['errors'] or report['counts']['incomplete_replay']:
        sys.exit(1)


if __name__ == '__main__':
    main()

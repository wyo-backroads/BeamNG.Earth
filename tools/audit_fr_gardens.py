"""Offline French residential survey and blinded replay.

Point PYTHONPATH at the chosen revision's server and native module directory and
the supplied gardens review directory. Use a separate Python process per build.
The roster and study protocol are external. Only --fetch uses the network.
The OSM API extract is private input. Do not put the raw or work folders in a mod.
"""
import argparse
import csv
import hashlib
import inspect
import json
import math
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

import buildings
import fences
import frbackyarddecor
import frbackyards
import geodesy
import grading
import mapcells
import mapgeom
import maprasters
import surface
import netfetch
import pmtiles
import regionaldata
import roadrecovery
import roads
import streetfront
import blind_review
import block_profile
from audit_fr_toll_yards import Replay
from fr_cliff_sample import decoded, features, fetch_dem, map_tile, RELEASE

BOX = (0., 0., 256., 256.)
INNER = (25., 25., 231., 231.)
TYPES = block_profile.BOUNDARIES
LAYERS = ('roads', 'buildings', 'infrastructure', 'land_use', 'water', 'land')


def inside(a, box=INNER):
    return box[0] <= a[0] < box[2] and box[1] <= a[1] < box[3]


def serial(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def pack(x):
    return json.dumps(x, default=serial, sort_keys=True, allow_nan=False, separators=(',', ':'))


def roster(path, ids):
    with path.open(encoding='utf-8') as f:
        return [r for r in csv.DictReader(f) if not ids or r['id'] in ids]


def frame_keys(row):
    origin = geodesy.EnuFrame(float(row['lat']), float(row['lon']))
    lat, lon, _ = origin.enu_to_geodetic(-128., -128., 0.)
    a, b, _ = origin.enu_to_geodetic(-170., -170., 0.)
    c, d, _ = origin.enu_to_geodetic(170., 170., 0.)
    return geodesy.EnuFrame(float(lat), float(lon)), sorted(mapcells.cells_for_bbox(a, b, c, d))


def intersect(xy, box=INNER):
    if len(xy) == 1:
        return [xy] if inside(xy[0], box) else []
    return grading.clip_polyline(xy, box)


def source_osm(row, raw):
    """Convert one OSM /map.json extract into a block's full-way geometry format."""
    frame, _ = frame_keys(row)
    raw_elements = json.loads(raw.read_bytes())['elements']
    nodes = {o['id']: {'lon': o['lon'], 'lat': o['lat']} for o in raw_elements if o['type'] == 'node'}
    doc, selected = {'elements': []}, set()
    for o in raw_elements:
        if o['type'] == 'relation' or not o.get('tags'):
            continue
        geom = [nodes[o['id']]] if o['type'] == 'node' else [nodes.get(k) for k in o['nodes']]
        if None in geom:
            raise ValueError('OSM map truncated')
        lon, lat = np.array([(p['lon'], p['lat']) for p in geom]).T
        xy = np.column_stack(frame.geodetic_to_enu(lat, lon, 0.)[:2])
        if not len(intersect(xy, BOX)):
            continue
        selected.add((o['type'], o['id']))
        doc['elements'].append(dict(o, geometry=geom) if o['type'] == 'way' else o)
    for o in raw_elements:
        if o['type'] == 'relation' and any((m['type'], m['ref']) in selected for m in o['members']):
            doc['elements'].append(o)
    return doc


def coordinates(f, frame):
    xy = f.xy_in(frame)
    for i in range(len(f)):
        for part in f.parts(i, xy):
            for ring in part:
                yield i, np.asarray(ring)[:, :2]


def take(f, mask):
    result = mapgeom.take(f, np.asarray(mask, bool))
    result.own = np.ones(len(result), bool)
    return result


def get_layers(reader, frame, keys, reverse=False):
    layers = defaultdict(list)
    for layer in LAYERS:
        seen = set()
        for cell in keys[::-1] if reverse else keys:
            canonical = getattr(reader, 'canonical', None)
            entry = canonical / f'{layer}-{cell.z}-{cell.x}-{cell.y}.npz' if canonical else None
            if entry and entry.is_file():
                with np.load(entry, allow_pickle=False) as arrays:
                    f = mapgeom.Features.from_arrays(layer, arrays, '')
            else:
                f = features(reader, layer, cell, keys)
            f.localize(geodesy.EnuFrame(*cell.center()))
            a, b, c, d = f.boxes(frame).T
            keep = (a < 298) & (b < 298) & (c >= -42) & (d >= -42)
            for i in np.flatnonzero(keep):
                key = str(f.ids[i])
                if key in seen and (f.clipped is None or not f.clipped[i]):
                    keep[i] = False
                seen.add(key)
            layers[layer].append(take(f, keep))
    return layers


def inventory(frame, layers):
    result = []
    for layer in ('infrastructure', 'land', 'land_use', 'roads', 'buildings'):
        for f in layers[layer]:
            for i, xy in coordinates(f, frame):
                get = lambda key: str(f.attrs[key][i]) if key in f.attrs else ''
                cls = get('class')
                tags = json.loads(get('tags') or '{}')
                key = get('src_record').split('@')[0]
                kind = block_profile.classify(tags)
                if kind == 'other':
                    if layer == 'buildings':
                        kind = 'building'
                    elif layer == 'roads':
                        kind = ('path' if cls in ('path', 'pedestrian', 'cycleway', 'footway', 'steps')
                                else 'driveway' if get('subclass') == 'driveway' else 'street')
                    else:
                        kind = 'fence' if cls in fences.CHAIN_TYPES else cls
                result.append(dict(src=key, record=get('src_record'), fid=str(f.ids[i]), kind=kind,
                                   xy=xy, cls=cls, tags=tags, layer=layer, geom=int(f.kind[i])))
    return result


def boundary(o):
    return (o['layer'] == 'infrastructure' and o['kind'] in TYPES
            and o['geom'] == mapgeom.LINE and o['tags'].get('area') != 'yes')


class Scene(Replay):
    """Build local road grade and 256 m owner geometry, without running a game client."""
    def __init__(self, cache, reader, row, reverse=False):

        self.frame, self.keys = frame_keys(row)
        if reverse:
            self.keys = self.keys[::-1]
        self.cache = cache
        self.raster = maprasters.Rasters(str(cache), reader.fetcher)
        self.cover = [self.raster.worldcover(k) for k in self.keys]
        self.layers = get_layers(reader, self.frame, self.keys)
        self.source = inventory(self.frame, self.layers)
        self.roads = surface._roads_list_enu(self.frame, self.layers['roads'], quick=True)
        self.pack = self._grades()

    def sample(self, lat, lon):
        x, y = [np.asarray(v) for v in mapcells.tile_xy(lat, lon)]
        out = np.zeros(x.size)
        distances = np.full(x.size, np.inf)
        for k in self.keys:
            p = np.array([(y.ravel() - k.y)*512 - .5, (x.ravel() - k.x)*512 - .5])
            delta = np.max(abs(p - 255.5), axis=0)
            mask = delta < distances
            if mask.any():
                out[mask] = map_coordinates(decoded(self.cache, k), p[:, mask], order=1, mode='nearest')
                distances[mask] = delta[mask]
        return out.reshape(x.shape)

    def ground(self, x, y):
        return super().ground(np.atleast_1d(x), np.atleast_1d(y))

    def urban(self, lat, lon):
        lat, lon = surface.warp(lat, lon)
        return np.logical_or.reduce([lc.sample(lon, lat) == roads.URBAN_CLASS for lc in self.cover])

    def replay(self, hidden=()):
        layers = dict(self.layers)
        layers['infrastructure'] = [take(f, [str(k) not in hidden for k in f.ids])
                                    for f in self.layers['infrastructure']]
        frame = self.frame
        props, walks, near, lines, drives, mapped, grass = [], [], [], [], [], [], []
        signs, crossings = [], []
        roads.build_tile(frame, 0, 0, layers['roads'], self.graded, self.urban, walks=walks, lines=lines, props=props,
                         country='FR', mph=False, signs=signs, crosswalks_out=crossings, roads_out=near, driveways_out=mapped, ground=self.ground)
        items = buildings.tile_buildings(frame, *BOX, layers['buildings'], self.graded,
                                         house_land_layers=layers['land_use'])
        rings = [xy for f in layers['buildings'] for _, xy in coordinates(f, frame)]
        props.extend(buildings.doors(items, lines, 0., 0., drives, infer_fences=False, frame=frame, show_shop_signs=False))
        drives.extend(buildings.garage_drives(items, lines, 0., 0.))
        if drives and roads._sw_v2():
            roads.walk_drive_ranges(walks, drives)
        used = ('land_use', 'infrastructure', 'water')
        options = {}
        if 'mapped_trees' in inspect.signature(streetfront.tile).parameters:
            from types import SimpleNamespace
            import natural

            class Local:
                def cell(_, key, **kw):
                    return SimpleNamespace(layers={'land': layers['land'][self.keys.index(tuple(key))]})

            if natural.mapped_tile(frame, BOX):
                options['mapped_trees'] = natural.mapped_tree_xy(frame, 0, 0, Local(),
                                                                margin_m=streetfront.BUILT_FRONT_M + 2.)

        if 'garden_roads' in inspect.signature(streetfront.tile).parameters:
            options['garden_roads'] = layers['roads']
        captured = defaultdict(list)
        with ExitStack() as stack:
            def observe(lib, name, group):
                func = getattr(lib, name)

                @wraps(func)
                def call(*args, **opts):
                    result = func(*args, **opts)
                    captured[group].extend(result)
                    return result

                stack.enter_context(patch.object(lib, name, call))

            observe(fences, 'inferred_rows', 'front')
            observe(frbackyarddecor, 'rows', 'rear')
            observe(frbackyards, 'plan', 'gardens')
            streetfront.tile(frame, BOX, [f for l in used for f in layers[l]], walks, rings, items, near, mapped,
                             drives, self.ground, 'FR', False, props=props, grass=grass, crossings=crossings, **options)
        panels, rows = [], []
        if not hidden:
            extra = {}
            if 'boundary_mesh' in inspect.signature(fences.rows).parameters:
                drive_lines = [(xy[:, :2], spec.width / 2) for _, spec, xy, *_ in mapped]
                drive_lines += [(np.asarray(ch['n'])[:, :2], ch['w'] / 2) for ch in drives if ch.get('w')]
                extra.update(buildings=rings, walks=walks, drives=drive_lines, signs=signs, boundary_mesh=panels)
                if 'garden_roads' in inspect.signature(fences.rows).parameters:
                    extra.update(garden_roads=layers['roads'], crossings=crossings)
            lookup = dict(zip(self.keys, layers['infrastructure']))
            rows = fences.rows(frame, lookup.get, BOX, self.graded, french=True, carriageways=near,
                               ground=lambda xy: self.ground(*xy.T), **extra)
        return locals()

def mapped_trees(scene, force=False):
    """Observe native mapped-tree output after road and building masks, before tile caps."""
    from dataclasses import replace
    from types import SimpleNamespace

    import natural
    import vegetation

    enabled = (natural.mapped_tile(scene.frame, BOX) if hasattr(natural, 'mapped_tile') else natural.TREES)
    if not enabled and not force:
        return dict(active=False, points=[], dropped_canopy=0)
    points = []
    drop = []

    class Done(Exception):
        pass

    class Observer(vegetation.Vegetation):
        def _mapped_trees(self, *args, **kw):
            (x, y, heights, radius, species, row, _), keep = super()._mapped_trees(*args, **kw)
            lon, lat = vegetation._to4326(x, y)
            xy = np.column_stack(scene.frame.geodetic_to_enu(lat, lon, 0.)[:2])
            for pos, h, r, slot, from_row in zip(xy, heights, radius, species, row):
                if inside(pos, BOX):
                    points.append(dict(xy=pos, h=h, r=r, slot=slot, row=bool(from_row)))
            drop.append(int(np.count_nonzero(~keep)))
            raise Done

    class Cells:
        def cell(self, key, layers):
            if tuple(key) not in scene.keys:
                raise KeyError(key)
            i = scene.keys.index(tuple(key))
            k = scene.keys[i]
            result = {l: scene.layers[l][i] for l in layers if l in scene.layers}
            if 'canopy' in layers:
                raster = scene.raster.canopy(k)
                lat, lon, _ = scene.frame.enu_to_geodetic(np.array([-42., 298.]), np.array([-42., 298.]), 0.)
                x, y = vegetation._to3857(lon, lat)
                left, right = np.floor((x - raster.x0) / raster.dx).astype(int)
                top, bottom = np.floor((raster.y0 - y[::-1]) / raster.dy).astype(int)
                left, top = max(0, left), max(0, top)
                result.update(canopy=replace(raster, data=raster.data[top:bottom, left:right].copy(),
                                             x0=raster.x0 + left*raster.dx, y0=raster.y0 - top*raster.dy),
                              landcover=scene.cover[i])
            return SimpleNamespace(layers=result, bounds=k.bounds(), key=k)

    obs = Observer(Cells())
    obs.surface = scene
    with ExitStack() as stack:
        if force:
            stack.enter_context(patch.object(natural, 'TREES', True))
            if hasattr(natural, 'FR_MAPPED'):
                stack.enter_context(patch.object(natural, 'FR_MAPPED', True))
        for k in scene.keys:
            try:
                obs._build(k.x, k.y)
            except Done:
                continue
            raise RuntimeError('tree pass missing for ' + str(k))
    return dict(active=True, points=points, dropped_canopy=sum(drop))


def forest_segment(row):
    """Undo planted shrub yaw randomisation. Rounding can affect an isolated azimuth."""
    group, x, y, z, yaw, _, height = row[:7]
    c = np.array([x, y])
    if group == fences.G_HEDGE:
        seed = (round(x * 16) * 73856093) ^ (round(y * 16) * 19349663)
        angle = math.radians(yaw - seed % 360)
        v = np.array([math.cos(angle), math.sin(angle)]) * fences.HEDGE_STEP_M
        style, width = 'hedge', 2 * height * fences.HEDGE_CROWN_PER_M
    elif group.startswith('fr_fence_'):
        style = group[len('fr_fence_'):]
        v = fences._row_basis(row)[0, :2] * fences.PANEL_M * height / fences.FR_HEIGHTS[style]
        width = 2*fences.FR_PANEL_HALF_M
    else:
        return None
    return dict(style=style, height=height, width=width, a=[*(c-v/2), z], b=[*(c+v/2), z])


def kind(p):
    if p['style'] in ('trim', 'wild', 'hedge'):
        return 'hedge'
    return 'wall' if p['style'] in ('brick', 'limestone', 'render', 'dark_stone') else 'fence'


def poly_area(xy):
    x, y = np.asarray(xy)[:, :2].T
    return abs(float(x @ np.roll(y, 1) - y @ np.roll(x, 1))) / 2


def extract(rec):
    unknown = Counter()
    panels = [dict(p, group='mapped') for p in rec['panels']]
    for group, rows in (('front', rec['captured']['front']), ('rear', rec['captured']['rear']),
                        ('mapped', rec['rows'])):
        for row in rows:
            segment = forest_segment(row)
            if segment:
                panels.append(dict(segment, group=group))
            elif inside(row[1:3]):
                unknown[row[0]] += 1
    outlines = [streetfront._walk_outline(w) for w in rec['walks'] if not w.get('median') and 'disc' not in w]
    drive_lines = [(xy[:, :2], spec.width / 2) for _, spec, xy, *_ in rec['mapped']]
    drive_lines += [(np.asarray(ch['n'])[:, :2], ch['w'] / 2) for ch in rec['drives'] if ch.get('w')]
    return dict(crossings=[(c['a'], c['b'], c['w']) for c in rec['crossings']], panels=panels, gardens=[g.poly for g in rec['captured']['gardens']], extras=unknown, walks=outlines,
                drives=drive_lines, buildings=[buildings.drawn_ring(s) for s, *_ in rec['items']],
                roads=[(xy[:, :2], spec.width/2, spec.cls) for _, spec, xy, *_ in rec['near']])


def to_way(frame, ident, line, barrier):
    lat, lon, _ = frame.enu_to_geodetic(*np.asarray(line).T, 0.)
    return dict(type='way', id=ident, tags={'barrier': barrier},
                geometry=[dict(lat=a, lon=b) for a, b in zip(lat, lon)])


def restrictions(doc):
    return {'w' + str(m['ref']) for o in doc['elements'] for m in o.get('members', []) if m['type'] == 'way'}


def selection(scene, doc):
    all_barriers = [o for o in scene.source if boundary(o)]
    restricted = restrictions(doc)
    blocked = {o['fid'] for o in all_barriers if o['src'] in restricted}
    eligible = [o for o in all_barriers if o['fid'] not in blocked]
    spans = [(o, xy) for o in eligible for xy in intersect(o['xy'])]
    if not spans:
        return []
    # Select a complete, genuinely linear component closest to centre, before either model is measured.
    def priority(pair):
        o, line = pair
        straight = np.linalg.norm(line[0]-line[-1])
        return (straight < 6 or straight < .93*length(line), np.linalg.norm(line.mean(0)-128), o['fid'])

    seed = min(spans, key=priority)[0]
    edge = {seed['fid']}
    # Include aliases and collinear immediately connected fragments, never branches at corners.
    changed = True
    while changed:
        changed = False
        ends = [(a, (a-b)/max(np.linalg.norm(a-b), .001)) for o in eligible if o['fid'] in edge
                for a, b in ((o['xy'][0], o['xy'][1]), (o['xy'][-1], o['xy'][-2]))]
        for o in eligible:
            if o['fid'] in edge or o['kind'] != seed['kind']:
                continue
            p = o['xy']
            joined = any(np.linalg.norm(a-x) < .05 and np.dot(unit, x-y) < -.98*np.linalg.norm(x-y)
                         for x, y in ((p[0], p[1]), (p[-1], p[-2])) for a, unit in ends)
            if joined:
                edge.add(o['fid'])
                changed = True
    return [('edge', edge), ('block', {o['fid'] for o in eligible})]


def length(xy):
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def panel_line(p):
    return np.asarray([p['a'][:2], p['b'][:2]], float)


def evaluate(scene, hidden, result):
    # Hold complete features out of both generator passes. Only the scorer can access the answer key.
    known = [(o, xy) for o in scene.source if boundary(o) for xy in intersect(o['xy']) if length(xy) > .01]
    doc = dict(elements=[to_way(scene.frame, i, xy, o['kind']) for i, (o, xy) in enumerate(known)])
    keys = {'way/' + str(i) for i, (o, xy) in enumerate(known) if o['fid'] in hidden}
    blind_review.hide(doc, keys)
    guessed = [(p, xy) for p in result['panels'] if p['group'] != 'mapped' for xy in intersect(panel_line(p))]
    guesses = dict(elements=[to_way(scene.frame, -(i+1), xy, kind(p)) for i, (p, xy) in enumerate(guessed)])
    return blind_review.review(doc, keys, guesses)


def capture(reader, cache, row, raw, work, repeat):
    import gzip

    name = row['id']
    source = {}
    if name.startswith('G'):
        original = source_osm(row, raw/'district.json')
        source = raw/(name+'.json')
        if not source.exists():
            source.write_text(pack(original), encoding='utf-8')
        if not source.with_suffix('').exists():
            block_profile.run(source, source.with_suffix(''))
        if json.loads(source.read_bytes()) != original:
            raise ValueError('OSM protected input changed')
    else:
        original = {'elements': []}
    summary = {}
    scene = Scene(cache, reader, row)
    hidden_sets = selection(scene, original)
    results = []
    for mode, hidden in [('full', set()), *hidden_sets] + ([('warm', set()), ('reverse', set()),
                                                           ('return', set())] if repeat else []):
        if mode != 'full':
            scene = Scene(cache, reader, row, mode == 'reverse')
        before = time.perf_counter()
        with roadrecovery.scope(name) as omissions:
            result = extract(scene.replay(hidden))
        elapsed = round((time.perf_counter() - before)*1000, 1)
        result['trees'] = mapped_trees(scene) if not hidden else {}
        fingerprint = sorted(pack(dict(item)) for item in result['panels'])
        fingerprint += sorted(pack(item) for item in result['gardens'])
        fingerprint += sorted(pack(item) for item in result['trees'].get('points', []))
        digest = hashlib.sha256(''.join(fingerprint).encode()).hexdigest()
        case = dict(mode=mode, sha256=digest, milliseconds=elapsed, omissions=omissions,
                    houses=len(result['buildings']), yards=len(result['gardens']),
                    mapped=sum(p['group'] == 'mapped' for p in result['panels']),
                    procedural=sum(p['group'] != 'mapped' for p in result['panels']),
                    trees=len(result['trees'].get('points', [])))
        if hidden:
            case.update(hidden=sorted(hidden), score=evaluate(scene, hidden, result))
        results.append(case)
        if mode == 'full':
            summary.update(data=result, source=scene.source, keys=list(map(str, scene.keys)))
        elif hidden:
            summary[mode] = result['panels']
        print(name, mode, digest[:10], elapsed, len(result['panels']), len(omissions), flush=True)
    summary['runs'] = results
    work.mkdir(parents=True, exist_ok=True)
    with gzip.open(work/(name+'.json.gz'), 'wt', encoding='utf-8') as out:
        out.write(pack(summary))

def stones(reader, cache, row, work):
    """Run the separate terrain masonry path with the same graded road context."""
    import gzip
    scene = Scene(cache, reader, row)
    lookup = dict(zip(scene.keys, scene.layers['infrastructure']))
    sections = []
    if any(o['kind'] in ('wall','retaining_wall') for o in scene.source):
        near = []
        extra = {}
        if 'walks' in inspect.signature(fences.stone_walls).parameters:
            rec = scene.replay()
            near = rec['near']
            extra.update(walks=rec['walks'], drives=extract(rec)['drives'])
        else:
            roads.build_tile(scene.frame, 0, 0, scene.layers['roads'], scene.graded, scene.urban, country='FR',
                             mph=False, roads_out=near, ground=scene.ground)
        walls = fences.stone_walls(scene.frame, lookup.get, BOX, scene.graded, roads=near, country='FR',
                                   ground=lambda xy: scene.ground(*xy.T), **extra)
        for w in walls:
            axis = w['base'] - w['toward']*w['thick'][:, None]/2
            z = scene.ground(*axis.T)
            for i, (a, b) in enumerate(zip(axis, axis[1:])):
                sections.append(dict(group='mapped', style='stone', a=[*a, z[i]], b=[*b, z[i+1]],
                                     height=float(np.mean(w['top'][i:i+2]-z[i:i+2])), width=float(w['thick'][i])))
    with gzip.open(work/(row['id']+'.stone.gz'), 'wt') as out:
        out.write(pack(sections))
    print(row['id'], 'masonry', len(sections), flush=True)


def download(args, rows):
    """Explicitly hydrate just the pinned cells before either offline build."""
    import overture

    root = args.root
    cache = root / 'cache'
    (cache / 'dem').mkdir(parents=True, exist_ok=True)
    (root / 'canonical').mkdir(exist_ok=True)
    fetcher = netfetch.Fetcher()
    reader = pmtiles.Reader(str(cache), fetcher, release=RELEASE)
    exact = overture.Reader(str(root / 'canonical'), fetcher, release=RELEASE)
    rasters = maprasters.Rasters(str(cache), fetcher)
    try:
        for row in rows:
            for k in frame_keys(row)[1]:
                for l in ('buildings', 'roads', 'infrastructure'):
                    map_tile(reader, l, k)
                fetch_dem(cache, fetcher, k)
                rasters.canopy(k)
                rasters.worldcover(k)
                if row['split'] in ('reference', 'held'):
                    entry = root / 'canonical' / f'infrastructure-{k.z}-{k.x}-{k.y}.npz'
                    if not entry.is_file():
                        f, _ = exact.query('infrastructure', k)
                        np.savez_compressed(entry, **f.to_arrays(''))
    finally:
        exact.close()
        reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Study root with evidence/, raw/, canonical/ and cache/')
    parser.add_argument('label', choices=['before', 'after'])
    parser.add_argument('ids', nargs='*')
    parser.add_argument('--fetch', action='store_true', help='Hydrate source cache and exit')
    parser.add_argument('--masonry', action='store_true', help='Run the separate masonry stage')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    root = args.root
    rows = [r for name in ('blocks', 'supplement')
            for r in roster(root / 'evidence' / (name+'.csv'), args.ids)]
    if not rows:
        parser.error('no matching centres')
    if args.fetch:
        download(args, rows)
        return
    cache = root / 'cache'
    fetcher = netfetch.Fetcher(offline=True)
    regionaldata.configure(str(cache), fetcher)
    reader = pmtiles.Reader(str(cache), fetcher, release=RELEASE)
    reader.canonical = root / 'canonical'
    try:
        for row in rows:
            if args.masonry:
                stones(reader, cache, row, root / args.label)
                continue
            if args.resume and (root / args.label / (row['id']+'.json.gz')).is_file():
                continue
            repeat = row['split'] in ('reference', 'held')
            if repeat:
                for k in frame_keys(row)[1]:
                    if not (reader.canonical / f'infrastructure-{k.z}-{k.x}-{k.y}.npz').exists():
                        raise FileNotFoundError(f'Canonical infrastructure cell missing {k}')
            capture(reader, cache, row, root/'raw', root/args.label, repeat)
    finally:
        reader.close()


if __name__ == '__main__':
    main()

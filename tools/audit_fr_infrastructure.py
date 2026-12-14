"""Replay generated French motorway tiles and audit their protection, paint and signs.

    python tools/audit_fr_infrastructure.py --at 45.09877 1.51877 --radius 200 \
        --cache MAP_CACHE --release 2026-11-18.0 --out roads.json --geojson roads.geojson
    python tools/audit_fr_infrastructure.py --bbox 3.016 44.13 3.032 44.14 \
        --cache MAP_CACHE --signs signs.json --out roads.json

Use --motorway-corridor with --bbox to follow mapped motorway and trunk
segments, including ramps, instead of processing an entire rectangular grid.
The selection covers whole intersecting road tiles, each built once. --at and
--signs are repeatable. Supply --generated JSON from audit_fr_decisions.py
for sign validation. No downloads unless --fetch is set. Timings are offline
generation measurements, excluding the client renderer and physics engine.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'server'), str(ROOT / 'tools')]
import audit_fr_decisions as decisions  # noqa: E402

COLOURS = {'mapped': '#045c85', 'inferred': '#00875f', 'structure': '#6553ac',
           'marker_only': '#298fb3', 'exception': '#cf8306', 'unresolved': '#d42d35'}


def totals(rows):
    """Keep unresolved metres in the denominator and exclude explicit exceptions."""
    counts = Counter(r['status'] for r in rows)
    lengths = {status: round(math.fsum(r['length_m'] for r in rows if r['status'] == status), 2)
               for status in COLOURS}
    protected = round(sum(lengths[s] for s in ('mapped', 'inferred', 'structure')), 2)
    required = round(protected + lengths['unresolved'] + lengths['marker_only'], 2)
    roadside, review = Counter(), Counter()
    for r in rows:
        roadside[r['roadside']] += r['length_m']
        if r.get('review_exception'):
            review[r['reason']] += r['length_m']
    return dict(intervals=len(rows), counts=counts, median_m=lengths, protected_m=protected,
                required_m=required, marker_only_m=lengths['marker_only'], unresolved_m=lengths['unresolved'],
                protected_pct=round(100 * protected / required, 2) if required else None,
                roadside_m={k: round(d, 2) for k, d in sorted(roadside.items())},
                review_exception_m={k: round(d, 2) for k, d in sorted(review.items())},
                issues=Counter(issue for r in rows for issue in r['issues']))


def overlay(rows):
    for row in rows:
        fields = {k: v for k, v in row.items() if k not in ('start', 'end')}
        fields.update(stroke=COLOURS[row['status']], issues=', '.join(row['issues']), role='interval')
        yield dict(type='Feature', properties=fields,
                   geometry=dict(type='LineString', coordinates=[row['start'], row['end']]))


def selection(sites, radius, bbox):
    import geotiles
    owners = defaultdict(list)
    for index, (lat, lon) in enumerate(sites):
        for x, y, _ in geotiles.tiles_near(geotiles.WorldFrame(lat, lon), 0., 0., radius, exact=True):
            owners[x, y].append(index)
    if bbox:
        w, s, e, n = bbox
        x0, y0 = geotiles.tile_of(n, w)
        x1, y1 = geotiles.tile_of(s, e)
        for x in range(min(x0, x1), max(x0, x1)+1):
            for y in range(min(y0, y1), max(y0, y1)+1):
                owners[x, y].append(len(sites))
    return owners


def motorway_corridor(md, bbox):
    """Select tiles along both carriageways plus a halo for laterally owned barriers.

    Filter source roads *only* for choosing owners. Build each selected tile with
    all its roads, infrastructure and neighbours, including non-motorway accesses.
    The report measures the whole selected tiles, including their end overhang.
    """
    import geotiles
    import mapcells

    w, s, e, n = bbox
    fields = ('class', 'subclass', 'name', 'src_dataset', 'src_record', 'lane_osm_way', 'lane_count',
              'lane_source', 'osm_highway', 'osm_lanes', 'osm_lanes_forward', 'osm_lanes_backward',
              'osm_width', 'osm_oneway', 'osm_divider', 'osm_placement', 'osm_layer', 'osm_maxspeed')
    records, tiles = {}, set()
    # Sample the entire segment, even with source vertices outside the box.
    # The 30 m halo includes the centre of a 38 m reservation and sampling error.
    scale = np.array([111320. * math.cos(math.radians((s+n)/2.)), 111320.])
    for key in mapcells.cells_for_bbox(s, w, n, e):
        f = md.cell(key, layers=('roads',), kind='demand').layers['roads']
        for i, fid in enumerate(f.ids):
            if f.attrs['class'][i] not in ('motorway', 'trunk'):
                continue
            for part in f.parts(i):
                for line in part:
                    for p, q in zip(line, line[1:]):
                        if min(p[0], q[0]) > e or max(p[0], q[0]) < w or min(p[1], q[1]) > n or max(p[1], q[1]) < s:
                            continue
                        k = 2 + int(np.linalg.norm((p[:2]-q[:2])*scale)/8.)
                        lon, lat = np.linspace(p[:2], q[:2], k).T
                        # Keep both ends of a tiny crossing even if it falls between samples.
                        keep = ((w-8/scale[0] <= lon) & (lon <= e+8/scale[0]) &
                                (s-8/scale[1] <= lat) & (lat <= n+8/scale[1]))
                        if not keep.any():
                            continue
                        if str(fid) not in records:
                            records[str(fid)] = {k: str(f.attrs[k][i]) for k in fields if k in f.attrs
                                                 and str(f.attrs[k][i]) not in ('None', 'nan', '')}
                        off = np.array([-30., 0., 30.])
                        x, y = np.broadcast_arrays(lon[keep, None, None]+off/scale[0],
                                                   lat[keep, None, None]+off[:, None]/scale[1])
                        tx, ty = geotiles.tile_of(y, x)
                        tiles.update(zip(tx.ravel().tolist(), ty.ravel().tolist()))
    return sorted(tiles), records


def read_signs(paths, release):
    rows = {}
    for path in paths:
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('mode') != 'generated':
            raise ValueError(f'{path} is a source inventory. Run audit_fr_decisions.py --generated first.')
        if data['release'] != release:
            raise ValueError(f'{path} uses a different Overture release')
        if data.get('catalogue'):
            from frdecisiondata import version
            if data['catalogue'] != version():
                raise ValueError(f'{path} uses a different motorway decision catalogue')
        for row in data['decisions']:
            if rows.setdefault((row['id'], row.get('way')), row) != row:
                raise ValueError(f'Conflicting sign replays for decision {row["id"]}')
    return [rows[k] for k in sorted(rows)]


def build_site(md, terrain, lat, lon):
    """Share the DEM grader and complete bridge/tunnel chains for a group of adjacent tiles."""
    import earthd
    import geodesy
    import geotiles
    import grading
    import roads

    @lru_cache(maxsize=24)
    def cell(k):
        return md.cell(k, layers=('roads',), kind='demand').layers.get('roads')

    @lru_cache(maxsize=24)
    def infra(k):
        return md.cell(k, layers=('infrastructure',), kind='demand').layers.get('infrastructure')

    def raw(la, lo):
        return terrain.sample(la, lo, grading.PROFILE_ZOOM)

    frame = geotiles.WorldFrame(lat, lon)
    q = earthd.survey_q(geodesy.EnuFrame(lat, lon), terrain)
    grader = grading.Grader(frame, md, raw)
    grader.tunnel_raw, grader.dem = raw, terrain

    def elev(la, lo):
        return grader.apply(la, lo, raw(la, lo) + grading.terrain_bumps(la, lo, grader), grading.ROAD_LIFT)

    return (cell, infra, elev, q, roads.ChainStore(roads.BridgeProfiles, cell, elev),
            roads.ChainStore(roads.TunnelProfiles, cell, elev))


def barrier_payload(rows):
    """The UTF-8 guardrails member of a roads.write_tile JSON manifest in isolation."""
    if not rows:
        return b''
    import guardrails
    data = dict(guardrails=dict(items=rows, groups=list(guardrails.groups_for(rows))))
    return json.dumps(data, separators=(',', ':'), allow_nan=False).encode('utf-8')


@dataclass
class Delivery:
    tile: object
    roads: list
    decks: list
    barriers: tuple
    chunks: list
    tunnels: list
    custom: list
    parapets: list
    marks: object = ()
    markers: tuple = ()

    def contribute(self, target, barriers, custom, parapets, markers=None):
        """Rebase neighbouring barrier centres and rotations into the inspected tile's ENU frame."""
        source = self.tile.frame
        rotation = source.rot @ target.frame.rot.T
        origin = (source.origin - target.frame.origin) @ target.frame.rot.T
        x0, y0, x1, y1 = target.box

        # Include medians beside the road centre and both edges of unusually wide carriageways.
        def inside(p):
            return (p[:,0] >= x0-40) & (p[:,0] <= x1+40) & (p[:,1] >= y0-40) & (p[:,1] <= y1+40)

        for src, dst in zip(self.barriers, barriers):
            if not src:
                continue
            rows = np.asarray(src, dtype=float).copy()
            rows[:,1:4] = rows[:,1:4] @ rotation + origin
            rows = rows[inside(rows[:,1:4])]
            rows[:,8:17] = (rows[:,8:17].reshape(-1,3) @ rotation).reshape(-1,9)
            dst.extend(rows.tolist())
        if markers is not None and self.markers:
            xyz = np.asarray([r[1:4] for r in self.markers]) @ rotation + origin
            markers.extend(xyz[inside(xyz)])
        for r in self.custom:
            line = np.asarray(r['n']) @ rotation + origin
            if inside(line).any():
                custom.append(dict(r, n=line))
        from fr_corridor_checks import parapet_axis
        for r in self.parapets:
            line = np.c_[parapet_axis(r), r['z']] @ rotation + origin
            if inside(line).any():
                parapets.append(dict(line=line[:,:2], z=line[:,2]))

    def check(self, neighbours, signs):
        from fr_corridor_checks import inspect_tile
        barriers = [list(rows) for rows in self.barriers]
        custom, parapets = list(self.custom), list(self.parapets)
        markers = [r[1:4] for r in self.markers]
        for other in neighbours:
            other.contribute(self.tile, barriers, custom, parapets, markers)
        rows = inspect_tile(self.tile.frame, self.tile.box, self.roads, self.decks, *barriers,
                            self.chunks, self.marks, signs, tunnel_parts=self.tunnels, custom=custom,
                            parapets=parapets, markers=markers)
        for row in rows:
            row['tile'] = self.tile.key
        return rows


def enrich_refs(md, tile, rows):
    """Optional Overture enrichment scoped to the source way or its actual lane section."""
    import frrouteinfo
    import roads
    needed = {}
    for row in rows:
        if row.get('ref'):
            continue
        fid = row['fid']
        section = frrouteinfo.SECTION.fullmatch(fid)
        if section:
            parent, a, b = section.groups()
            needed[fid] = parent, int(a)/1e9, int(b)/1e9
        else:
            needed[fid] = fid, 0., 1.
    if needed:
        layers = (md.cell(key, layers=('road_routes',), kind='demand').layers.get('road_routes')
                  for key in roads.cells_of_tile(tile.frame, tile, None))
        memberships = frrouteinfo._memberships(layers, {parent for parent, _, _ in needed.values()})
        refs = {fid: frrouteinfo._refs(memberships[parent], a, b) for fid, (parent, a, b) in needed.items()}
        for row in rows:
            if not row.get('ref') and refs.get(row['fid']):
                row.update(ref=refs[row['fid']], ref_source='road_routes')


def road_geometry(md, site, tile):
    """Replay common road and bridge inputs for the protection and connectivity audits."""
    from types import SimpleNamespace
    import countrybounds
    import frbridgerails
    import furniture
    import roadmesh
    import roads
    import roadsurf3

    frame, box = tile.frame, tile.box
    if countrybounds.bundled().at(frame.lat0, frame.lon0) != 'FR':
        raise ValueError('Outside France or missing regional country data')
    cell, infra, elev, q, bs, ts = site
    cells = [c for k in roads.cells_of_tile(frame, tile, None) if (c := cell(k)) is not None]
    bridges, tunnels = roads.ChainView(bs, frame), roads.ChainView(ts, frame)
    x0, y0, x1, y1 = box

    def expanded(m):
        return x0-m, y0-m, x1+m, y1+m

    def drawn(la, lo):
        return roads.block_arch_raise(tunnels, cell, frame, la, lo, elev(la, lo), expanded(8.), elev,
                                      bridges=lambda: bridges)

    def ground(xy):
        return roadmesh.drawn_ground(frame, drawn, xy, q)

    ctx, cover, near, marks, widened = [], [], [], [], []
    gore, walls, walks, drives = [], [], [], []
    v3 = dict(cell_fn=cell, signal_fn=lambda keys: furniture.signals_for(md, frame, keys)) if roadsurf3.ON else None
    chunks = roads.build_tile(frame, tile, None, cells, elev, bridges=bridges, tunnels=tunnels, country='FR',
                              mph=False, deck_context=ctx, terrain_paint=True, cover_out=cover, roads_out=near,
                              driveways_out=drives, walks=walks, walls=walls, ground=lambda x, y: ground(np.c_[x, y]), sheet_marks=marks,
                              median_clearance_out=widened, gore_planners=gore, v3=v3)
    deck_parts = list(bridges.parts(cells, expanded(10.)))
    tunnel_parts = list(tunnels.parts(cells, box))
    pad_parts = roads.shifted_parts(list(bridges.parts(cells, expanded(40.))),
                                    roads.deck_shift_fn(frame, cells, None, None, False))
    pads = [] if any(c.get('rs_face') for c in chunks) else roads.deck_pads(
        [(fid, sp, xy, z) for fid, sp, xy, z, _ in pad_parts], near, box, bridges._ground, own=False, skip=marks)
    parapets = roadmesh.parapet_runs(chunks, ctx, ground=cover, pads=pads)
    frbridgerails.plan(frame, box, parapets, deck_parts)
    return SimpleNamespace(cells=cells, bridges=bridges, chunks=chunks, ctx=ctx, cover=cover, near=near,
                           marks=marks, widened=widened, walks=walks, gore=gore, walls=walls, drives=drives, ground=ground, drawn=drawn,
                           deck_parts=deck_parts, tunnel_parts=tunnel_parts, pads=pads, parapets=parapets)


def tile_rows(md, site, tile):
    """Use the road worker's generated lanes, tunnel lining, parapet cuts and localized Forest rows."""
    import blockworker
    import droprails
    import euguardrails
    import frmedians
    import guardrails
    import medianbarriers
    import medians
    import roadmesh

    started, cpu = time.perf_counter(), time.process_time()
    frame, box = tile.frame, tile.box
    _, infra, elev, q, _, _ = site
    scene = road_geometry(md, site, tile)
    near, deck_parts, tunnel_parts = scene.near, scene.deck_parts, scene.tunnel_parts
    parapets, marks, chunks, ground = scene.parapets, scene.marks, scene.chunks, scene.ground
    bridges, drives, walls, widened = scene.bridges, scene.drives, scene.walls, scene.widened
    gore, walks = scene.gore, scene.walks
    decks = [dict(n=np.column_stack((xy, z)), w=sp.width) for _, sp, xy, z, _ in deck_parts]
    floors = [ch for ch in chunks if ch.get('tunnel') and ch.get('deck')]
    paved = [(np.asarray(c['n']), c['w']/2.) for c in drives if isinstance(c, dict) and 'n' in c and 'w' in c]
    road_end = time.perf_counter()
    # Capture provenance before country-specific material substitution. Only count rows
    # that actually survived ownership, SOS cuts and custom median suppression.
    halo, source = [], set()
    extend = euguardrails.extend

    def capture(frame, roads, box, elev, mapped, *args, **kwargs):
        source.update(tuple(r[1:4]) for r in mapped)
        return extend(frame, roads, box, elev, mapped, *args, **kwargs)

    with patch.object(euguardrails, 'extend', capture):
        rails = guardrails.forest_rows(frame, infra, box, elev, decks=decks, parapets=parapets,
                                       bridge_rails=roadmesh.BRIDGE_RAILS, roads=near, mapped_halo_out=halo,
                                       gore_planners=gore, gore_pavement=paved, french_ground=ground,
                                       roadside=dict(walls=walls, walks=walks, tunnels=floors, widened=widened, drives=paved))
    _, custom = medianbarriers.tile(md, frame, tile, None, elev)
    rails = medianbarriers.mapped_rows(rails, custom)
    mapped, outer = [], []
    for r in rails:
        (mapped if tuple(r[1:4]) in source else outer).append(r)
    rail_end = time.perf_counter()
    # Same functions as blockworker._median_rows, without its swallowed exception path.
    replacement_checks = []
    median = frmedians.localize(frame, medians.tile_rows(frame, near, box, elev, False, 'FR', rails+halo,
                                                       deck_parts, custom, widened, french_ground=ground,
                                                       diagnostics=replacement_checks), widened=widened)
    median_end = time.perf_counter()
    stone = droprails.stone_enabled('FR')
    _, wall_context = blockworker._stone_walls(frame, infra, box, elev, near, 'FR', tile, None, stone,
                                               decks=decks, bridges=bridges, ground=ground)
    if stone:
        walls = droprails.prefer_mapped_parapets(walls, wall_context)
    drops = blockworker._drop_rows(frame, near, box, elev, rails+median+halo, tile, None, decks,
                                   stone_out=[] if stone else None, walls=walls+wall_context, drives=paved, french_ground=ground)
    outer.extend(drops)
    barrier_end = time.perf_counter()
    import frmedianmarkers
    markers = frmedianmarkers.tile_rows(frame, near, box, ground, rails+median+drops+halo, decks=deck_parts,
                                         bands=getattr(elev, 'content_bands', None), custom=custom, widened=widened,
                                         paved=paved, walls=walls+wall_context)
    marker_end = time.perf_counter()
    payload = barrier_payload(rails + median + drops)
    packed = time.perf_counter()
    delivery = Delivery(tile, near, deck_parts, (mapped, outer, median),
                        [c for c in chunks if c.get('tunnel') or c['m'].startswith('line_')],
                        tunnel_parts, custom, parapets, marks, tuple(markers))
    end = time.perf_counter()
    counts = dict(median_j11=len(markers), marker_json_bytes=len(json.dumps(markers)) if markers else 0,
                  forest_json_bytes=len(payload), mapped=len(mapped), inferred_median=len(median), outer=len(outer), drop=len(drops),
                  custom_runs=len(custom), deck_parapet_runs=len(parapets), tunnel_floor_chunks=len(floors),
                  marking_chunks=sum(c['m'].startswith('line_') for c in chunks))
    seconds = dict(roads=road_end-started, guardrails=rail_end-road_end, medians=median_end-rail_end,
                   drops=barrier_end-median_end, markers=marker_end-barrier_end, pack=packed-marker_end, audit=end-packed,
                   total=end-started, cpu=time.process_time()-cpu)
    return delivery, dict(tile=tile.key, counts=counts, median_j11=markers, quantum_m=q, replacement_checks=replacement_checks,
                           milliseconds={k: round(v*1000., 2) for k, v in seconds.items()})


def replay(md, terrain, sites, radius, bbox, signs, routes=False, corridor=False):
    import geotiles
    sources = {}
    if corridor:
        tiles, sources = motorway_corridor(md, bbox)
        owners = {k: [0] for k in tiles}
    else:
        owners = selection(sites, radius, bbox)
    starts = list(sites)
    if bbox:
        w, s, e, n = bbox
        starts.append(((s+n)/2., (w+e)/2.))
    rows, tiles, failures = [], [], []

    @lru_cache(maxsize=2)
    def site(index):
        return build_site(md, terrain, *starts[index])

    def fail(xy, error):
        key = geotiles.GeoBox(*xy).key
        failures.append(dict(tile=key, sites=owners[xy], error=type(error).__name__, message=str(error)[:400]))
        print(f'{key} failed: {error}', file=sys.stderr, flush=True)

    # Column sweep. Wait for selected neighbours before measuring an interval.
    # Retire the geometry once the last neighbour has been checked.
    order = sorted(owners)
    ordinal = {xy: i for i, xy in enumerate(order)}
    adjacent = {k: [(x, y) for x in range(k[0]-1, k[0]+2) for y in range(k[1]-1, k[1]+2)
                   if (x, y) in owners and (x, y) != k] for k in order}
    ready = {k: max(ordinal[p] for p in [k, *adjacent[k]]) for k in order}
    inspect, retire, active = defaultdict(list), defaultdict(list), {}
    for k in order:
        inspect[ready[k]].append(k)
        retire[max(ready[p] for p in [k, *adjacent[k]])].append(k)
    for i, xy in enumerate(order):
        try:
            active[xy] = tile_rows(md, site(owners[xy][0]), geotiles.GeoBox(*xy))
        except Exception as error:
            fail(xy, error)
        for k in inspect[i]:
            if k not in active:
                continue
            delivery, metrics = active[k]
            start, cpu = time.perf_counter(), time.process_time()
            neighbours = [active[p][0] for p in adjacent[k] if p in active]
            try:
                intervals = delivery.check(neighbours, signs)
            except Exception as error:
                fail(k, error)
                continue
            if routes:
                try:
                    enrich_refs(md, delivery.tile, intervals)
                except Exception as error:
                    # The optional road_routes layer can be absent from an offline cache.
                    metrics['route_warning'] = f'{type(error).__name__} {error}'[:400]
            timings = metrics['milliseconds']
            elapsed = (time.perf_counter() - start)*1000.
            for name in ('total', 'audit'):
                timings[name] = round(timings[name]+elapsed, 2)
            timings['cpu'] = round(timings['cpu']+(time.process_time()-cpu)*1000., 2)
            rows.extend(intervals)
            tiles.append(dict(metrics, sites=owners[k], neighbours=len(neighbours)))
            print(f'{metrics["tile"]} {len(intervals)} intervals, {metrics["counts"]["inferred_median"]} median items',
                  file=sys.stderr, flush=True)
        for k in retire[i]:
            active.pop(k, None)
    counts = Counter()
    for tile in tiles:
        counts.update(tile['counts'])
    return dict(tiles=tiles, intervals=rows, failures=failures, requested_tiles=len(owners), counts=counts,
                corridor_sources=sources,
                summary={k: totals([r for r in rows if r['category'] == k]) for k in 'ABC'})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--at', nargs=2, action='append', metavar=('LAT', 'LON'), type=float, default=[])
    ap.add_argument('--radius', type=float, default=200., help='search radius in metres around each --at')
    ap.add_argument('--bbox', nargs=4, type=float, metavar=('WEST', 'SOUTH', 'EAST', 'NORTH'))
    ap.add_argument('--cache', required=True, type=Path, help='map store, including its dem directory')
    ap.add_argument('--release', help='Overture release matching the cache')
    ap.add_argument('--fetch', action='store_true', help='allow downloading missing map or elevation inputs')
    ap.add_argument('--motorway-corridor', action='store_true', help='select tiles along trunk/motorway roads in --bbox')
    ap.add_argument('--routes', action='store_true', help='fill missing refs using Overture road_routes')
    ap.add_argument('--signs', action='append', type=Path, default=[], help='generated sign report')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--geojson', type=Path, help='optional line and decision overlay')
    args = ap.parse_args(argv)
    if args.motorway_corridor and (args.at or not args.bbox):
        ap.error('--motorway-corridor requires --bbox alone')
    if not (args.at or args.bbox):
        ap.error('specify --at or --bbox')
    if not math.isfinite(args.radius) or args.radius < 0:
        ap.error('radius must be non-negative')
    if any(not (-85 <= lat <= 85 and -180 <= lon <= 180) for lat, lon in args.at):
        ap.error('invalid --at latitude/longitude')
    if args.bbox:
        w, s, e, n = args.bbox
        if not (-180 <= w < e <= 180 and -85 <= s < n <= 85):
            ap.error('invalid --bbox west/south/east/north bounds')
    os.environ.update(BNE_FR_ROADS='on', BNE_EU_ROAD_DETAILS='on')
    import dem
    import mapdata
    import netfetch
    import roadsurf3
    md = mapdata.MapData(str(args.cache), release=args.release, use_switch=True,
                         fetcher=netfetch.Fetcher(offline=not args.fetch))
    try:
        signs = read_signs(args.signs, md.release)
        terrain = dem.Dem(str(args.cache / 'dem'), fetcher=md.fetcher)
        report = replay(md, terrain, args.at, args.radius, args.bbox, signs, args.routes, args.motorway_corridor)
        report.update(release=md.release, sites=args.at, radius_m=args.radius, bbox=args.bbox,
                      dem_stats=terrain.stats_snapshot(), routes=args.routes,
                      road_surface_v3=roadsurf3.ON, decisions=signs, license='© OpenStreetMap contributors, ODbL 1.0',
                      scope='Offline geometry and pre-streaming Forest rows on full selected geotiles')
    finally:
        md.close()
    args.out.write_text(json.dumps(report, ensure_ascii=False, default=decisions.native, allow_nan=False)+'\n',
                        encoding='utf8')
    if args.geojson:
        features = [*overlay(report['intervals']), *decisions.features(signs)]
        data = dict(type='FeatureCollection', features=features, license=report['license'])
        args.geojson.write_text(json.dumps(data, ensure_ascii=False, default=decisions.native, allow_nan=False)+'\n',
                                encoding='utf8')
    print(json.dumps(report['summary'], ensure_ascii=False))
    if report['failures'] or not report['intervals']:
        raise SystemExit('Incomplete replay or no sampled intervals. Inspect failures and tile selection.')


if __name__ == '__main__':
    main()

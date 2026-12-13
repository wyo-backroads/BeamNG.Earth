"""Replay generated French motorway tiles and audit their protection, paint and signs.

    python tools/audit_fr_infrastructure.py --at 45.09877 1.51877 --radius 200 \
        --cache MAP_CACHE --release 2026-11-18.0 --out roads.json --geojson roads.geojson
    python tools/audit_fr_infrastructure.py --bbox 3.016 44.13 3.032 44.14 \
        --cache MAP_CACHE --signs signs.json --out roads.json

The selection covers whole intersecting road tiles, each built once. --at and
--signs are repeatable. Supply --generated JSON from audit_fr_decisions.py
for sign validation. No downloads unless --fetch is set. Timings are offline
generation measurements, excluding the client renderer and physics engine.
"""
import argparse
from collections import Counter, defaultdict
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
import audit_fr_decisions as decisions

COLOURS = {'mapped': '#045c85', 'inferred': '#00875f', 'structure': '#6553ac',
           'exception': '#cf8306', 'unresolved': '#d42d35'}


def totals(rows):
    """Keep unresolved metres in the denominator and exclude explicit exceptions."""
    counts = Counter(r['status'] for r in rows)
    lengths = {status: round(math.fsum(r['length_m'] for r in rows if r['status'] == status), 2)
               for status in COLOURS}
    protected = round(sum(lengths[s] for s in ('mapped', 'inferred', 'structure')), 2)
    required = round(protected + lengths['unresolved'], 2)
    roadside = Counter()
    for r in rows:
        roadside[r['roadside']] += r['length_m']
    return dict(intervals=len(rows), counts=counts, median_m=lengths, protected_m=protected,
                required_m=required, unresolved_m=lengths['unresolved'],
                protected_pct=round(100 * protected / required, 2) if required else None,
                roadside_m={k: round(d, 2) for k, d in sorted(roadside.items())},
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


def tile_rows(md, site, tile, signs):
    """Use the road worker's generated lanes, tunnel lining, parapet cuts and localized Forest rows."""
    import blockworker
    import countrybounds
    import droprails
    import euguardrails
    import frbridgerails
    import frmedians
    import furniture
    import guardrails
    import medianbarriers
    import medians
    import roadmesh
    import roads
    import roadsurf3
    from fr_corridor_checks import inspect_tile

    started, cpu = time.perf_counter(), time.process_time()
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
    median = frmedians.localize(frame, medians.tile_rows(frame, near, box, elev, False, 'FR', rails+halo,
                                                       deck_parts, custom, widened, french_ground=ground))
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
    payload = barrier_payload(rails + median + drops)
    packed = time.perf_counter()
    intervals = inspect_tile(frame, box, near, deck_parts, mapped, outer, median, chunks, marks, signs,
                             tunnel_parts=tunnel_parts, custom=custom, parapets=parapets)
    for row in intervals:
        row['tile'] = tile.key
    end = time.perf_counter()
    counts = dict(forest_json_bytes=len(payload), mapped=len(mapped), inferred_median=len(median), outer=len(outer), drop=len(drops),
                  custom_runs=len(custom), deck_parapet_runs=len(parapets), tunnel_floor_chunks=len(floors),
                  marking_chunks=sum(c['m'].startswith('line_') for c in chunks))
    seconds = dict(roads=road_end-started, guardrails=rail_end-road_end, medians=median_end-rail_end,
                   drops=barrier_end-median_end, pack=packed-barrier_end, audit=end-packed,
                   total=end-started, cpu=time.process_time()-cpu)
    return intervals, dict(tile=tile.key, counts=counts, quantum_m=q,
                           milliseconds={k: round(v*1000., 2) for k, v in seconds.items()})


def replay(md, terrain, sites, radius, bbox, signs):
    import geotiles
    owners = selection(sites, radius, bbox)
    starts = list(sites)
    if bbox:
        w, s, e, n = bbox
        starts.append(((s+n)/2., (w+e)/2.))
    rows, tiles, failures = [], [], []
    for i, position in enumerate(starts):
        # A tile common to two selections belongs to the first input for
        # generation only. All its selectors remain available for analysis.
        site = None
        for xy in sorted(k for k in owners if owners[k][0] == i):
            tile = geotiles.GeoBox(*xy)
            try:
                if site is None:
                    site = build_site(md, terrain, *position)
                intervals, metrics = tile_rows(md, site, tile, signs)
            except Exception as error:
                failures.append(dict(tile=tile.key, sites=owners[xy], error=type(error).__name__,
                                     message=str(error)[:400]))
                print(f'{tile.key} failed: {error}', file=sys.stderr, flush=True)
                continue
            rows.extend(intervals)
            tiles.append(dict(metrics, sites=owners[xy]))
            print(f'{tile.key} {len(intervals)} intervals, {metrics["counts"]["inferred_median"]} median items',
                  file=sys.stderr, flush=True)
    counts = Counter()
    for tile in tiles:
        counts.update(tile['counts'])
    return dict(tiles=tiles, intervals=rows, failures=failures, requested_tiles=len(owners), counts=counts,
                summary={k: totals([r for r in rows if r['category'] == k]) for k in 'ABC'})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--at', nargs=2, action='append', metavar=('LAT', 'LON'), type=float, default=[])
    ap.add_argument('--radius', type=float, default=200., help='search radius in metres around each --at')
    ap.add_argument('--bbox', nargs=4, type=float, metavar=('WEST', 'SOUTH', 'EAST', 'NORTH'))
    ap.add_argument('--cache', required=True, type=Path, help='map store, including its dem directory')
    ap.add_argument('--release', help='Overture release matching the cache')
    ap.add_argument('--fetch', action='store_true', help='allow downloading missing map or elevation inputs')
    ap.add_argument('--signs', action='append', type=Path, default=[], help='generated sign report')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--geojson', type=Path, help='optional line and decision overlay')
    args = ap.parse_args(argv)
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
        report = replay(md, terrain, args.at, args.radius, args.bbox, signs)
        report.update(release=md.release, sites=args.at, radius_m=args.radius, bbox=args.bbox,
                      dem_stats=terrain.stats_snapshot(),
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

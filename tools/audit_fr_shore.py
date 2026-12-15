"""Offline water and graded TerrainBlock comparisons using the frozen French survey.

Run before and after with --tree pointing to the corresponding built server,
then compare. The "known" split repeats 08 at both pitches and two origins.
See docs/FR_CLIFF_SAMPLING.md. No network, map writes or in-engine captures.
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from audit_fr_cliff import grade_roads, read_csv, write_csv


def water_grid(site):
    """Normal z14 cell and neighbour-aware line raster. No bathymetry request."""
    import mapcells
    import seacarve

    key = mapcells.cell_of(site.lat, site.lon)
    cells = {k: SimpleNamespace(layers={'water': site.water(k)}) for k in [key, *key.neighbours()]}

    class Inputs:
        def cell(self, k, **kwargs):
            return cells[mapcells.CellKey(*k)]

        def sample(self, *args):
            try:
                return site.water_dem(*args)
            except Exception as ex:
                self.error = ex
                raise

    class Water(seacarve.SeaCarver):
        polygon = flat = None

        def _bathy(self, *args):
            return None

        def _river_levels(self, m, ox, oy):
            self.polygon, self.origin = m.copy(), (ox, oy)
            result = super()._river_levels(m, ox, oy)
            self.flat = np.isfinite(result) if result is not None else None
            return result

        def _line_runs(self, pts, n, px):
            # Keep the original stations. Only omit distant probes that
            # cannot touch even the padded raster. Its width estimator is
            # capped at 256 px. Include two more stations at each end.
            window = 256 + seacarve.LINE_BANK_M/px + 2*seacarve.LINE_STEP_PX
            for q in super()._line_runs(pts, n, px):
                keep = ((q >= -window) & (q <= n + window)).all(axis=1)
                edges = np.flatnonzero(np.diff(np.r_[False, keep, False]))
                for a, b in edges.reshape(-1, 2):
                    if b-a >= 2:
                        yield q[a:b]

    src = Inputs()
    sc = Water(src, dem=src)
    sc.raster(key.x, key.y)
    if hasattr(src, 'error'):
        raise src.error
    return key, sc


def mapped_bank(sc, lat, lon):
    import seacarve
    if sc.polygon is None:
        return np.zeros_like(lat, bool), 0
    mx, my = seacarve._merc(lat, lon)
    xy = np.floor(my-sc.origin[1]).astype(int), np.floor(mx-sc.origin[0]).astype(int)
    return sc.polygon[xy], int(sc.flat[xy].sum()) if sc.flat is not None else 0


def river_nodes(site, sc, key, frame, clear):
    """Local River nodes. Confine width and level lookups to the observed cell."""
    import mapcells
    import riverlines
    import seacarve

    def inside(la, lo):
        x, y = mapcells.tile_xy(la, lo)
        return (np.floor(x) == key.x) & (np.floor(y) == key.y)

    def outline(la, lo):
        ok = inside(la, lo)
        out = np.zeros_like(ok)
        out[ok] = sc.outline_at(la[ok], lo[ok])
        return out

    def carved(la, lo):
        ok = outline(la, lo)
        level = np.full_like(la, np.nan)
        level[ok] = sc.water(la[ok], lo[ok])[1]
        return level

    def tiled(la, lo):
        ok = inside(la, lo) & ~outline(la, lo)
        depth = np.zeros_like(la)
        depth[ok] = sc.depth(la[ok], lo[ok])
        return depth

    # The normal plan can request probes several kilometres down a chain.
    # Retain its original station phase but evaluate only local stretches.
    f = site.water(key)
    ways = []
    for i in np.flatnonzero(f.kind == 2):
        kind = riverlines._kind(str(f.attrs['subtype'][i]), str(f.attrs['class'][i]))
        if kind and not f.attrs['is_intermittent'][i] and not riverlines.underground(f, i):
            ways.extend((str(f.ids[i]), kind, r) for p in f.parts(i) for r in p if len(r) > 1)
    rows = []
    for ids, kind, line in riverlines.chains(ways):
        x, y, _ = frame.geodetic_to_enu(line[:, 1], line[:, 0], 0.)
        pts, _ = riverlines._resample(np.column_stack((x, y)), riverlines.SPACING_M[kind])
        keep = (np.abs(pts) < 380).all(axis=1)
        edges = np.flatnonzero(np.diff(np.r_[False, keep, False]))
        for a, b in edges.reshape(-1, 2):
            if b-a >= 2:
                rows.append(riverlines._nodes(frame, ids, kind, pts[a:b], tiled,
                            lambda la, lo: site.water_dem(la, lo, seacarve.LAKE_DEM_ZOOM), outline, carved, clear))
    riverlines._confluences(rows)
    pairs = []
    for row in rows:
        for piece in riverlines._pieces(row, 0., 0., 210.):
            pairs.extend(zip(piece.nodes, piece.nodes[1:]))
    return np.asarray(pairs, float).reshape(-1, 2, 5)


def receiver(grid):
    """Read back actual serialized terrain vertices."""
    import heightmap
    with tempfile.TemporaryDirectory() as work:
        q, base, scale, h = heightmap.write_png(str(Path(work)/'ground.png'), grid)
        target = Path(work)/'ground.ter'
        heightmap.write_ter(str(target), h, None, ['test'])
        data = target.read_bytes()
        decoded = np.frombuffer(data, '<u2', h.size, 5).reshape(h.shape)
        if not np.array_equal(decoded, h):
            raise ValueError('serialized height mismatch')
    return heightmap.heights(decoded, base, scale), q, len(data)


def run(site, pitch, phase, dst):
    import geodesy
    import heightmap
    import riverlines
    import seacarve

    view = geodesy.EnuFrame(site.lat, site.lon)
    lat, lon, _ = view.enu_to_geodetic(phase, phase, 0.)
    frame = geodesy.EnuFrame(float(lat), float(lon)) if phase else view
    ground, rings, _ = site.load(frame)
    grade = grade_roads(frame, ground, site.sample, rings)
    clear = riverlines.RoadClearance.from_features(frame, site.layers('roads'))
    # Same measured physical extent at both pitches. The alternate view
    # camera looks across the campground to the east.
    offset = 80 if site.name == '08' else 0
    y = np.arange(-120, 120, pitch, dtype=float)
    x = y + offset
    keep = {}
    raw, _ = heightmap.surface(frame, site.sample, x, y, keep)
    la, lo = keep['lat'], keep['lon']
    if not np.isfinite(raw).all():
        raise ValueError('missing ground')
    start = time.perf_counter()
    key, sc = water_grid(site)
    cold_ms = 1000 * (time.perf_counter() - start)
    mx, my = seacarve._merc(la, lo)
    if (np.floor(mx/seacarve.CELL_PX) != key.x).any() or (np.floor(my/seacarve.CELL_PX) != key.y).any():
        raise ValueError('window leaves observed cell')
    d, lv = sc.water(la, lo)
    poly, flat = mapped_bank(sc, la, lo)
    runs = []
    for _ in range(5):
        start = time.perf_counter()
        bed = sc.carve(la, lo, raw)
        runs.append(1000 * (time.perf_counter() - start))
    if not np.array_equal(bed, sc.carve(la[::-1], lo[::-1], raw[::-1])[::-1]):
        raise ValueError('reverse-order seam')
    # A matched no-water solve isolates existing slopes and road grading.
    def grid(base):
        return heightmap.surface_u(frame, lambda a, b: grade(a, b, base), x, y)

    uncut = grid(raw)
    graded = grid(bed)
    if not np.isfinite(graded).all():
        raise ValueError('invalid receiver')
    z, quantum, size = receiver(graded)
    surface = heightmap.surface_u(frame, lambda a, b: lv + riverlines.CARVED_ABOVE_M, x, y)
    pairs = river_nodes(site, sc, key, frame, clear)
    np.savez_compressed(dst, d=d, lv=lv, surface=surface, x=x, y=y, z=z, poly=poly,
                        flat=flat, uncut=uncut, raw=raw, bed=bed, q=quantum, size=size,
                        clipped_roads=len(ground), pairs=pairs, warm=np.median(runs),
                        p95=np.percentile(runs, 95), cold=cold_ms,
                        q_error=np.max(np.abs(graded-z)), zoom=site.zoom)


def pits(z):
    """Largest two-sided dip across any cardinal or diagonal transect."""
    neighbours = [np.minimum(np.roll(z, v, axis=(0, 1)), np.roll(z, (-v[0], -v[1]), axis=(0, 1)))
                  for v in ((0, 1), (1, 0), (1, 1), (1, -1))]
    delta = np.maximum(0., np.maximum.reduce(neighbours) - z)
    delta[[0, -1], :] = delta[:, [0, -1]] = 0.
    return delta


def crossings(z, mask=None):
    """Zero crossings on the receiver grid edges in pixel coordinates."""
    rows = []
    for ax in (0, 1):
        a, b = np.swapaxes(z, ax, 0)[:-1], np.swapaxes(z, ax, 0)[1:]
        ok = np.isfinite(a) & np.isfinite(b) & ((a < 0) != (b < 0))
        if mask is not None:
            m = np.swapaxes(mask, ax, 0)
            ok &= m[:-1] | m[1:]
        i, j = ok.nonzero()
        t = a[ok] / (a[ok]-b[ok])
        rows.append(np.column_stack((i+t, j))[:, ::1 if ax == 1 else -1])
    return np.concatenate(rows)


def measurements(scene):
    z, ref, depth = scene['z'], scene['uncut'], scene['d']
    pitch = scene['x'][1] - scene['x'][0]
    delta = np.where(depth < 0, pits(z) - pits(ref), 0.)
    wet = crossings(z - scene['surface'], depth > 0)
    mapped = crossings(scene['poly'].astype(float) - .5)
    deviation = (round(float(np.median(cKDTree(mapped).query(wet)[0])*pitch), 3)
                 if len(wet) and len(mapped) else '')
    return dict(teeth=int((delta >= .5).sum()), peak_dip_m=round(float(delta.max()), 3),
                deviation=deviation, crossings=len(wet), warm_ms=round(float(scene['warm']), 3),
                p95_ms=round(float(scene['p95']), 3), raster_ms=round(float(scene['cold']), 3),
                quantum_error_mm=round(float(scene['q_error'])*1000., 3))


def overlaps(site, a, b, phase):
    """Changes within infrastructure plan footprints. Not a 3D collision test."""
    import cliffbanks
    import fast
    import geodesy
    import roads
    names = ['road', 'deck', 'building', 'wall_buffer']
    delta = b['z']-a['z']
    j, i = (delta != 0).nonzero()
    if not len(i):
        return {key: 0 for name in names for key in (name+'_changed', name+'_delta_m')}
    here = geodesy.EnuFrame(site.lat, site.lon)
    lat, lon, _ = here.enu_to_geodetic(phase, phase, 0.)
    frame = geodesy.EnuFrame(float(lat), float(lon)) if phase else here
    road, rings, decks = site.load(frame)
    p = np.column_stack((a['x'][i], a['y'][j]))
    fill = np.abs(delta[j, i])

    def near(lines):
        return roads._Segs(dict(enumerate(lines))).near(p, 0.)

    masks = [near((xy, sp.width/2.) for _, sp, xy, _ in road),
             near((xy, w/2.) for _, w, xy in decks),
             fast._ef.cliff_foundations([np.asarray(r, float) for r in rings], p, 0.) if rings else np.zeros(len(p), bool),
             near(cliffbanks.mapped_walls(frame, site.layers('infrastructure')))]
    out = {}
    for name, mask in zip(names, masks):
        out[name+'_changed'] = int(mask.sum())
        out[name+'_delta_m'] = round(float(fill[mask].max(initial=0.)), 3)
    return out


def compare(a, b, control):
    for key in ('d', 'lv', 'poly', 'flat', 'uncut', 'raw', 'pairs', 'size', 'x', 'y'):
        if not np.array_equal(a[key], b[key], equal_nan=True):
            raise ValueError('unmatched source, baseline or water '+key)
    d, lv = a['d'], a['lv']
    base, changed = measurements(a), measurements(b)
    out = {}
    for suffix, stats in [('before', base), ('after', changed)]:
        for key, value in stats.items():
            out['deviation_'+suffix+'_m' if key == 'deviation' else key+'_'+suffix] = value
    wet = (d > 0) & np.isfinite(lv)
    dry = (d < 0) & np.isfinite(lv)
    affected = (a['bed'] != b['bed'])
    changed_ground = a['z'] != b['z']
    overshoot = changed_ground & ((b['z'] < a['z']) | (b['z'] > a['uncut'] + a['q']*.5))
    if (affected & ~dry).any() or (b['bed'] < a['bed']).any() or (b['bed'] > b['raw']).any():
        raise ValueError('wet or unsupported carve mismatch')
    eligible = int((dry & (a['raw'] > lv-d)).any())
    status = 'unchanged'
    reason = 'stable bank'
    if not eligible:
        reason = ('terrain already below dry cap' if dry.any() else
                  'area water without dry line cut' if wet.any() else 'no local water cut')
    if control and affected.any():
        status, reason = 'unresolved', 'control contains line bank cut'
    elif changed['teeth'] < base['teeth']:
        status, reason = 'improved', 'fewer introduced dry-bank dips'
    elif changed['teeth'] > base['teeth']:
        status, reason = 'regressed', 'additional dry-bank dips'
    elif changed['teeth']:
        status, reason = 'unresolved', 'residual dry-bank dips'
    elif affected.any():
        reason = 'cap changed without a counted dip'
    if not wet.any() and not dry.any() and not control:
        status = 'unresolved'
        reason = ('polygon without local bed level' if a['poly'].any() else
                  'River nodes without local bed level' if len(a['pairs']) else 'no local water evidence')
    return dict(out, eligible=eligible, status=status, reason=reason, bank_samples=int(dry.sum()),
                wet_samples=int(wet.sum()), mapped_samples=int(a['poly'].sum()), flat_samples=int(a['flat']),
                level_span_m=round(float(np.ptp(lv[wet])), 3) if wet.any() else '',
                node_pairs=len(a['pairs']), changed_caps=int(affected.sum()), changed_ground=int(changed_ground.sum()),
                changed_wet_ground=int((wet & changed_ground).sum()), post_grade_overshoot=int(overshoot.sum()),
                ground_bytes=int(a['size']),
                pitch=int(a['x'][1]-a['x'][0]), zoom=int(a['zoom']), reverse_mismatches=0, wet_cap_mismatches=0,
                nodal_mismatches=0, serialization_mismatches=0)


def benchmark(site, folder):
    """Alternate the original and repaired cap on the same warmed raster.
    Check each result against the two independently built snapshots."""
    import franceroads
    import geodesy
    import heightmap
    tag = '08_1_0' if site.name == '08' else site.name
    expected = {}
    for label in ('before', 'after'):
        with np.load(folder/label/(tag+'.npz')) as snap:
            expected[label] = snap['bed']
            x, y = snap['x'], snap['y']
    points = {}
    frame = geodesy.EnuFrame(site.lat, site.lon)
    raw, _ = heightmap.surface(frame, site.sample, x, y, points)
    _, sc = water_grid(site)
    rows = []
    for i in range(22):
        for label in tuple(expected)[::1 if i % 2 else -1]:
            with patch.object(franceroads, 'ON', label == 'after'):
                start = time.perf_counter()
                cpu = time.process_time()
                bed = sc.carve(points['lat'], points['lon'], raw)
                cpu = 1000 * (time.process_time()-cpu)
                elapsed = 1000 * (time.perf_counter()-start)
            if not np.array_equal(bed, expected[label]):
                raise ValueError('cap replay differs from '+label)
            if i:
                rows.append(dict(name=site.name, stage=label, run=i, n=bed.size,
                                 cpu_ms=round(cpu, 4), elapsed_ms=round(elapsed, 4)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('before', 'after', 'compare', 'benchmark'))
    p.add_argument('root', type=Path)
    p.add_argument('dst', type=Path)
    p.add_argument('--tree', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--split', choices=('dev', 'held', 'known'), default='dev')
    p.add_argument('--only', nargs='+')
    p.add_argument('--preview', nargs='+')
    args = p.parse_args()
    os.environ['BNE_FR_ROADS'] = 'on'
    sys.path.insert(0, str(args.tree/'server'))
    import fast
    import netfetch
    import regionaldata
    regionaldata.configure(str(args.root), netfetch.Fetcher(offline=True))
    from fr_cliff_sample import Site
    print(fast._ef.__file__, flush=True)
    if args.action == 'benchmark':
        rows = [row for name in args.only or ['08', 'co01'] for row in benchmark(Site(args.root, name), args.dst)]
        write_csv(args.dst/'benchmark.csv', rows)
        return
    cases = [('08', 'known', pitch, phase) for pitch in (1, 2) for phase in (0, .625)]
    if args.split != 'known':
        cases = [(r['name'], r['group'], 1, 0) for r in read_csv(args.root/(args.split+'.csv'))
                 if r['group'] in {'shore', 'control'}]
    rows = []
    for name, group, pitch, phase in cases:
        if args.only and name not in args.only:
            continue
        tag = name if group != 'known' else f'{name}_{pitch}_{phase}'
        results = dict(name=name, phase=phase, failure='', preview='', bearing='')
        try:
            if args.action != 'compare':
                path = args.dst/args.action
                path.mkdir(parents=True, exist_ok=True)
                run(Site(args.root, name), pitch, phase, path/(tag+'.npz'))
            else:
                with np.load(args.dst/'before'/(tag+'.npz')) as old, np.load(args.dst/'after'/(tag+'.npz')) as new:
                    a, b = dict(old), dict(new)
                results.update(compare(a, b, group == 'control'))
                results.update(overlaps(Site(args.root, name), a, b, phase))
                if args.preview and ('all' in args.preview or tag in args.preview):
                    from audit_fr_shore_view import preview
                    folder = args.dst/'views'
                    folder.mkdir(exist_ok=True)
                    results['bearing'] = preview(a, b, folder/(tag+'.jpg'), tag, results)
                    results['preview'] = f'{args.dst.name}/views/{tag}.jpg'
        except Exception as ex:
            traceback.print_exc()
            results.update(status='missing' if isinstance(ex, FileNotFoundError) else 'failed',
                           reason='missing input or hydro replay failed', failure=repr(ex))
        print(results, flush=True)
        rows.append(results)
    if args.action == 'compare' and not args.only:
        write_csv(args.dst/(args.split+'.csv'), rows)


if __name__ == '__main__':
    main()

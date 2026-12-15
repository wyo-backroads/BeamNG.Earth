"""Offline paired French railway exports from independently registered Overture survey cells.

Use a fresh process for each mode. Set BNE_REGIONAL_DIR as in tester_france.bat. Pass --tree
for the baseline or candidate checkout with its corresponding native module. The CSV contains
split, key (z/x/y), id (GERS), sample_lat, sample_lon, line and error ("tags unavailable" if the
source does not have the pinned overlay). Read only the supplied cached source data. Production
rail generators run on one cell with a zero-elevation datum, on adjacent road tiles in both load
orders. Timings measure rail generation and read-back on the calling thread.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from collections import Counter
import numpy as np


def survey(args):
    sys.path.insert(0, str(args.tree.resolve() / 'server'))
    os.environ.update(BNE_FR_ROADS='on', BNE_EU_ROAD_DETAILS='on', BNE_FR_HOUSES='on', BNE_FR_HOUSES_INFER='on',
                      BNE_TOWNSIGNS='off')
    import experimental
    setting = 'showAbandonedRailways'
    config = {'version': 5}
    if args.mode != 'baseline':
        config[setting] = args.mode == 'show'
    experimental.apply(os.environ, None, d=config)
    import geodesy
    import mapcells
    import roads
    import railways
    import roadmesh
    import cdae
    import rails
    import netfetch
    import pmtiles
    import railtags
    import roadsmooth
    import levelways
    if args.mode != 'baseline':
        import railvisibility
        assert railvisibility.hidden() == (args.mode == 'hide')
    net = netfetch.Fetcher(offline=True)
    rd = pmtiles.Reader(str(args.cache), net, release=args.release)
    tags = railtags.RailTags(str(args.cache), net)
    tags.built = args.week
    with args.csv.open(encoding="utf-8-sig", newline="") as source:
        tests = [r for r in csv.DictReader(source) if r['split'] == args.split]
    if not tests:
        raise ValueError("empty selection for this split")
    if args.export and any(not line.isdecimal() for line in args.lines):
        raise ValueError("export line IDs must be numeric")

    def flat(xy):
        return np.zeros(len(xy))

    def datum(lat, lon):
        return np.zeros_like(lat, float)

    def pair(f, frame, reverse, tmp, line):
        out = {}
        for x in ((0, -1) if reverse else (-1, 0)):
            box = roads.tile_bbox(x, 0)
            props = []
            mesh = railways.tile_mesh(frame, x, 0, [f], flat, furniture=props)
            chunks = rails.tile_chunks(frame, x, 0, [f], country='FR')
            crossings = railways.crossing_props(frame, x, 0, [f], flat, country='FR')
            grades = railways.grade_plans(frame, [f], box, datum)
            row = dict(furniture=len(props), decals=len(chunks), crossing_props=len(crossings), grades=len(grades))
            for name, m in (('render', railways.render_mesh(mesh)), ('collision', railways.collision_mesh(mesh))):
                buf = hashlib.sha256()
                size = tris = objects = serialized = 0
                for part in railways.split_mesh(m, parts_max=roads.RAIL_PARTS_MAX):
                    objects += 1
                    tris += len(part[1])
                    path = tmp / 'out.cdae'
                    if name == 'render':
                        roadmesh.write(str(path), part, french=True)
                    else:
                        cdae.write(str(path), part[0], part[1], uvs=part[2], material=part[3], tri_materials=part[4],
                                   collision_only=True)
                    data = path.read_bytes()
                    for body in cdae.decode(data)["meshes"]:
                        if body["type"] == 0:
                            arrays = cdae.mesh_arrays(body)
                            assert np.isfinite(arrays["verts"]).all()
                            assert np.max(arrays["indices"], initial=0) < len(arrays["verts"])
                            serialized += len(arrays["indices"]) // 3
                    if args.export and not reverse and line in args.lines:
                        args.export.mkdir(parents=True, exist_ok=True)
                        (args.export / f"{line}_{args.mode}_{x}_{name}_{objects}.cdae").write_bytes(data)
                    size += len(data)
                    buf.update(data)
                row[name + '_tris'] = serialized
                row[name + '_input_tris'] = tris
                row[name + '_objects'] = objects
                row[name + '_bytes'] = size
                row[name + '_sha'] = buf.hexdigest()
            out[x] = row
        return out

    def scene(row, tmp):
        k = mapcells.parse(row['key'])
        raw, _ = rd.query('roads', k)
        good = tags.join(raw, k) is not False
        assert good == (row['error'] != 'tags unavailable')
        local = geodesy.EnuFrame(*k.center())
        frame0 = geodesy.EnuFrame(float(row['sample_lat']), float(row['sample_lon']))
        frame = geodesy.EnuFrame(*frame0.enu_to_geodetic(0., -roads.TILE / 2., 0.)[:2])
        f = raw.localize(local)
        start = time.thread_time_ns()
        if args.mode != 'baseline':
            f = railvisibility.filter_layer(f, local)
        filtered = time.thread_time_ns()
        f = roadsmooth.smooth(levelways.promote(f, local), local)
        prepared = time.thread_time_ns()
        out = pair(f, frame, False, tmp, row['line'])
        cold = time.thread_time_ns()
        again = pair(f, frame, True, tmp, row['line'])
        end = time.thread_time_ns()

        def rail_counts(g):
            ids = np.flatnonzero(g.attrs["subtype"] == "rail")
            wear = [railways.drawn(g, i, bridges=True) for i in ids]
            return Counter("not_3d" if w is None else ("live", "disused", "worn")[w[1]] for w in wear)
        counts = rail_counts(f)
        stats = dict(mode=args.mode, rails=sum(counts.values()), active=counts['live'], disused=counts['disused'],
                     worn=counts['worn'], not_3d=counts['not_3d'], rail_nodes=len(getattr(f, "_rail_nodes", ())),
                     roads=int(np.count_nonzero(f.attrs["subtype"] == "road")),
                     sensor_id=row['id'], retained=row['id'] in f.ids,
                     raw=len(raw), present=len(f), removed=' '.join(sorted(set(raw.ids) - set(f.ids))),
                     tags=good, same_reversed=out == again, filter_ms=round((filtered - start) * 1e-6, 4),
                     prepare_ms=round((prepared - start) * 1e-6, 3), cold_ms=round((cold - prepared) * 1e-6, 3),
                     warm_ms=round((end - cold) * 1e-6, 3))
        for key in out[0]:
            if key.endswith('_sha'):
                stats[key] = hashlib.sha256((out[-1][key] + out[0][key]).encode()).hexdigest()
            else:
                stats[key] = out[-1][key] + out[0][key]
        return stats

    failures = 0
    try:
        with tempfile.TemporaryDirectory() as tmp, args.out.open('w') as handle:
            for row in tests[:args.limit]:
                try:
                    result = scene(row, Path(tmp))
                except Exception:
                    failures += 1
                    traceback.print_exc()
                    result = dict(sensor_id=row['id'], error=True)
                print(json.dumps(result), file=handle, flush=True)
    finally:
        rd.close()
    if failures:
        raise SystemExit(f"{failures} failed exports, see JSONL diagnostics")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tree', 'cache', 'csv', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--release', required=True)
    p.add_argument('--week', required=True)
    p.add_argument('--mode', choices=('baseline', 'hide', 'show'), required=True)
    p.add_argument('--split', choices=('dev', 'held'), required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--export', type=Path)
    p.add_argument('--lines', nargs='*', default=[])
    survey(p.parse_args())
    if sys.platform == 'linux':
        import resource
        print(resource.getrusage(resource.RUSAGE_SELF))

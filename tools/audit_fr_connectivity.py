"""Audit source spans against serialized French road, deck, collider and AI geometry.

python tools/audit_fr_connectivity.py --at 49.41279 0.26985 --radius 34 --cache MAP_CACHE \
    --release 2026-11-18.0 --out bridge.json --fetch

Only --fetch downloads missing source layers. Repeat --at or use --bbox W S E N.
This checks generated tiles, not a live client. Inspect mismatches involving
strong banking, shifted lanes or custom bridge replacement models manually.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'server')]
import audit_fr_infrastructure as audit  # noqa: E402


def _triangles(data, key, directory):
    import cdae
    if key not in data:
        return np.empty((0, 3, 3))
    entry = data[key]
    blob = cdae.read(directory / Path(entry['shape']).name)
    arrays = [cdae.mesh_arrays(m) for m in blob['meshes'] if m['type'] == 0]
    return np.concatenate([a['verts'][a['indices'].reshape(-1, 3)] for a in arrays]) + entry['pos']


def _serialize(scene, tile, elev, q):
    import roads
    import roadmesh
    origin = (*tile.box[:2], 0.)
    pads = [p for p in scene.pads if roads.box_owns(tile.box, *p[1][:2])]
    bridge = scene.bridges
    deck = roadmesh.deck(scene.chunks, origin, bridge.piers_in(tile.box), scene.ctx, bridge.beams_in(tile.box),
                         ground=scene.cover, parapets=scene.parapets, pads=pads)
    skin = roadmesh.build(tile.frame, scene.chunks, elev, origin, q=q, follow=True, drawn=scene.drawn,
                          context=scene.ctx, clip=tile.box)
    with tempfile.TemporaryDirectory() as out:
        name, _ = roads.write_tile(out, '', 0, tile, None, scene.chunks, road_mesh=skin, deck_mesh=deck,
                                   french_surfaces=True, surface_frame=tile.frame)
        root = Path(out)
        data = json.loads((root / Path(name).name).read_text(encoding='utf8'))
        keys = sorted(k for k in data if k.startswith('deckCol'))
        pavement = _triangles(data, 'road', root)
        slab = _triangles(data, 'deck', root)
        collision = np.concatenate([_triangles(data, k, root) for k in keys]) if keys else slab
        signature = hashlib.sha256()
        for path in sorted(root.glob('*.cdae')):
            signature.update(path.read_bytes())
        return dict(road=pavement, deck=slab, collision=collision), len(keys), signature.hexdigest()


def _rays(triangles, points):
    """Hits per vertical ray. Compare against the expected deck, not the highest object."""
    a, b, c = triangles.transpose(1, 0, 2)
    e, f = b - a, c - a
    det = e[:, 0]*f[:, 1] - f[:, 0]*e[:, 1]
    good = abs(det) > 1e-9
    a, e, f, det = a[good], e[good], f[good], det[good]
    for p in points:
        dx, dy = (p[:2] - a[:, :2]).T
        s, t = (dx*f[:, 1] - dy*f[:, 0])/det, (dy*e[:, 0] - dx*e[:, 1])/det
        hit = (s >= -1e-5) & (t >= -1e-5) & (s+t <= 1.00001)
        yield a[hit, 2] + s[hit]*e[hit, 2] + t[hit]*f[hit, 2]


def _nav_errors(graph, line):
    """Distance to the nearest generated AI edge in 3D, including its interpolated height."""
    nodes = graph['nodes']
    edges = np.asarray([[nodes[n][:3] for n in edge[:2]] for edge in graph['edges']], float)
    if not len(edges):
        return [None] * len(line)
    a, b = edges.transpose(1, 0, 2)
    d = b - a
    dd = np.maximum((d*d).sum(axis=1), 1e-9)
    out = []
    for p in line:
        t = np.clip(((p-a)*d).sum(axis=1)/dd, 0., 1.)
        out.append(float(np.linalg.norm(p-a-d*t[:, None], axis=1).min()))
    return out


def _stations(line):
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))]
    n = max(1, math.ceil(arc[-1]))
    distance = (np.arange(n)+.5)*arc[-1]/n
    return np.stack([np.interp(distance, arc, v) for v in line.T], axis=1), float(arc[-1])


def _audit_tile(md, site, tile):
    import mapcells
    import navgraph
    import roads
    import revisit
    started = time.perf_counter()
    _, _, elev, q, _, _ = site
    with revisit.scope() as scope:
        scene = audit.road_geometry(md, site, tile)
        shapes, pieces, checksum = _serialize(scene, tile, elev, q)
        decks = {}
        for fid, spec, xy, z, _ in scene.deck_parts:
            decks.setdefault(fid, []).append((xy, z, scene.bridges.depth_of(fid)))
        graph = navgraph.build(tile.frame, scene.cells, elev, (0., 0.), window=max(abs(x) for x in tile.box)+140.,
                               decks=decks, country='FR')
        spans = []
        # Look for spans suppressed even before a profile was solved.
        for f in scene.cells:
            for i, sp in enumerate(roads.bridge_specs(f)):
                if not sp or sp.kind != 'paved':
                    continue
                fid = str(f.ids[i])
                for ring in roads.bridge_parts(f, i):
                    la, lo = ring[:, 1], ring[:, 0]
                    x, y, _ = tile.frame.geodetic_to_enu(la, lo, 0.)
                    if not roads.clip_polyline(np.c_[x, y], *tile.box):
                        continue
                    if getattr(f, '_bnge_cell', None) and not any(
                            str(k) == f._bnge_cell[0] for k in mapcells.cells_of(la, lo)):
                        continue
                    parent = fid.partition('~lanes')[0]
                    if not any(roads.clip_polyline(xy, *tile.box)
                               for k, parts in decks.items() if k.partition('~lanes')[0] == parent
                               for xy, z, _ in parts):
                        spans.append(dict(source=fid, issues=['missing solved span']))
        for fid, sp, xy, z, _ in scene.deck_parts:
            for line in roads.clip_polyline(np.c_[xy, z], *tile.box):
                samples, length = _stations(line)
                if length < .05:
                    continue
                la, lo, _ = tile.frame.enu_to_geodetic(line[:, 0], line[:, 1], line[:, 2])
                lanes = max(1, int(roads.lane_layout(sp)[1]))
                width = navgraph.driving_width(sp)
                offsets = roads.driving_offset(sp) + width*((np.arange(lanes)+.5)/lanes-.5)
                # The slab and its collision pieces are owned by the clipped centreline.
                # The skin is cut on the tile rectangle after widening, so its lane
                # stations must be clipped *after* offsetting the whole profile.
                probes = np.vstack([_stations(roads.offset_polyline(line, off))[0] for off in offsets])
                lane_runs = [run for off in offsets for run in
                             roads.clip_polyline(roads.offset_polyline(np.c_[xy, z], off), *tile.box)]
                skin = np.vstack([_stations(run)[0] for run in lane_runs]) if lane_runs else np.empty((0, 3))
                diff = {}
                for name, triangles in shapes.items():
                    points = skin if name == 'road' else probes
                    distances = [min(abs(zs-p[2]), default=math.inf)
                                 for p, zs in zip(points, _rays(triangles, points))]
                    diff[name] = sum(d > .45 for d in distances)
                issues = [f'{k} missing or off profile' for k, count in diff.items() if count]
                nav_gap = sum(e is None or e > 2.5 for e in _nav_errors(graph, samples))
                if nav_gap:
                    issues.append('AI edge mismatch')
                ground = scene.ground(samples[:, :2])
                if np.any(ground > samples[:, 2]+.15):
                    issues.append('terrain intrusion')
                spans.append(dict(source=fid, road=sp.cls, lanes=lanes, width_m=float(sp.width),
                                  length_m=round(length, 3), start=[la[0], lo[0]], end=[la[-1], lo[-1]],
                                  elevations_m=[line[0, 2], line[-1, 2]], probes=len(probes),
                                  skin_probes=len(skin), missing=diff, ai_probes=len(samples), ai_mismatches=nav_gap,
                                  min_height_m=float(min(samples[:, 2]-ground)),
                                  max_intrusion_station_m=round((np.argmax(ground-samples[:, 2])+.5)*length/len(samples), 2),
                                  issues=issues))
        clearance = []
        for fid, sp, pts, _ in scene.near:
            if sp.kind != 'paved':
                continue
            for line in roads.clip_polyline(pts, *tile.box):
                points, _ = _stations(line)
                hits = list(_rays(shapes['collision'], points))
                if not any(len(z) for z in hits):
                    continue
                floor = scene.ground(points[:, :2])
                headroom = [float(min(z)-h) for z, h in zip(hits, floor) if len(z) and max(z) > h+2.]
                if headroom:
                    clearance.append(dict(source=fid, road=sp.cls, probes=len(headroom), minimum_m=min(headroom)))
    return dict(tile=tile.key, spans=spans, clearance=clearance, input_faults=scope.n+scope.lidar,
                triangles={k: len(v) for k, v in shapes.items()}, collider_pieces=pieces,
                sha256=checksum, seconds=round(time.perf_counter()-started, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--at', nargs=2, type=float, action='append', default=[])
    ap.add_argument('--bbox', nargs=4, type=float)
    ap.add_argument('--radius', type=float, default=100.)
    ap.add_argument('--release')
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--fetch', action='store_true')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if not (args.at or args.bbox) or not math.isfinite(args.radius) or args.radius < 0:
        ap.error('Please specify --at or --bbox, with a finite nonnegative radius.')
    if any(not (-85 <= lat <= 85 and -180 <= lon <= 180) for lat, lon in args.at):
        ap.error('Invalid latitude or longitude')
    if args.bbox:
        w, s, e, n = args.bbox
        if not (-180 <= w < e <= 180 and -85 <= s < n <= 85):
            ap.error('Invalid --bbox west south east north')
    os.environ.update(BNE_FR_ROADS='on', BNE_EU_ROAD_DETAILS='on')
    import dem
    import mapdata
    import geotiles
    import netfetch
    md = mapdata.MapData(str(args.cache), release=args.release, use_switch=True,
                         fetcher=netfetch.Fetcher(offline=not args.fetch))
    try:
        terrain = dem.Dem(str(args.cache/'dem'), fetcher=md.fetcher)
        starts = list(args.at)
        if args.bbox:
            w, s, e, n = args.bbox
            starts.append(((s+n)/2, (w+e)/2))

        @lru_cache(maxsize=2)
        def site(i):
            return audit.build_site(md, terrain, *starts[i])

        report = dict(release=md.release, tiles=[], failures=[], sites=args.at, radius_m=args.radius,
                      bbox=args.bbox, license='© OpenStreetMap contributors, ODbL 1.0')
        for xy, owners in sorted(audit.selection(args.at, args.radius, args.bbox).items()):
            tile = geotiles.GeoBox(*xy)
            try:
                report['tiles'].append(_audit_tile(md, site(owners[0]), tile))
            except Exception as exc:
                report['failures'].append(dict(tile=tile.key, error=f'{type(exc).__name__}: {exc}'))
                import traceback
                traceback.print_exc()
    finally:
        md.close()
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2, default=audit.decisions.native)+'\n',
                        encoding='utf8')
    issues = sum(t['input_faults']+sum(bool(s['issues']) for s in t['spans']) for t in report['tiles'])
    if report['failures'] or issues:
        raise SystemExit('Incomplete inputs or possible gaps. See JSON report.')


if __name__ == '__main__':
    main()

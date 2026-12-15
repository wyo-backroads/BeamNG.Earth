"""Offline paired cliff audit. Uses only frozen input data, never contacts a server.

Run from the checkout containing the tools, once per server version and split.
The two server trees need their own freshly built Linux kernels. For example

    .venv/bin/python tools/audit_fr_cliff.py before INPUT OUTPUT --tree OLD --regional CACHE
    .venv/bin/python tools/audit_fr_cliff.py after INPUT OUTPUT --tree . --regional CACHE
    .venv/bin/python tools/audit_fr_cliff.py compare INPUT OUTPUT --shore SHORE

Default split is dev. Repeat with --split held only after freezing production
changes. Compare with --split both to combine the runs. No debug switches.

Loads a z17 geotile per site, clips local ground plans and feeds the server's
road grader, actual cliff builder, tile writer, deferred skin projection and
compiled mesh reader. This does not replay the regional planner, optional OSM
enrichment, satellite imagery, water grading or the game. Shoreline metrics
come from the separate hydrographic audit. numpy, Pillow and scipy required.
"""
import argparse
from collections import Counter
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from unittest.mock import patch

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def local_roads(ground):
    import grading
    return [(rid, sp, np.column_stack((xy, np.zeros(len(xy)))), lon)
            for rid, sp, points, lon in ground
            for xy in grading.clip_polyline(points[:, :2], (-380., -380., 380., 380.))]


def grade_roads(frame, ground, sample, rings=()):
    import grading
    parts, ids = [], []
    for fid, spec, pts, _ in local_roads(ground):
        lat, lon, _ = frame.enu_to_geodetic(*pts[:, :2].T, 0.)
        parts.append((np.column_stack((lon, lat)), spec))
        ids.append(fid)
    labels, plans, specs, links = {}, [], [], []
    for fid, (_, spec), plan in zip(ids, parts, grading.plan_roads(frame, parts, sample), strict=True):
        if plan is not None:
            plan.rid = labels.setdefault(fid, len(labels))
            plan.rank = grading.grade_rank(spec)
            plans.append(plan)
            specs.append(spec)
            links.append((fid, plan))
    if plans:
        grading.snap_junctions(plans, specs)
        grading.hairpin_cores(links, specs, frame)
    pack = grading.PlanPack(plans) if plans else None
    if pack is not None and rings is not None and grading.BATTER_ON:
        import roadwidth
        edges = [np.column_stack((r[:, :2], np.roll(r[:, :2], -1, axis=0))) for r in rings]
        walls = roadwidth.Walls(np.concatenate(edges) if edges else np.empty((0, 4)))

        def elevation(x, y):
            lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
            return sample(lat, lon)

        def rays(origins, directions, reach):
            return grading._walls_rays(walls, origins, directions, reach)
        pack.bt = grading.batter_params(pack, elevation, rays)

    def grade(lat, lon, carved=None):
        base = np.asarray(sample(lat, lon) if carved is None else carved, float)
        if pack is None:
            return base
        x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
        return grading.grade_points(x.ravel(), y.ravel(), base.ravel(), pack,
                                    lift=grading.ROAD_LIFT).reshape(base.shape)
    return grade


def signature(tri):
    """Exact float32 triangle multiset, ignoring index order and partition."""
    vertices = np.ascontiguousarray(tri, '<f4').view('V12').reshape(-1, 3)
    return np.sort(np.sort(vertices, axis=1).view('V36').ravel())


def export(tile, grade, rock):
    import cdae
    import cliffscene
    origin = (*tile.box[:2], 0.)
    payload, counts = {}, Counter()
    meshes = dict(face=[], collision=[], bank=[], contact=[])
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory() as folder:
        cliffscene.write(payload, folder, '/audit', 1, tile.gx, tile.gy, origin, rock)
        if rock:
            cliffscene.write_contacts(payload, folder, '/audit', cliffscene.skin_files(tile.key, 1),
                                      rock.strip_inputs, tile, tile.frame, grade, 1/64, rock.bank_input)
        for key, row in sorted(payload.items()):
            if not key.startswith('cliff'):
                continue
            blob = Path(folder, Path(row['shape']).name).read_bytes()
            digest.update(key.encode())
            digest.update(blob)
            data = cdae.decode(blob)
            collision = cliffscene.is_collision(key)
            if collision != ('Collision-1' in data['names']) or collision != (key in payload.get('colliders', {})):
                raise ValueError(f'wrong collider reference on {key}')
            kind = ('collision' if collision else 'face' if cliffscene.is_face(key)
                    else 'bank' if row.get('bank') else 'contact')
            counts[kind + '_files'] += 1
            counts[kind + '_bytes'] += len(blob)
            # Highest detail only. Positions stay local until the equality check.
            m = cdae.mesh_arrays(next(m for m in data['meshes'] if m['type'] == 0))
            tri = m['verts'][m['indices'].reshape(-1, 3)]
            if not np.isfinite(tri).all():
                raise ValueError(f'non-finite coordinates on {key}')
            meshes[kind].append(tri)
    geom = {k: np.concatenate(v) if v else np.empty((0, 3, 3), 'f') for k, v in meshes.items()}
    for kind, tri in geom.items():
        counts[kind + '_tris'] = len(tri)
        for unit in ('_files', '_bytes'):
            counts.setdefault(kind + unit, 0)
    face, collision = geom['face'], geom.pop('collision')
    expected = rock.positions[rock.tris] if rock else np.empty_like(face)
    counts['export_mismatch'] = int(not np.array_equal(signature(face), signature(expected)))
    # The writer deliberately moves collision vertices by up to 1 mm per
    # horizontal axis to avoid a pathological engine acceleration build.
    moved = cdae.unalign(rock.positions)[rock.tris] if len(expected) else expected
    counts['collision_mismatch'] = int(not np.array_equal(signature(collision), signature(moved)))
    counts['budget_omitted'] = max(0, len(expected) - len(face))
    geom['face'] = face + origin
    return dict(counts, shape_sha256=digest.hexdigest()), geom


def raster(tri, h, w, batch=4096):
    """Yield visible pixel candidates at integral sample centres with interpolated depth."""
    for base in range(0, len(tri), batch):
        t = tri[base:base+batch]
        lo = np.maximum(0, np.ceil(t[:, :, :2].min(axis=1)).astype(int))
        hi = np.minimum([w-1, h-1], np.floor(t[:, :, :2].max(axis=1)).astype(int))
        size = np.maximum(0, hi-lo+1)
        counts = size.prod(axis=1)
        k = np.repeat(np.arange(len(t)), counts)
        at = np.arange(len(k)) - np.repeat(counts.cumsum()-counts, counts)
        x, y = lo[k, 0] + at % size[k, 0], lo[k, 1] + at // size[k, 0]
        a, b, c = t[:, 0], t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]
        d = b[:, 0]*c[:, 1] - b[:, 1]*c[:, 0]
        dx, dy = x-a[k, 0], y-a[k, 1]
        with np.errstate(divide='ignore', invalid='ignore'):
            u = (c[k, 1]*dx - c[k, 0]*dy)/d[k]
            v = (b[k, 0]*dy - b[k, 1]*dx)/d[k]
            hit = (abs(d[k]) > 1.e-9) & (u >= -1.e-8) & (v >= -1.e-8) & (u+v <= 1.00000001)
        j = k[hit]
        yield y[hit]*w + x[hit], a[j, 2] + u[hit]*b[j, 2] + v[hit]*c[j, 2], base+j


PITCH = .25


def footprint(tri, n):
    mask = np.zeros(n*n, bool)
    t = np.asarray(tri, float).copy()
    t[:, :, :2] = t[:, :, :2]/PITCH + (n-1)/2
    for index, _, _ in raster(t, n, n):
        mask[index] = True
    return mask.reshape(n, n)


def islands(mask):
    """Small disconnected projected components excluding any touching the tile margin."""
    labels, count = ndimage.label(mask, np.ones((3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=count+1) * PITCH**2
    sizes[np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = 0.
    return int(((sizes >= 1.) & (sizes < 25.)).sum())


def clearance(tri, segs, grade, frame, walls, contacts):
    import cliffcuts
    checks = dict(clearance=0)
    if hasattr(cliffcuts.RoadClearance, 'include_wall_solids'):
        checks['headroom'] = checks['wall_solid'] = checks['contact_wall'] = 0
    if not len(tri) or not len(segs.h):
        return checks

    def heights(xy):
        lat, lon, _ = frame.enu_to_geodetic(*xy.T, 0.)
        return frame.geodetic_to_enu(lat, lon, grade(lat, lon))[2]
    test = cliffcuts.RoadClearance(segs, heights, (np.array([-150., -150.]), np.array([150., 150.])))
    xy, z = tri[:, :, :2], tri[:, :, 2]
    center = xy.mean(axis=1)
    radius = np.linalg.norm(xy-center[:, None, :], axis=2).max(axis=1)
    low, high = z.min(1), z.max(1)
    checks['clearance'] = int(test.blocked(center, low, high, radius).sum())
    if 'headroom' in checks:
        import fast
        test.include_wall_solids(walls)
        segments, test.wall_segments = test.wall_segments, None
        checks['headroom'] = int(test.blocked(center, low, high, radius).sum())
        if len(segments):
            checks['wall_solid'] = int(fast._ef.cliff_road_clearance(
                np.ascontiguousarray(center, float), low, high, radius, np.ascontiguousarray(segments, float),
                cliffcuts.CLEARANCE_BUCKET_M, 0.).sum())
            if len(contacts):
                p = np.asarray(contacts, float)
                c = p[:, :, :2].mean(axis=1)
                r = np.linalg.norm(p[:, :, :2]-c[:, None], axis=2).max(axis=1)
                checks['contact_wall'] = int(fast._ef.cliff_road_clearance(
                    c, p[:, :, 2].min(axis=1), p[:, :, 2].max(axis=1), r,
                    np.ascontiguousarray(segments, float), cliffcuts.CLEARANCE_BUCKET_M, 0.).sum())
    return checks


def seam(face, box, build):
    """Independently rebuild a neighbouring 16 m strip at the busiest clip plane."""
    vertices = face.reshape(-1, 3)
    i = max(range(4), key=lambda k: (abs(vertices[:, k % 2]-box[k]) < .0001).sum())
    edge = box[i]
    other = list(box)
    other[(i+2) % 4] = edge
    other[i] += -16. if i < 2 else 16.

    def boundary(pts):
        return np.unique(pts[abs(pts[:, i % 2]-edge) < .0001], axis=0)
    v = boundary(vertices)
    if not len(v):
        return 0, 0
    neighbour = build(tuple(other))
    if neighbour is None:
        return len(v), len(v)
    u = boundary(neighbour.positions + (*other[:2], 0.))
    missing = (cKDTree(u).query(v)[0] > .01).sum() + (cKDTree(v).query(u)[0] > .01).sum()
    return len(v)+len(u), int(missing)


def probes(surface, site, frame, segs, structures, rings, half, face, bank):
    """Independent 2 m support probes plus 25 cm projected footprint checks."""
    import fast
    import roads
    import cliffstrips

    def occupied(p):
        mask = roads._Segs(dict(enumerate(structures))).near(p, 0.)
        if rings:
            mask |= fast._ef.cliff_foundations([np.asarray(r, float) for r in rings], p, 0.)
        return mask

    def points(mask):
        y, x = np.nonzero(mask)
        return (np.column_stack((x, y))+.5)*PITCH-half

    xy = points(face | bank)
    protected = occupied(xy).sum() if len(xy) else 0
    x, y = np.meshgrid(*[np.arange(-half+1, half, 2.)]*2)
    lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
    raw = site.sample(lat, lon)
    drawn = surface.drawn(lat, lon)
    cover, _ = site.classes(lat, lon)
    p = np.column_stack((x.ravel(), y.ravel()))
    blocked = (occupied(p) | segs.near(p, 3.)).reshape(x.shape)
    gy, gx = np.gradient(raw, 2.)
    dy, dx = np.gradient(drawn, 2.)
    rise = np.hypot(gx, gy)
    slope = np.hypot(dx, dy)
    support = ((rise >= .84) & (slope >= .84) & (gx*dx + gy*dy >= .85*rise*slope)
               & np.isin(cover, (10, 20, 30, 60, 100)) & ~blocked)
    planted = (cover == 40) | (cover == 50)
    q = int(2/PITCH)
    hits = face.reshape(len(x), q, len(x), q).sum((1, 3)) >= q*q/4
    ground = surface.faces((-half, -half), (half, half))
    arrays = dict(raw=raw, cover=cover, drawn=drawn, rise=rise, blocked=blocked, gx=gx, gy=gy,
                  support=support, planted=planted, hits=hits, ground=ground.astype('f'))
    digest = hashlib.sha256()
    for array in (raw, drawn, cover, blocked):
        digest.update(array.tobytes())
    return dict(protected_m2=protected*PITCH**2, supported_m2=int(support.sum())*4,
                supported_hits_m2=int((support & hits).sum())*4, planted_hits_m2=int((planted & hits).sum())*4,
                road_xy_m2=segs.near(xy, 0.).sum()*PITCH**2, pitch_m=cliffstrips.GROUND_GRID_M,
                substrate_sha256=digest.hexdigest()), arrays


def run(site, folder, mapped_walls=False):
    import cliffbanks
    import cliffrocks
    import cliffsettings
    import cliffstrips
    import geotiles
    import roadmesh
    import roads
    import surface
    tile = geotiles.GeoBox(*geotiles.tile_of(site.lat, site.lon))
    frame, box = tile.frame, tile.box
    _, rings, bridges = site.load(frame)
    cells = site.layers('roads')
    # A feature crossing the sample can have endpoints kilometres beyond the
    # frozen DEM. Use the same local ground parts for grading and clearance.
    full = surface._roads_list_enu(frame, cells, site.urban)
    ground = local_roads(full)
    grade = grade_roads(frame, full, site.sample, rings)
    segs = roads._Segs({i: (pts[:, :2], spec.width/2) for i, (_, spec, pts, _) in enumerate(ground)})
    walls = roads.retaining_walls(frame, ground, grade, box)
    structures = [(p, w/2) for _, w, p in bridges]
    lines = cliffbanks.mapped_walls(frame, site.layers('infrastructure')) if mapped_walls else []
    options = dict(bank_walls=lines)
    if 'retaining_walls' in inspect.signature(cliffrocks.build).parameters:
        options.update(retaining_walls=walls)
    else:
        structures.extend((w['base'], float(np.max(w.get('thick', roadmesh.WALL_THICK_M))))
                          for w in walls if len(w['base']) > 1)
    audit = {}

    def build(bounds, log=None):
        with patch.object(surface, '_roads_list_enu', return_value=ground):
            return cliffrocks.build(frame, bounds, grade, site, road_cells=cells, source_elev=site.sample,
                                    building_rings=rings, structures=structures, defer_strips=True, audit=log,
                                    source_spacing=None if site.fallback else 40075016.686/(512*2**site.zoom),
                                    settings=cliffsettings.CliffSettings(True, True), **options)

    start = time.perf_counter()
    rock = build(box, audit)
    if not audit.get('complete'):
        return {'missing': 'incomplete land cover', 'tile': tile.key}
    stats, geom = export(tile, grade, rock)
    stats.update(tile=tile.key, lat0=frame.lat0, lon0=frame.lon0, model_ms=round((time.perf_counter()-start)*1000, 2),
                 spacing_m=round(float(site.spacing), 4), fallback=int(site.fallback), zoom=int(site.zoom),
                 roads=len(ground), foundations=len(rings), bridges=len(bridges), walls=len(walls),
                 continuity=int(audit.get('continuity', False)))
    owned = tile.owns(*np.moveaxis(audit['centers'], -1, 0)) if 'centers' in audit else np.ones_like(audit['steep'])
    for key in ('steep', 'large', 'cuts', 'selected', 'toe'):
        stats[key] = int((owned & audit.get(key, False)).sum())
    for key in ('before_rim', 'after_rim', 'after_clearance', 'after_clip'):
        stats[key] = int(audit.get(key, 0))
    stats['selected_no_mesh'] = int(bool(stats['selected']) and not stats['face_tris'])
    stats.update(clearance(geom['face'], segs, grade, frame, walls, geom['contact']))
    stats['seam_samples'], stats['seam_unmatched'] = seam(geom['face'], box, build)
    half = int(min(abs(x) for x in box))
    face, bank = [footprint(geom[key], int(half*2/PITCH)) for key in ('face', 'bank')]
    stats.update(half=half, face_m2=face.sum()*PITCH**2, bank_m2=bank.sum()*PITCH**2,
                 small_face=islands(face), small_bank=islands(bank), mapped_walls=len(lines), mapped_wall_m2=0.)
    if lines and (face | bank).any():
        y, x = np.nonzero(face | bank)
        centers = (np.column_stack((x, y))+.5)*PITCH-half
        nearby = roads._Segs({i: (p, .25) for i, (p, _) in enumerate(lines)})
        stats['mapped_wall_m2'] = nearby.near(centers, 0.).sum()*PITCH**2
    receiver = cliffstrips.TerrainSurface(frame, grade, 1/64)
    measured, arrays = probes(receiver, site, frame, segs, [(p, w/2) for _, w, p in bridges], rings, half, face, bank)
    stats.update(measured)
    roads_xy = np.column_stack((segs.a, segs.b, segs.h))
    np.savez_compressed(folder/(site.name+'.npz'), **arrays, roads_xy=roads_xy,
                        face=geom['face'].astype('f'), bank=geom['bank'])
    return stats


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def generate(args, rows):
    os.environ.update(BNE_FR_ROADS='on', BNE_CLIFFS='on', BNE_CLIFFS_DEBUG='off',
                      BNE_WATERTIGHT='off', BNE_BATTER='vanilla')
    sys.path.insert(0, str(args.tree.resolve()/'server'))
    import cliffsettings
    import fast
    import fr_cliff_sample
    import netfetch
    import regionaldata
    import surface
    regionaldata.configure(str(args.regional or args.input), netfetch.Fetcher(offline=True))
    if not regionaldata.file('country_bands.bin'):
        raise RuntimeError('country_bands.bin missing from offline regional cache')

    class Site(fr_cliff_sample.Site):
        def classes(self, lat, lon, *, fetch=True):
            return super().classes(*surface.warp(lat, lon))

    folder = args.output/args.stage
    folder.mkdir(exist_ok=True, parents=True)
    native = Path(fast._ef.__file__)
    version = dict(native=hashlib.sha256(native.read_bytes()).hexdigest(),
                   kernel=fast._ef.VERSION, cache=cliffsettings.CliffSettings(True, True).cache_key)
    print(native, version, flush=True)
    for row in sorted(rows, key=lambda r: r['group'] != 'control'):
        if row['group'] == 'shore':
            continue
        name = row['name']
        result = folder/(name+'.json')
        if args.resume and result.exists():
            old = json.loads(result.read_text(encoding='utf-8'))
            if old.get('native') != version['native']:
                raise ValueError('native changed during run, repeat without --resume')
            if (folder/(name+'.npz')).exists() and 'failure' not in old and 'missing' not in old:
                if bool(old.get('with_wall_source', False)) == args.mapped_walls:
                    continue
        try:
            stats = run(Site(args.input, name), folder, args.mapped_walls)
        except Exception as exc:
            traceback.print_exc()
            stats = {'missing' if isinstance(exc, FileNotFoundError) else 'failure': repr(exc)}
        result.write_text(json.dumps({**stats, **version, 'with_wall_source': args.mapped_walls},
                                     allow_nan=False), encoding='utf-8')
        print(name, stats.get('tile'), stats.get('face_tris'), stats.get('bank_tris'),
              stats.get('missing', stats.get('failure', '')), flush=True)


def gap_runs(supported, hits, gx, gy):
    """Runs between two confirmed skin samples, parallel to local contour.

    Thin across-slope duplicates by labelling connected runs, preserving
    the longest plan extent of each. Diagonal/curved cases are conservative.
    """
    gap = np.zeros_like(hits)
    for vertical in (False, True):
        tx = (lambda x: x.T) if vertical else (lambda x: x)
        dx, dy = tx(gx), tx(gy)
        along = (abs(dx) > abs(dy)) == vertical
        use = tx(supported) & along
        candidate = use & ~tx(hits)
        y, x0 = np.where(candidate[:, 1:] & tx(hits)[:, :-1] & use[:, :-1])
        for i, j in zip(y, x0):
            last = j+1
            while last < use.shape[1] and candidate[i, last]:
                last += 1
            if last == use.shape[1] or not use[i, last] or not 2 <= last-j-1 <= 18:
                continue
            grad = np.stack((dx[i, j:last+1], dy[i, j:last+1]), axis=1)
            normal = grad / np.maximum(np.linalg.norm(grad, axis=1)[:, None], 1.e-9)
            if np.all(normal @ normal[0] >= .8):
                tx(gap)[i, j+1:last] = True
    return gap


def gap_metrics(gap):
    labels, count = ndimage.label(gap, np.ones((3, 3)))
    lengths = [2*max(k.stop-k.start for k in s) for s in ndimage.find_objects(labels)]
    return dict(gaps=count, gap_m=sum(lengths), longest_gap_m=max(lengths, default=0))


def compare(a, b, base, changed, control=False):
    if a['tile'] != b['tile'] or a['substrate_sha256'] != b['substrate_sha256']:
        raise ValueError('inconsistent geotile or substrate between runs')
    if a.get('mapped_walls', 0) != b.get('mapped_walls', 0):
        raise ValueError('different mapped walls between runs')
    fields = ['face_tris', 'collision_tris', 'contact_tris', 'bank_tris', 'face_m2', 'bank_m2',
              'protected_m2', 'clearance', 'export_mismatch', 'collision_mismatch', 'budget_omitted',
              'supported_hits_m2', 'planted_hits_m2', 'small_face', 'small_bank', 'seam_samples', 'seam_unmatched',
              'selected', 'selected_no_mesh', 'cuts', 'toe', 'shape_sha256', 'continuity', 'pitch_m',
              'before_rim', 'after_rim', 'after_clearance', 'after_clip', 'native', 'road_xy_m2',
              'face_files', 'collision_files', 'contact_files', 'bank_files', 'face_bytes', 'collision_bytes',
              'contact_bytes', 'bank_bytes']
    info = {k: a[k] for k in ('tile', 'lat0', 'lon0', 'spacing_m', 'zoom', 'fallback', 'roads', 'foundations',
                              'bridges', 'walls', 'steep', 'supported_m2', 'substrate_sha256')}
    supports = base['support']
    gaps = []
    for label, row, arr in [('before', a, base), ('after', b, changed)]:
        gap = gap_runs(supports, arr['hits'], base['gx'], base['gy'])
        data = {**{k: row[k] for k in fields}, **gap_metrics(gap)}
        info.update({f'{k}_{label}': v for k, v in data.items()})
        info['mapped_walls'] = row.get('mapped_walls', 0)
        info['mapped_wall_m2_'+label] = row.get('mapped_wall_m2', 0.)
        gaps.append(gap)
    new = changed['hits'] & ~base['hits']
    lost = base['hits'] & ~changed['hits']
    info.update(bracketed_gain_m2=4*int((gaps[0] & new).sum()), supported_gain_m2=4*int((supports & new).sum()),
                supported_loss_m2=4*int((supports & lost).sum()), built_crop_gain_m2=4*int((base['planted'] & new).sum()),
                area_delta_m2=b['face_m2']-a['face_m2'], same_shapes=int(a['shape_sha256'] == b['shape_sha256']))
    for label, code in (('built', 50), ('crop', 40), ('water', 80)):
        info[label+'_gain_m2'] = 4*int(((base['cover'] == code) & new).sum())
    bad = [k for k in ('clearance', 'protected_m2', 'collision_mismatch', 'export_mismatch', 'budget_omitted')
           if b[k] > a[k]]
    if info['mapped_wall_m2_after'] > info['mapped_wall_m2_before']:
        bad.append('mapped wall overlap')
    for field in ('headroom', 'wall_solid', 'contact_wall'):
        if field in b:
            info[field+'_after'] = b[field]
            if b[field]:
                bad.append(field)
    selected = any(r['face_tris'] or r['selected'] or r['bank_tris'] for r in (a, b))
    eligible = int(selected and not control)
    if bad or (control and (new.any() or b['bank_tris'] > a['bank_tris'] or b['face_tris'] > a['face_tris'])):
        status, reason = 'regressed', ', '.join(bad) or 'new rock on a control'
    elif a['face_tris'] and not b['face_tris']:
        status, reason = 'regressed', 'lost the existing face'
    elif b['selected_no_mesh'] or b['seam_unmatched'] or b['collision_mismatch'] or b['export_mismatch']:
        status, reason = 'unresolved', 'check seam, selected face or export'
    elif control:
        status, reason = 'unchanged', 'no additional rock'
    elif info['supported_loss_m2'] > info['supported_gain_m2'] or info['gap_m_after'] > info['gap_m_before']:
        status, reason = 'unresolved', 'review lost support or a change in gap length'
    elif a['bank_tris'] and not b['bank_tris']:
        status, reason = 'improved', 'separate angular overlay withdrawn'
    elif info['bracketed_gain_m2'] or info['supported_gain_m2'] > info['supported_loss_m2']:
        status, reason = 'improved', 'additional coverage of corroborated terrain'
    elif info['gap_m_after']:
        status, reason = 'unresolved', 'two-sided support gap remains'
    elif not selected and a['supported_m2'] >= 24:
        status, reason = 'unresolved', 'steep source but no accepted profile'
    elif not selected:
        status, reason = 'unchanged', 'no accepted profile and little corroborated relief'
    elif info['same_shapes']:
        status, reason = 'unchanged', 'identical serialized shapes'
    else:
        status, reason = 'unresolved', 'geometry changed without clear improvement'
    return dict(info, eligible=eligible, status=status, reason=reason)


def paired(args, row):
    name = row['name']
    paths = [args.output/k/name for k in ('before', 'after')]
    docs = [json.loads(path.with_suffix('.json').read_text(encoding='utf-8')) for path in paths]
    for d in docs:
        for k in ('missing', 'failure'):
            if k in d:
                return dict(status='missing' if k == 'missing' else 'failed', failure=d[k], reason=d[k])
    with np.load(paths[0].with_suffix('.npz')) as base, np.load(paths[1].with_suffix('.npz')) as changed:
        out = compare(*docs, base, changed, row['group'] == 'control')
        if args.preview and (name in args.preview or 'all' in args.preview):
            from audit_fr_cliff_view import preview
            dst = args.output/'views'/(name+'.jpg')
            dst.parent.mkdir(exist_ok=True)
            out.update(preview(dst, row, out, base, changed, raster))
            out['preview'] = f'{args.output.name}/views/{dst.name}'
    return out


def totals(rows, *fields):
    statuses = ('missing', 'failed', 'improved', 'regressed', 'unchanged', 'unresolved')
    table = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        summary = table.setdefault(key, Counter(dict.fromkeys(
            ('candidates', 'eligible', 'excluded', 'undetermined', *statuses), 0)))
        status = row['status']
        if status not in statuses:
            raise ValueError(status)
        summary['candidates'] += 1
        summary[status] += 1
        if str(row.get('eligible')) == '1':
            summary['eligible'] += 1
        elif status == 'unchanged' and str(row.get('eligible')) == '0':
            summary['excluded'] += 1
        else:
            summary['undetermined'] += 1
        if status in ('missing', 'failed'):
            continue
        if row['group'] == 'shore':
            summary['no_channel_level'] += int(int(row['wet_samples'])+int(row['bank_samples']) == 0)
        else:
            for stage in ('before', 'after'):
                if 'face_tris_'+stage in row:
                    empty = not int(row['face_tris_'+stage])
                    summary['zero_face_'+stage] += int(empty)
                    summary['zero_face_and_bank_'+stage] += int(empty and not int(row['bank_tris_'+stage]))
    return [{**dict(zip(fields, key)), **value} for key, value in sorted(table.items())]


def merge_control(out, hydro):
    # Controls count once and must have a result from each applicable path.
    out.update(shore_status=hydro['status'], shore_reason=hydro['reason'])
    out.update({k: v for k, v in hydro.items() if k not in out and k != 'preview'})
    if hydro['status'] in ('failed', 'missing', 'regressed', 'unresolved') and out['status'] == 'unchanged':
        out.update(status=hydro['status'], reason=hydro['reason'], failure=hydro.get('failure', ''))


def measurements(rows):
    """Summable fields only. Keep controls and replays out of treatment totals."""
    values = ('face_tris', 'collision_tris', 'bank_tris', 'contact_tris', 'face_files',
              'collision_files', 'bank_files', 'contact_files', 'face_bytes', 'collision_bytes',
              'contact_bytes', 'bank_bytes', 'face_m2', 'bank_m2', 'gaps', 'gap_m', 'small_face',
              'small_bank', 'seam_samples', 'seam_unmatched', 'clearance', 'collision_mismatch',
              'protected_m2', 'mapped_wall_m2', 'selected_no_mesh', 'budget_omitted',
              'export_mismatch', 'supported_hits_m2', 'teeth')
    keys = [k+'_'+stage for k in values for stage in ('before', 'after')]
    keys += ['headroom_after', 'wall_solid_after', 'contact_wall_after', 'supported_gain_m2', 'supported_loss_m2',
             'built_gain_m2', 'crop_gain_m2', 'water_gain_m2', 'bracketed_gain_m2', 'changed_caps', 'changed_wet_ground']
    for group in sorted({r['group'] for r in rows}):
        for split in ('dev', 'held', 'all'):
            tested = [r for r in rows if r['group'] == group and (r['split'] == split or split == 'all')
                      and r['status'] not in ('failed', 'missing')]
            if tested:
                data = dict(group=group, split=split, measured=len(tested))
                for k in keys:
                    if all(r.get(k, '') != '' for r in tested):
                        data[k] = sum(float(r[k]) for r in tested)
                yield data


def report(args, rows, splits):
    hydro = {}
    if args.shore:
        for split in splits:
            for result in read_csv(args.shore/(split+'.csv')):
                if result['name'] in hydro:
                    raise ValueError('duplicate shoreline result')
                hydro[result['name']] = result
    seen, results = set(), []
    for row in rows:
        name = row['name']
        try:
            if row['group'] == 'shore':
                out = hydro[name]
            else:
                out = paired(args, row)
                if row['group'] == 'control' and args.shore:
                    merge_control(out, hydro[name])
        except Exception as exc:
            traceback.print_exc()
            out = dict(status='failed', failure=repr(exc), reason='missing or invalid comparison')
        if name in seen or ('tile' in out and out['tile'] and out['tile'] in seen):
            raise ValueError(f'duplicate site or tile {name}')
        seen.add(name)
        if out.get('tile'):
            seen.add(out['tile'])
        inputs = {('source_'+k if k in ('roads', 'buildings', 'water') else k): v for k, v in row.items()}
        results.append({**inputs, 'preview': '', 'failure': '', **out})
    for title, dimensions in [('sites', ()), ('groups', ('group',)), ('regions', ('group', 'region')),
                              ('splits', ('group', 'split'))]:
        data = totals(results, *dimensions) if dimensions else results
        write_csv(args.output/(title+'.csv'), data)
        if title == 'groups':
            for r in data:
                print(r)
    write_csv(args.output/'measurements.csv', list(measurements(results)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('before', 'after', 'compare'))
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--split', default='dev', choices=('dev', 'held', 'both'))
    parser.add_argument('--tree', type=Path, default=Path.cwd())
    parser.add_argument('--regional', type=Path)
    parser.add_argument('--shore', type=Path)
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--preview', nargs='+')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--mapped-walls', action=argparse.BooleanOptionalAction, default=True,
                        help='include survey infrastructure sidecars')
    args = parser.parse_args()
    splits = ('dev', 'held') if args.split == 'both' else [args.split]
    rows = [row for split in splits for row in read_csv(args.input / (split+'.csv'))
            if not args.only or row['name'] in args.only]
    if not rows or any(not r['name'].isalnum() for r in rows):
        parser.error('empty or invalid site list')
    if args.stage == 'compare':
        report(args, rows, splits)
    else:
        generate(args, rows)


if __name__ == '__main__':
    main()

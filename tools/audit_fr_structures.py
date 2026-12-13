"""Offline French structure regression audit. Bounded selections can be sharded by department.

    python tools/audit_fr_structures.py --at 47.92890 1.88319 --radius 100 \
        --cache MAP_CACHE --release 2026-11-18.0 --fetch --out structures.json

Without --fetch the audit needs cached map, border and elevation data. Select
multiple --at LAT LON or --bbox W S E N. Use --generated to replay selected
building meshes, collision and Forest rows. No game installation is needed.
"""
import argparse
import gc
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
import audit_fr_infrastructure as infrastructure  # noqa: E402


def overlaps(xy, items, origin):
    """Actual unmasked shell rings, including parts. Exclude true courtyard openings."""
    import buildings
    q = np.subtract(xy, origin)
    return [dict(cls=spec.cls, height=float(spec.height)) for spec, _, _ in items
            if buildings._inside(spec.ring, q)
            and not any(buildings._inside(hole, q) for hole in (spec.holes or ()))]


def foundations(props, items, ground, box):
    import worldprops
    for group, x, y, z, yaw, _, height, *_ in props:
        if group != worldprops.FR_WATER_GROUP:
            continue
        scale = height / worldprops.FR_WATER_H
        samples = ground(*worldprops.water_support(x, y, height).T)
        if not np.all(np.isfinite(samples)):
            yield dict(x=x, y=y, issues=['incomplete_ground'])
            continue
        diff = z - samples
        gap = float(diff.max()) - scale * worldprops.FR_SKIRT
        buried = -float(diff.min()) - .18 * scale
        shells = {name: overlaps((x, y), values, box[:2]) for name, values in items.items()}
        issues = []
        if any(shells.values()):
            issues.append('overlapping_generic_geometry')
        if gap > .01:
            issues.append('unsupported_foundation')
        if buried > .01:
            issues.append('buried_apron')
        yield dict(x=x, y=y, z=z, height=height, ground_min=float(samples.min()), ground_max=float(samples.max()),
                   samples=len(samples), support_gap=max(0., gap), apron_intrusion=max(0., buried),
                   overlapping_shells=shells, issues=issues)


def replay(md, terrain, tile, keys, cells):
    import frstructureowners
    import buildings
    import frfoundations
    import roadmesh
    import worldprops

    frame, box = tile.frame, tile.box
    _, _, elev, q, _, _ = infrastructure.build_site(md, terrain, frame.lat0, frame.lon0)
    elev = frfoundations.wrap(md, terrain, frame, box, elev)

    def ground(x, y):
        return roadmesh.drawn_ground(frame, elev, np.column_stack((x, y)), q)

    props, skip = worldprops.tile_props(frame, tile, None, md, elev, ground=ground)
    plazas = []
    items, custom = buildings.road_tile_items(frame, tile, None, md, elev, skip=skip, toll_plazas=plazas)
    bld, _ = buildings.road_tile(frame, tile, None, md, elev, items=items, custom=custom)
    far, _, _ = buildings.far_items(frame, tile, None, md, elev)
    lite = buildings.pack_meshes(far)
    sky = buildings.sky_items(frame, box, keys, md, elev, own=box)
    sets = dict(near=items, far=far)
    if sky is not None:
        sets['skyline_filter'] = sky[0]
    towers = list(foundations(props, sets, ground, box))
    records = [asdict(c) for c in frstructureowners.emitted_claims(frame, box, cells, items)]
    return dict(towers=towers, plazas=len(plazas), near=len(items), far=len(far), transformed=records,
                skyline_filter=len(sky[0]) if sky else None,
                near_triangles=sum(len(mesh[2]) for mesh in bld[0]) if bld else 0,
                collision_triangles=len(bld[2][2]) if bld and bld[2] else 0,
                far_triangles=sum(len(mesh[2]) for mesh in lite), boxes=len(bld[1]) if bld else 0,
                tall_shells=[dict(cls=s.cls, height=float(s.height)) for s, _, _ in items if s.height >= 80.],
                masts=[p[:7] for p in props if p[0] == 'celltower'])


def audit(md, terrain, tile):
    import buildings
    import countrybounds
    import roads

    start = time.perf_counter()
    frame, box = tile.frame, tile.box
    if countrybounds.bundled().at(frame.lat0, frame.lon0) != 'FR':
        raise ValueError(f'{tile.key}: outside France or no border data')
    keys = list(roads.cells_of_tile(frame, tile, None, margin=0.))
    buildings.measured_wait(md, keys)
    layers = ('buildings', 'building_parts', 'infrastructure')
    cells = [md.cell(key, layers=layers, kind='demand') for key in keys]
    claims = []
    buildings._specialized_building_ids(frame, box, cells, claims=claims)
    rows = []
    for c in claims:
        if not tile.owns(*c.xy):
            continue
        lat, lon, _ = frame.enu_to_geodetic(*c.xy, 0.)
        rows.append(dict(**asdict(c), lat=float(lat), lon=float(lon)))
    data = dict(key=tile.key, claims=rows)
    if terrain is not None:
        generated = data['generated'] = replay(md, terrain, tile, keys, cells)
        for c in rows:
            if c['kind'] != 'water_tower':
                continue
            matched = [t for t in generated['towers']
                       if np.hypot(t['x']-c['xy'][0], t['y']-c['xy'][1]) < .05]
            c['issues'] = matched[0]['issues'] if len(matched) == 1 else ['missing_or_duplicate_tower']
    data['seconds'] = time.perf_counter() - start
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--at', type=float, nargs=2, action='append', default=[])
    p.add_argument('--bbox', type=float, nargs=4)
    p.add_argument('--radius', type=float, default=0.)
    p.add_argument('--generated', action='store_true')
    p.add_argument('--fetch', action='store_true')
    p.add_argument('--release', required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not a.at and not a.bbox:
        p.error('Select at least one --at or --bbox')
    os.environ['BNE_FR_ROADS'] = os.environ['BNE_EU_ROAD_DETAILS'] = 'on'
    import dem
    import geotiles
    import mapdata
    import netfetch
    selected = infrastructure.selection(a.at, a.radius, a.bbox)
    selected.update({geotiles.tile_of(*site): [] for site in a.at})
    md = mapdata.MapData(str(a.cache), release=a.release, use_switch=True, fetcher=netfetch.Fetcher(offline=not a.fetch))
    try:
        terrain = dem.Dem(str(a.cache / 'dem'), fetcher=md.fetcher) if a.generated else None
        tiles = []
        for key in sorted(selected):
            tiles.append(audit(md, terrain, geotiles.GeoBox(*key)))
            if terrain is not None:
                # Grader caches capture their own callbacks. Release a completed
                # geotile before starting a distant, unrelated source region.
                gc.collect()
        report = dict(release=md.release, tiles=tiles, source='Overture Maps, © OpenStreetMap contributors, IGN',
                      scope='Source ownership. Generated mode adds road-tile building and terrain replay, '
                            'skyline filter on those tiles, no engine, remote models or bridge structure rendering.')
        a.out.write_text(json.dumps(report, ensure_ascii=False, default=float, allow_nan=False, indent=2)+'\n',
                         encoding='utf-8')
    finally:
        md.close()


if __name__ == '__main__':
    main()

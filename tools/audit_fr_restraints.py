"""Compare delivered French road protection across independent compact survey windows.

Use the same 410 m Map Features + 830 m DEM samples as fr_cliff_sample, setting
LAYERS to ('roads', 'infrastructure', 'buildings'). Inputs are data, never criteria
for generation. csv headers: site,split. Bounded grade replay, no live streaming.
"""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', nargs='+', required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    repo = args.tree.resolve()
    os.environ.update(BNE_FR_ROADS='on', BNE_EU_ROAD_DETAILS='on', BNE_FR_HOUSES='on',
                      BNE_FR_HOUSES_INFER='on', BNE_TOWNSIGNS='off', BNE_TELEMETRY='off', BNE_ROOT=str(repo))
    sys.path[:0] = [str(repo/'server'), str(repo/'tools'), str(repo)]
    import earthfast
    import roads
    import furniture
    import audit_fr_infrastructure as au
    import fr_corridor_checks as check
    import fr_cliff_sample as m
    import audit_fr_cliff
    import geotiles
    import geodesy
    import roadmesh
    import guardrails
    print(earthfast.__file__, flush=True)
    for module in (guardrails, roads, earthfast, au):
        assert Path(module.__file__).resolve().is_relative_to(repo), module.__file__

    class Window(m.Site):
        # Bound distant parts of long through-roads to the survey coverage.
        def sample(self, lat, lon):
            return super().sample(np.clip(lat, self.lat-.0068, self.lat+.0068),
                                  np.clip(lon, self.lon-.0093, self.lon+.0093))

        def layer(self, name):
            centre = m.mapcells.cell_of(self.lat, self.lon)
            keys = [centre, *centre.neighbours()]
            cells = {}
            for i in range(int(self.data[name])):
                f = m.mapgeom.Features.from_arrays(name, self.data, f'{name}.{i}.')
                # Acquire localized each feature set about the source cell.
                def discrepancy(k):
                    frame = geodesy.EnuFrame(*k.center())
                    lon, lat = f.lonlat[0]
                    return np.linalg.norm(np.array(frame.geodetic_to_enu(lat, lon, 0.)[:2])-f.en[0])
                key = min(keys, key=discrepancy)
                assert discrepancy(key) < .05 and key not in cells
                cells[key] = f
            return cells

    def run(name):
        with patch.object(m, 'frames', return_value=[(name,)]):
            sp = Window(args.data/'clips', name)
        tile = geotiles.GeoBox(*geotiles.tile_of(sp.lat, sp.lon))
        frame = tile.frame
        ground, rings, _ = sp.load(frame)
        elev = audit_fr_cliff.grade_roads(frame, ground, sp.sample, rings)
        streets, features = sp.layer('roads'), sp.layer('infrastructure')
        cell = streets.get
        site = (cell, features.get, elev, 1/64,
                roads.ChainStore(roads.BridgeProfiles, cell, elev), roads.ChainStore(roads.TunnelProfiles, cell, elev))
        # The clipped capture stores each feature once, in its first intersecting cell.
        keys = sorted(set(streets).union(features))
        with patch.object(roads, 'cells_of_tile', return_value=keys):
            obj, timing = au.tile_rows(None, site, tile)
        # Final ground paint is draped. Source vertices can be hundreds
        # of metres apart. Their straight Z chord is neither the pavement
        # nor a valid reference for the level screen. Keep XY, arc and
        # ownership unchanged, sampling the same terrain as the beams.
        paths = []
        for fid, spec, p, lon in obj.roads:
            ss = furniture._arclen(p)
            if len(p) > 1 and np.max(np.diff(ss)) > 4.:
                stations = np.unique(np.r_[ss, np.arange(0., ss[-1], 4.)])
                dense, _ = furniture._at(p, stations)
                local = (np.abs(dense[:, :2]) <= 190.).all(1)
                dense[local, 2] = roadmesh.drawn_ground(frame, elev, dense[local, :2], 1/64)
                p = dense
            paths.append((fid, spec, p, lon))
        obj.roads = paths
        with patch.object(check, '_group', lambda rows, row: rows.append(row)):
            rows = obj.check([], [])
        road_lines = [(str(fid), float(spec.width), p.tolist()) for fid, spec, p, _ in obj.roads]
        decks = [(str(fid), float(spec.width), np.c_[p,z].tolist()) for fid, spec, p,z,_ in obj.decks]
        parapets = [(str(run.get('fr_rail') or 'standard'), np.c_[check.parapet_axis(run), run['z']].tolist())
                    for run in obj.parapets]
        edges = []
        for src, rr in zip(('mapped', 'outer', 'median'), obj.barriers):
            if not rr:
                continue
            a = np.array(rr, float)
            t = np.where(np.isin(a[:, 0], list(guardrails.ALONG_Y))[:, None], a[:, 11:14], a[:, 8:11])
            samples = a[:, None, 1:4] + np.array([-1.5, 0., 1.5])[None, :, None]*t[:, None]
            z = roadmesh.drawn_ground(frame, elev, samples.reshape(-1, 3)[:, :2], 1/64)
            for r, q, h in zip(rr, samples, np.asarray(z).reshape(-1, 3)):
                edges.append([src, list(r), (q[:, 2]-h).tolist()])
        ll = [[r['start'][1],r['start'][0]] for r in rows]
        if rows:
            lat, lon = np.asarray(ll).T
            x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
            built = sp.urban(lat, lon)
            for i, r in enumerate(rows):
                r['xy'] = [float(x[i]),float(y[i])]
                r['urban'] = bool(built[i]) if sp.raster.data.size > 1 else None
        return dict(rows=rows, metrics=timing, edges=edges, roads=road_lines, decks=decks, parapets=parapets, box=tuple(tile.box),
                    origin=[frame.lat0, frame.lon0], zoom=sp.zoom)

    args.out.mkdir(parents=True, exist_ok=True)
    names = []
    for filename in ('known.csv', 'selection.csv'):
        with open(args.data / 'evidence' / filename, encoding='utf-8') as stream:
            names.extend(r['site'] for r in csv.DictReader(stream) if r['split'] in args.split)
    failed = []
    for name in names[:args.limit]:
        path = args.out/(name+'.json.gz')
        if path.is_file():
            continue
        try:
            data = run(name)
            with gzip.open(path.with_suffix('.tmp'), 'wt') as stream:
                json.dump(data, stream, allow_nan=False, default=lambda v:v.item())
            path.with_suffix('.tmp').replace(path)
            print(name, len(data['rows']), len(data['edges']), flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
    if failed:
        sys.exit(f'Incomplete {failed}')


if __name__ == '__main__':
    main()

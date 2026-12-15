"""Replay public toll and freight panels from a preselected source CSV.

Use tools/fr_cliff_sample.py's pinned Overture release and Mapterhorn tiles.
The experiment uses the central map cell, its graded ground roads and two
levels of tile ownership. It excludes online augmentation, adjacent cells,
the full regional solve and the client. Distances to the source boundary
are reported so limited evidence cannot be mistaken for an empty facility.
Run with BNE_REGIONAL_DIR and the French tester environment. To compare an
older tester, select its server directory with PYTHONPATH.
"""

import argparse
import csv
import inspect
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import map_coordinates

from fr_cliff_sample import RELEASE, decoded, features, fetch_dem, map_tile
import areaprops
import buildings
import frtolls
import frtollsites
import frtollsource
import geodesy
import grading
import mapcells
import netfetch
import pmtiles
import regionaldata
import signplacement
import signroads
import surface
import worldprops


class Replay:
    def __init__(self, cache, reader, row, fetch):
        lat, lon = float(row['lat']), float(row['lon'])
        self.frame = geodesy.EnuFrame(lat, lon)
        self.key = mapcells.cell_of(lat, lon)
        self.layers = {}
        layers = ['roads', 'buildings']
        if row['area'] == 'G':
            layers.extend(['water', 'land_use', 'infrastructure'])
        if fetch:
            fetch_dem(cache, reader.fetcher, self.key)
            for layer in layers:
                map_tile(reader, layer, self.key)
        self.dem = decoded(cache, self.key)
        for layer in layers:
            data = features(reader, layer, self.key)
            data.localize(geodesy.EnuFrame(*self.key.center()))
            self.layers[layer] = data
        self.context = signroads.Context(lambda k: self.layers['roads'] if k == self.key else None)
        self.roads = surface._roads_list_enu(self.frame, [self.layers['roads']], quick=True)
        self.pack = self._grades()
        edges = np.asarray(self.key.bounds()).reshape(2, 2)
        self.edge = round(float(np.min(np.abs(self.frame.geodetic_to_enu(*edges[:, ::-1].T, 0.)[:2]))), 1)

    def cell(self, key, layers=(), kind='demand'):
        return SimpleNamespace(layers=self.layers if key == self.key else {}, key=key)

    def sample(self, lat, lon):
        x, y = mapcells.tile_xy(lat, lon)
        pixels = np.asarray([((y-self.key.y)*512-.5).ravel(), ((x-self.key.x)*512-.5).ravel()])
        return map_coordinates(self.dem, pixels, order=1, mode='nearest').reshape(x.shape)

    def _grades(self):
        segments, identities = [], []
        for fid, spec, pts, _ in self.roads:
            for xy in grading.clip_polyline(pts[:, :2], (-650., -650., 650., 650.)):
                lat, lon, _ = self.frame.enu_to_geodetic(*xy.T, 0.)
                segments.append((np.column_stack((lon, lat)), spec))
                identities.append(fid)
        plans = grading.plan_roads(self.frame, segments, self.sample)
        labels, items = {}, []
        for fid, (_, spec), plan in zip(identities, segments, plans, strict=True):
            if plan is not None:
                plan.rid = labels.setdefault(fid, len(labels))
                plan.rank = grading.grade_rank(spec)
                items.append((fid, spec, plan))
        if not items:
            return None
        ids, specs, plans = zip(*items)
        grading.snap_junctions(list(plans), list(specs))
        grading.hairpin_cores(list(zip(ids, plans)), list(specs), self.frame)
        return grading.PlanPack(list(plans))

    def graded(self, lat, lon):
        z = np.asarray(self.sample(lat, lon), float)
        if self.pack is None:
            return z
        x, y, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
        return grading.grade_points(x.ravel(), y.ravel(), z.ravel(), self.pack, lift=grading.ROAD_LIFT).reshape(z.shape)

    def ground(self, x, y):
        return areaprops._z(self.frame, self.graded, x, y)

    def toll(self, box):
        stock = buildings.stock_toll_roof_ids(self.frame, box, [self.layers['buildings']])
        sites = frtollsites.tile_plans(self, self.frame, box, self.graded, self.context, stock_roofs=stock)
        mesh = frtollsites.add_plazas(None, sites, (*box[:2], 0.))
        return [(s.id, *s.centre) for s in sites], (stock, sites, mesh)

    def yard(self, box):
        placed = []
        worldprops._containers(self.frame, self.layers['land_use'], None, box,
                               lambda: worldprops._building_rings(self.frame, [(self.layers['buildings'], None)]),
                               lambda: worldprops._polylines(self.frame, [(self.layers['roads'], None)]), placed)
        placed.sort(key=lambda b: (b['x'], b['y']))
        supports = {'yard_ground': self.ground} if 'yard_ground' in inspect.signature(areaprops.tile_rows).parameters else {}
        rows = areaprops.tile_rows(self.frame, box, self, self.graded, roads=self.roads, country='FR', keys=[self.key],
                                   french_yards=areaprops.yard_surfaces((), (), (), (), (), ()),
                                   obstacles=signplacement.Context(), **supports)
        cargo = [('container', p['x'], p['y'], 0, p['yaw']) for p in placed[:worldprops.CONT_TILE_MAX]]
        cargo.extend(tuple(r[:5]) for r in rows if r[0] in ('stack', 'container', 'fr_yard_iso20', 'fr_yard_iso40'))
        return cargo, None

    def inspect(self, row, repeat):
        toll = row['area'] == 'E'
        call = self.toll if toll else self.yard
        a = 128. if toll else 200.
        box = (-a, -a, a, a)
        original, details = call(box)
        times, stable = [], True
        for _ in range(repeat):
            start = time.thread_time()
            second, _ = call(box)
            times.append((time.thread_time()-start)*1000)
            stable &= original == second
        quadrants = [(x, y, x+a, y+a) for x in (-a, 0.) for y in (-a, 0.)]
        split = [r for b in reversed(quadrants) for r in call(b)[0]]
        result = dict(row, cell=str(self.key), edge_m=self.edge, cpu_ms=round(float(np.median(times)), 3),
                      warm_p95_ms=round(float(np.percentile(times, 95)), 3), reload=int(stable),
                      seams=int(sorted(original) == sorted(split)))
        if toll:
            stock, sites, mesh = details
            parts = [v for site in sites for v in site.modules or [site]]
            data = self.layers['buildings']
            records = [data.attrs['src_record'][i] for i, key in enumerate(data.ids) if str(key) in stock]
            return dict(result, nodes=len(frtollsource.nodes(self.frame, box)),
                        gantries=len(frtollsource.gantries(self.frame, box)),
                        roofs=len(stock), owned=' '.join(records), modules=len(parts),
                        ids=' '.join(v.id for v in parts),
                        directions=' '.join(str(l.direction) for v in parts for l in v.lanes),
                        pads=sum(frtolls._pad_usable(p, v.lanes) for v in parts for p in v.pads),
                        rejected=sum(not frtolls._pad_usable(p, v.lanes) for v in parts for p in v.pads),
                        lanes=sum(len(v.lanes) for v in parts),
                        unmatched=sum(len(v.unmatched_equipment) for v in parts),
                        triangles=len(mesh[0][0].t) if mesh else 0)
        places = areaprops._places(self.frame, self, [self.key], french_yards=True)
        def count(kind):
            return sum(areaprops._meets(box, p[3]) for p in places.get(kind, ()))
        return dict(result, yards=count('industry'), terminals=count('terminal'), containers=len(original),
                    short=sum(v[0] == 'fr_yard_iso20' for v in original),
                    long=sum(v[0] == 'fr_yard_iso40' for v in original),
                    positions=' | '.join(f'{g} {x:.2f} {y:.2f} {z:.2f} {yaw:.1f}' for g, x, y, z, yaw in original))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--split', choices=['dev', 'held', 'all'], default='dev', help='dev includes known references')
    parser.add_argument('--repeat', type=int, default=4)
    parser.add_argument('--fetch', action='store_true', help='retrieve missing pinned source tiles')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    (args.cache / 'dem').mkdir(exist_ok=True, parents=True)
    fetcher = netfetch.Fetcher(offline=not args.fetch)
    regionaldata.configure(str(args.cache), fetcher)
    reader = pmtiles.Reader(str(args.cache), fetcher, release=RELEASE)
    try:
        with args.selection.open(encoding='utf-8-sig') as stream, args.out.open('w', newline='', encoding='utf-8') as output:
            writer = None
            for row in csv.DictReader(stream):
                if args.split != 'all' and (row['split'] == 'held') != (args.split == 'held'):
                    continue
                result = Replay(args.cache, reader, row, args.fetch).inspect(row, args.repeat)
                if writer is None:
                    writer = csv.DictWriter(output, result)
                    writer.writeheader()
                writer.writerow(result)
                output.flush()
    finally:
        reader.close()


if __name__ == '__main__':
    main()

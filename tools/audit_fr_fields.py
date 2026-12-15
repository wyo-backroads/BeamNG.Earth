"""Replay French agricultural masks on a registered set of z14 source cells.

Supply CSV columns site,cluster (14/x/y),region,split,lat,lon and an offline
PMTiles cache. Optional --cover roots contain fr_cliff_sample WorldCover
windows named SITE.npz. Count only the intersection of the two sources.
The audit isolates land-use precedence from grading, road and canopy placement.
"""
import argparse
import csv
from pathlib import Path
import os
import sys
from time import process_time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--sites", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--cover", type=Path, nargs="*", default=[])
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.tree.resolve()
    sys.path.insert(0, str(root / "server"))
    os.environ.update(BNE_ROOT=str(root), BNE_FR_ROADS="on", BNE_TELEMETRY="off")
    import farmheight
    import farmmask
    import farmrelief
    import frcrops
    import geodesy
    import mapcells
    import maprasters
    import netfetch
    import pmtiles
    import surface
    import vegoverhaul

    protected = {"orchard", "vineyard", "pitch", "grass", "meadow", "pasture", "park", "track"}
    reader = pmtiles.Reader(str(args.cache), netfetch.Fetcher(offline=True), release=args.release)

    def audit(row):
        key = mapcells.CellKey(*map(int, row["cluster"].split("/")))
        f = reader.query("land_use", key)[0]
        frame = geodesy.EnuFrame(*key.center())
        f.localize(frame)
        # Stay inside a single cell. Cropped polygons retain their source ID and holes.
        west, south, east, north = key.bounds()
        x, y, _ = frame.geodetic_to_enu(north, east, 0.)
        size = 4.
        half = int(min(abs(x), abs(y)) / size) - 1
        p = np.arange(-half, half + 1) * size
        lat, lon = farmheight._coords(frame, p, p)
        cover = np.zeros(lat.shape, np.uint8)
        for directory in args.cover:
            path = directory / (row["site"] + ".npz")
            if path.exists():
                with np.load(path, allow_pickle=False) as raw:
                    cover = maprasters.Raster(raw['wc'], 'EPSG:4326', *raw['geo']).sample(lon, lat)
                break
        valid = (cover != 0) & (lon > west) & (lat > south)
        transform = surface.grid_affine(lat, lon)

        def footprint(classes):
            mask = farmmask.raster([f], transform, lat.shape, extra_crops=((classes, 9, None),))
            return np.zeros_like(valid) if mask is None else mask == 9

        managed = footprint(protected)
        arable = footprint({"farmland"}) & ~managed
        gardens = footprint({"garden"})
        classes = f.attrs["class"]
        crop = (cover == 40) & valid
        for on in (False, True):
            vegoverhaul.ON = on
            start = process_time()
            generic, known = frcrops.open_fields(f)
            idx = surface.classify(cover, np.zeros_like(lat), size, lat, lon)
            painted = surface.paint_fields(idx, lat, lon, [f])
            material = np.isin(painted, (surface.CROP, surface.FRENCH_CROP))
            relief = farmrelief.offset(frame, lat, lon, [f], cover, origin=(p[0], p[0]), square=size)
            ridges = np.zeros_like(valid) if relief is None else abs(relief) > .005
            elapsed = process_time() - start
            stats = dict(row, overhaul=int(on), cpu_ms=round(1000 * elapsed, 2),
                         mapped=int(len(f)), regional=sum(farmmask.coarse(f, i) for i in range(len(f))),
                         eligible=int(generic.sum()), managed_records=int(np.isin(classes, tuple(protected)).sum()),
                         orchards=int((classes == "orchard").sum()), vineyards=int((classes == "vineyard").sum()),
                         specialized_omitted=int((~known & np.isin(classes, ("orchard", "vineyard"))).sum()))
            for label, mask in (("covered", valid), ("managed", managed), ("crop_cover", arable & crop),
                                ("managed_crop", managed & material), ("managed_ridge", managed & ridges),
                                ("retained_crop", arable & crop & material), ("arable_ridge", arable & ridges),
                                ("crop_in_gardens", arable & crop & material & gardens)):
                stats[label + "_m2"] = int((valid & mask).sum() * size * size)
            yield stats

    try:
        with args.sites.open(encoding="utf-8-sig") as src, args.out.open("w", newline="") as out:
            writer = None
            for row in csv.DictReader(src):
                if row["split"] != args.split:
                    continue
                for result in audit(row):
                    if writer is None:
                        writer = csv.DictWriter(out, result.keys())
                        writer.writeheader()
                    writer.writerow(result)
                out.flush()
    finally:
        reader.close()


if __name__ == "__main__":
    main()

"""Supplement source windows with the water grid and the centred 3×3 map cells."""
import argparse
import functools
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from fr_cliff_sample import RELEASE, features, fetch_dem, frames, mapcells, netfetch, pmtiles, maprasters, acquire


def water_keys(key):
    return [(15, key.x * 2 + i, key.y * 2 + j) for i in range(-1, 3) for j in range(-1, 3)]


def collect_water(reader, root, item, pool):
    name, lat, lon = item[:3]
    key = mapcells.cell_of(lat, lon)
    list(pool.map(functools.partial(fetch_dem, root, reader.fetcher), water_keys(key)))
    if name == "08":
        rasters = maprasters.Rasters(str(root), reader.fetcher)
        acquire(reader, rasters, root, pool,
                dict(lat=lat, lon=lon, name=name, target="known", cluster=str(key)))
    keys = [key, *key.neighbours()]
    arrays = dict(lat=lat, lon=lon, name=name, zoom=15)
    for k in keys:
        f = features(reader, "water", k, keys)
        arrays.update(f.to_arrays(str(k) + "."))
    np.savez_compressed(root / "water" / (name + ".npz"), **arrays)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--only-known", action="store_true")
    p.add_argument("--known", type=float, nargs=2, metavar=("LAT", "LON"),
                   help="Include reference view 08 using a separately supplied diagnostic location")
    args = p.parse_args()
    items = sorted((f for f in frames() if f[4] in {"shore", "control"}),
                   key=lambda f: (f[5], f[4] != "shore", f[0]))
    if args.only_known:
        if args.known is None:
            p.error("--only-known requires --known LAT LON")
        items = []
    if args.known:
        lat, lon = args.known
        if not (41 <= lat <= 52 and -6 <= lon <= 10):
            p.error("Expected reference within metropolitan France")
        items.insert(0, ("08", lat, lon))
    (args.root / "water").mkdir(parents=True, exist_ok=True)
    (args.root / "dem").mkdir(exist_ok=True)
    fetcher = netfetch.Fetcher(offline=not args.fetch)
    reader = pmtiles.Reader(str(args.root), fetcher, release=RELEASE)
    failed = []
    try:
        with ThreadPoolExecutor(4) as jobs, ThreadPoolExecutor(8) as terrain:
            work = {jobs.submit(collect_water, reader, args.root, row, terrain): row[0] for row in items}
            for task in as_completed(work):
                try:
                    task.result()
                    print(work[task], "OK", flush=True)
                except Exception as exc:
                    failed.append(work[task])
                    print(work[task], "ERROR", repr(exc), flush=True)
    finally:
        reader.close()
    if failed:
        raise SystemExit(f"Missing water inputs for {sorted(failed)}")


if __name__ == "__main__":
    run()

"""Record source coverage, input hashes and wall context for the matched audit."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import functools
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from fr_cliff_sample import (
    DEPARTMENTS, REGIONS, RELEASE, SEED, Site, bounds, dem, features, fetch_dem, geodesy, house_regions,
    mapcells, mapgeom, maprasters, netfetch, pmtiles, regionaldata, terrain_box, tile_path, write_csv,
)
from fr_cliff_sample_water import water_keys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def catalogue(root, fetcher):
    """Index public depth metadata over the departmental boundaries."""
    import mtarchive
    path = root / "download_urls.json"
    if not path.exists():
        body = fetcher.get(dem.COVERAGE_URL, max_bytes=mtarchive.LIST_MAX_BYTES).body
        dem.check_release_list(body, dem.pinned_release())
        path.write_bytes(body)
    _, index = dem.read_file_list(path.read_bytes(), dem.pinned_release())
    x, y = np.meshgrid(np.arange(-5.58, 10, .04), np.arange(41.22, 51.2, .04))
    points = np.column_stack((y.ravel(), x.ravel()))
    deps = house_regions.departments(points)
    tx, ty = mapcells.tile_xy(points[:, 0], points[:, 1], dem.COVERAGE_ZOOM)
    samples = Counter((dep, int(i), int(j)) for dep, i, j in zip(deps, tx, ty) if dep)
    areas = {dep: REGIONS[region] for region, codes in DEPARTMENTS.items() for dep in codes.split()}
    return [dict(department=dep, region=areas[dep], z6=f"6/{i}/{j}", grid_points=count,
                 archive_max_zoom=index.get((i, j), 12))
            for (dep, i, j), count in sorted(samples.items())]


def inputs(root, row):
    import roads
    site = Site(root, row["name"])
    cell = mapcells.cell_of(site.lat, site.lon)
    assert str(cell) == row["cluster"]
    files = [root / (site.name + ".npz"), root / "walls" / (site.name + ".npz")]
    files += [tile_path(root, k) for k in terrain_box(site.lat, site.lon, site.zoom)]
    if row["group"] in ("control", "shore"):
        files += [root / "water" / (site.name + ".npz")]
        files += [tile_path(root, k) for k in water_keys(cell)]
    digest = hashlib.sha256()
    for file in sorted(files):
        digest.update(f"{file.relative_to(root).as_posix()} {sha(file)}\n".encode())
    classes, tags = Counter(), Counter()
    for f in site.layers("roads"):
        classes.update(f.attrs["class"])
        for i in range(len(f)):
            tags.update(kind for _, _, kind in roads.tag_level_ranges(f, i))
    walls = Counter(c for f in site.layers("infrastructure") for c in f.attrs["class"])
    return dict(name=site.name, group=row["group"], region=row["region"], split=row["split"],
                zoom=site.zoom, files=len(files), input_sha256=digest.hexdigest(),
                motorway=classes["motorway"], secondary=classes["secondary"],
                bridges=tags["bridge"], tunnels=tags["tunnel"],
                retaining_wall=walls["retaining_wall"], all_mapped_walls=sum(walls.values()),
                cover_pct=round(100 * np.mean(site.raster.data != 0), 3))


def inventory(root, rows, regional, fetcher):
    regionaldata.configure(str(regional), netfetch.Fetcher(offline=True))
    border = regionaldata.file("country_bands.bin")
    if not border:
        raise ValueError("country_bands.bin unavailable")
    depths = catalogue(root, fetcher)
    write_csv(root / "catalogue.csv", depths)
    excluded = read_csv(root / "exclusions.csv")
    totals = []
    for region in REGIONS.values():
        sites = [r for r in rows if r["region"] == region]
        omitted = [r for r in excluded if r["region"] == region]
        count = Counter(r["group"] for r in sites)
        limits = [d for d in depths if d["region"] == region]
        totals.append(dict(region=region, surveyed=len(sites)+len(omitted), selected=len(sites),
                           excluded=sum(r["status"] == "excluded" for r in omitted),
                           failed=sum(r["status"] == "failed" for r in omitted),
                           natural=count["natural"], cut=count["cut"], shore=count["shore"],
                           control=count["control"], held=sum(r["split"] == "held" for r in sites),
                           z16=sum(r["zoom"] == "16" for r in sites),
                           coarse_controls=sum(r["target"] == "coarse" for r in sites),
                           grid_points=sum(d["grid_points"] for d in limits),
                           grid_departments=len({d["department"] for d in limits}),
                           max_zoom_at_least_16=sum(d["grid_points"] for d in limits if d["archive_max_zoom"] >= 16)))
    write_csv(root / "source_regions.csv", totals)
    write_csv(root / "input_context.csv", [inputs(root, r) for r in rows])
    release = root / "overture-pmtiles" / RELEASE
    versions = dict(seed=SEED, overture=RELEASE,
                    etags={p.parent.name: json.loads(p.read_text())["etag"] for p in sorted(release.glob("*/head.json"))},
                    regional=regionaldata.signature(), countries_sha256=sha(Path(border)),
                    departments_sha256=sha(house_regions.DATA / "fr_house_departments.bin"),
                    depth_list=dem.pinned_release(), depth_list_sha256=sha(root / "download_urls.json"),
                    dem_endpoint="Mapterhorn (unversioned)", cover=maprasters.WORLDCOVER_RELEASE)
    (root / "sources.json").write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")
    data_files = [p for directory in (root / "dem", root / "worldcover", release, root / "walls", root / "water")
                  for p in directory.rglob("*") if p.is_file()]
    data_files.extend(root.glob("*.npz"))
    with (root / "samples.sha256").open("w", encoding="utf-8") as f:
        for path in sorted(data_files):
            f.write(f"{sha(path)}  {path.relative_to(root).as_posix()}\n")
    print("Verified input sets", len(rows), "grid points", sum(d["grid_points"] for d in depths))


def wall_context(root, reader, name):
    site = Site(root, name)
    west, south, east, north = bounds(site.lat, site.lon, 420)
    keys = sorted(mapcells.cells_for_bbox(south, west, north, east))
    frame = geodesy.EnuFrame(site.lat, site.lon)
    arrays = {}
    seen = set()
    count = 0
    for key in keys:
        f = features(reader, "infrastructure", key, keys)
        wall = np.isin(f.attrs["class"], ("retaining_wall", "city_wall", "wall"))
        keep = wall & (f.kind == mapgeom.LINE) & ~np.isin(f.ids, sorted(seen))
        if not keep.any():
            continue
        f = mapgeom.take(f, keep)
        bb = f.boxes(frame)
        near = (bb[:, :2] <= 410).all(axis=1) & (bb[:, 2:] >= -410).all(axis=1)
        if not near.any():
            continue
        f = mapgeom.take(f, near)
        seen.update(f.ids)
        # Keep only classes and geometry in the offline audit file.
        f.attrs = {"class": f.attrs["class"]}
        arrays.update(f.to_arrays(f"infrastructure.{count}."))
        count += 1
    arrays["infrastructure"] = count
    np.savez_compressed(root / "walls" / (name + ".npz"), **arrays)
    return len(seen)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sensitivity(root, rows, out, fetcher):
    """Revisit the same six natural development windows with coarser input."""
    examples = []
    for code in sorted(REGIONS):
        candidates = [r for r in rows if r["group"] == "natural" and r["split"] == "dev"
                      and r["region"] == REGIONS[code]]
        if candidates:
            examples.append(max(candidates, key=lambda r: float(r["relief_m"])))
    with ThreadPoolExecutor(8) as pool:
        for zoom in (15, 12):
            base = out / str(zoom)
            (base / "walls").mkdir(parents=True, exist_ok=True)
            (base / "dem").mkdir(exist_ok=True)
            resampled = []
            for row in examples[:6]:
                site = Site(root, row["name"])
                keys = terrain_box(site.lat, site.lon, zoom)
                list(pool.map(functools.partial(fetch_dem, base, fetcher), keys))
                spacing = site.spacing * 2**(site.zoom - zoom)
                data = dict(site.data, zoom=zoom, spacing=spacing, fallback=zoom < 15)
                path = site.name + ".npz"
                np.savez_compressed(base / path, **data)
                shutil.copyfile(root / "walls" / path, base / "walls" / path)
                resampled.append(dict(row, zoom=zoom, spacing=round(spacing, 4), fallback=int(zoom < 15)))
            write_csv(base / "dev.csv", resampled)
            print("Sensitivity", zoom, len(resampled))


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--regional", type=Path)
    ap.add_argument("--walls", action="store_true")
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--resolution", type=Path, help="optional coarser input replay output folder")
    ap.add_argument("--fetch", action="store_true", help="retrieve missing public elevation data")
    opts = ap.parse_args()
    root = opts.root
    rows = read_csv(root / "dev.csv") + read_csv(root / "held.csv")
    if opts.walls:
        (root / "walls").mkdir(exist_ok=True)
        names = [r["name"] for r in rows]
        if (root / "08.npz").exists():
            names.insert(0, "08")
        reader = pmtiles.Reader(str(root), netfetch.Fetcher(offline=True), release=RELEASE)
        try:
            with ThreadPoolExecutor(4) as pool:
                counts = list(pool.map(lambda name: wall_context(root, reader, name), names))
                print("Wall inputs", len(names), "sites", sum(counts), "line features")
        finally:
            reader.close()
    if opts.resolution:
        sensitivity(root, rows, opts.resolution, netfetch.Fetcher(offline=not opts.fetch))
    if opts.inventory:
        inventory(root, rows, opts.regional or root, netfetch.Fetcher(offline=not opts.fetch))


if __name__ == "__main__":
    run()

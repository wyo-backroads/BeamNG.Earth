"""Source-only French terrain audit. No rendering or production side effects.

Run using the repository Python environment. See docs/FR_CLIFF_SAMPLING.md.
"""
from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import math
from pathlib import Path
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from fr_cliff_sample_frames import HELD, REGIONS, SEED, frames

sys.path.append(str(Path(__file__).resolve().parents[1] / "server"))
import dem
import countrybounds
import geodesy
import house_regions
import mapcells
import mapgeom
import maprasters
import netfetch
import pmtiles
import regionaldata

RELEASE = "2026-11-18.0"
LAYERS = ("roads", "buildings", "water")
DEPARTMENTS = {
    "ARA": "01 03 07 15 26 38 42 43 63 69 73 74",
    "BFC": "21 25 39 58 70 71 89 90", "BRE": "22 29 35 56",
    "CVL": "18 28 36 37 41 45", "COR": "2A 2B",
    "GES": "08 10 51 52 54 55 57 67 68 88", "HDF": "02 59 60 62 80",
    "IDF": "75 77 78 91 92 93 94 95", "NOR": "14 27 50 61 76",
    "NAQ": "16 17 19 23 24 33 40 47 64 79 86 87",
    "OCC": "09 11 12 30 31 32 34 46 48 65 66 81 82",
    "PDL": "44 49 53 72 85", "PAC": "04 05 06 13 83 84",
}


class Excluded(Exception):
    """A complete upstream survey which does not qualify."""


def tile_path(root, key):
    return root / "dem" / ("%d-%d-%d.webp" % tuple(key))


def fetch_dem(root, fetcher, key):
    path = tile_path(root, key)
    if not path.exists():
        z, x, y = key
        url = dem.MAPTERHORN["url"].format(z=z, x=x, y=y)
        data = fetcher.get(url, max_bytes=2**21).body
        if data[:4] != b"RIFF" or data[8:12] != b"WEBP":
            raise ValueError(f"invalid {key}")
        path.write_bytes(data)


def map_tile(reader, layer, cell):
    theme = pmtiles.overture.LAYERS[layer]["theme"]
    key = tuple(cell.parent(pmtiles.THEME_ZOOM[theme]))
    return reader.archive(theme).tiles([key], "demand")[key]


def survey(reader, rasters, root, frame):
    name, lat, lon, *_ = frame
    key = mapcells.cell_of(lat, lon)
    fetch_dem(root, reader.fetcher, key)
    rasters.worldcover(key)
    return [len(map_tile(reader, layer, key)) for layer in LAYERS]


@functools.lru_cache(maxsize=48)
def decoded(root, key):
    z, _, y = key
    data = tile_path(root, key).read_bytes()
    h = dem.decode_terrarium(data, 512)
    return np.asarray(dem.fill_holes(h, dem.hole_px(z, y)), np.float32)


def features(reader, layer, cell, nearby=()):
    # Bound all input reads explicitly. Decode with the project's PMTiles
    # kernel, without extending partial objects beyond the survey footprint.
    spec = pmtiles.overture.LAYERS[layer]
    z = pmtiles.THEME_ZOOM[spec["theme"]]
    keys = sorted({k.parent(z) for k in (cell, *nearby)})
    tiles = [(*k, map_tile(reader, layer, k)) for k in keys]
    text = list(spec.get("text", ()))
    if layer == "roads":
        text.append("access_restrictions")
    data = pmtiles.fast._ef.pmt_layer(
        layer, spec["type"], tiles, tuple(cell), z, text=text,
        float=list(spec.get("float", ())), boolean=list(spec.get("bool", ())),
        clip=bool(spec["clip"]), road_rules=layer == "roads", src_own=layer == "roads",
        cap=1, max_rounds=1)
    return reader._features(layer, spec, data)[0]


def mask_lines(f, key, indices):
    """Approximate proximity of the screening lattice to source geometry."""
    from scipy.ndimage import distance_transform_edt
    pixels = np.ones((512, 512), bool)
    if not len(indices):
        return np.full_like(pixels, 1e4, dtype=float)
    x, y = mapcells.tile_xy(f.lonlat[:, 1], f.lonlat[:, 0])
    xy = np.column_stack(((x - key.x) * 512, (y - key.y) * 512))
    lines = [ring for i in indices for part in f.parts(i, xy) for ring in part if len(ring) > 1]
    if not lines:
        return np.full_like(pixels, 1e4, dtype=float)
    a = np.concatenate([line[:-1] for line in lines])
    b = np.concatenate([line[1:] for line in lines])
    # Densify sparse polylines, including long straight bridge spans.
    steps = np.clip(np.ceil(np.max(abs(b-a), axis=1)), 1, 2048).astype(int)
    offsets = np.cumsum(steps) - steps
    i = np.repeat(np.arange(len(steps)), steps)
    points = a[i] + ((np.arange(len(i)) - offsets[i]) / steps[i])[:, None] * (b-a)[i]
    xx, yy = np.floor(points).astype(int).T
    ok = (xx >= 0) & (xx < 512) & (yy >= 0) & (yy < 512)
    if not ok.any():
        return np.full_like(pixels, 1e4, dtype=float)
    pixels[yy[ok], xx[ok]] = False
    return distance_transform_edt(pixels) * (key.size_m()[0] / 512)


def select(reader, rasters, root, row):
    from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter
    name, lat, lon, region, group, split, target = row
    key = mapcells.cell_of(lat, lon)
    f = {layer: features(reader, layer, key) for layer in LAYERS}
    water, roads = f["water"], f["roads"]
    d_road = mask_lines(roads, key, np.flatnonzero(
        np.isin(roads.attrs["class"], ["motorway", "trunk", "primary", "secondary",
                                       "tertiary", "residential", "unclassified", "service"])))
    d_house = mask_lines(f["buildings"], key, np.arange(len(f["buildings"])))
    river = np.isin(water.attrs["subtype"], ["river", "stream"]) | np.isin(
        water.attrs["class"], ["river", "stream"])
    d_water = mask_lines(water, key, np.flatnonzero(river & (water.kind == mapgeom.POLYGON)))
    d_line = mask_lines(water, key, np.flatnonzero(river & (water.kind == mapgeom.LINE)))
    d_any = mask_lines(water, key, np.flatnonzero(water.kind == mapgeom.POLYGON))
    pos = (np.arange(512) + 0.5) / 512
    lo = (pos + key.x) * (360 / key.n) - 180
    la = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2*(pos + key.y)/key.n))))
    cover = rasters.worldcover(key).sample(*np.meshgrid(lo, la))
    h = decoded(root, key)
    pixel = key.size_m()[0] / 512
    gradient = np.hypot(*np.gradient(h, pixel))
    relief = maximum_filter(h, 11) - minimum_filter(h, 11)
    score = np.minimum(gradient, 5) + np.minimum(relief / 30, 2)
    urban = np.minimum(d_road, d_house)
    if group == "natural":
        ok = ~np.isin(cover, [0, 40, 50, 80]) & (urban >= 24)
        score += (cover == 60) * 0.25
    elif group == "cut":
        ok = ~np.isin(cover, [0, 80]) & (urban < 32)
        score += np.maximum(0, 1 - d_road / 40)
    elif group == "shore":
        ok = (d_water < 10) | (d_line < 10)
        score = (d_water < 10)*3.0 + np.minimum(0.8, relief / 18) + np.maximum(0, 1 - d_road / 80)
    else:
        cls = {"field": 40, "wood": 10, "built": 50}.get(target)
        ok = ~np.isin(cover, [0, 80])
        if cls:
            score = uniform_filter((cover == cls).astype(float), 41) - np.minimum(1, relief / 20)
        elif target in ("beach", "rough"):
            score = np.maximum(0, 2 - d_any/50) + (1 if target == "rough" else -1) * np.minimum(1, relief / 25)
        elif target in ("fill", "masonry"):
            score = np.maximum(0, 1 - d_road / 40) + (cover == 50) * 0.5 + np.minimum(0.5, relief / 20)
        else:
            score = -relief
    # Keep away from clipped vector boundaries and leave a water probe apron.
    distance = np.minimum(pos, 1-pos) * key.size_m()[0]
    margin = np.minimum(distance[:, None], distance[None, :])
    ok &= np.isfinite(score)
    # Supplemental border search only if the interior contains no mapped
    # reach. Keep a 10 m apron beyond the 120 m shoreline evaluation.
    apron = 130 if group == "shore" and not np.any(ok & (margin > 195)) else 195
    ok &= margin > apron
    if not ok.any():
        raise Excluded("no suitable source pixel in frame")
    # Break ties only within 1/100 of the top score.
    flat = np.flatnonzero(ok & (score >= score[ok].max() - 0.01))
    draw = int(hashlib.sha256(f"{SEED}/{name}".encode()).hexdigest(), 16)
    j, i = divmod(int(flat[draw % len(flat)]), 512)
    if countrybounds.bundled().at(la[j], lo[i]) != "FR":
        raise Excluded("selected pixel outside French country polygon")
    dep = house_regions.department(la[j], lo[i])
    if dep:
        region = next(area for area, codes in DEPARTMENTS.items() if dep in codes.split())
    if (region in HELD) != (split == "held"):
        raise Excluded("region differs across split boundary")
    return dict(name=name, lat=round(la[j], 8), lon=round(lo[i], 8), region=REGIONS[region],
                group=group, split=split, cluster=str(key), target=target,
                apron_m=apron, department=dep or "",
                frame_lat=lat, frame_lon=lon, cover=int(cover[j, i]),
                relief_m=round(float(relief[j, i]), 1), slope_deg=round(math.degrees(math.atan(gradient[j, i])), 1),
                road_m=round(float(d_road[j, i]), 1), house_m=round(float(d_house[j, i]), 1),
                river_polygon_m=round(float(d_water[j, i]), 1), river_line_m=round(float(d_line[j, i]), 1),
                water_m=round(float(d_any[j, i]), 1), contenders=len(flat))


def bounds(lat, lon, r):
    dy = r / 111000
    dx = dy / math.cos(math.radians(lat))
    return lon-dx, lat-dy, lon+dx, lat+dy


def terrain_box(lat, lon, zoom):
    west, south, east, north = bounds(lat, lon, 830)
    x1, y1 = mapcells.tile_xy(north, west, zoom)
    x2, y2 = mapcells.tile_xy(south, east, zoom)
    return [(zoom, x, y) for y in range(int(y1), int(y2)+1) for x in range(int(x1), int(x2)+1)]


def acquire(reader, rasters, root, pool, result):
    lat, lon, name = result["lat"], result["lon"], result["name"]
    cell = mapcells.cell_of(lat, lon)
    assert str(cell) == result["cluster"]
    fetch = functools.partial(fetch_dem, root, reader.fetcher)
    top = 12 if result["target"] == "coarse" else 16
    for zoom in range(top, 11, -1):
        try:
            keys = terrain_box(lat, lon, zoom)
            list(pool.map(fetch, keys))
            break
        except netfetch.NotFound:
            if zoom == 12:
                raise
    wc = rasters.worldcover(None, bounds=bounds(lat, lon, 830))
    if not wc.data.any():
        raise ValueError("no WorldCover data")
    spacing = cell.size_m()[0]/512 * 2**(14 - zoom)
    result.update(zoom=zoom, spacing=round(spacing, 4), fallback=int(zoom != 16))
    arrays = dict(lat=lat, lon=lon, name=name, zoom=zoom, spacing=spacing, fallback=zoom != 16,
                  wc=wc.data, geo=[wc.x0, wc.y0, wc.dx, wc.dy])
    radius = 800 if name == "08" else 410
    west, south, east, north = bounds(lat, lon, radius + 10)
    nearby = sorted(mapcells.cells_for_bbox(south, west, north, east))
    centre = geodesy.EnuFrame(lat, lon)
    for layer in LAYERS:
        seen = set()
        count = 0
        for key in nearby:
            f = features(reader, layer, key, nearby)
            if not len(f):
                continue
            boxes = f.boxes(centre)
            keep = ((boxes[:, :2] <= radius).all(axis=1) & (boxes[:, 2:] >= -radius).all(axis=1))
            if layer != "water":  # water poly fragments are clipped to cells
                keep &= ~np.isin(f.ids, sorted(seen))
            if not keep.any():
                continue
            f = mapgeom.take(f, keep)
            seen.update(f.ids)
            f.localize(geodesy.EnuFrame(*key.center()))
            f.own = np.ones(len(f), bool)
            arrays.update(f.to_arrays(f"{layer}.{count}."))
            count += 1
        arrays[layer] = count
        result[layer] = len(seen)
    tmp = root / (name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(root / (name + ".npz"))
    return result


class Site:
    def __init__(self, root, name):
        self.root = Path(root)
        if name != "08" and name not in {p[0] for p in frames()}:
            raise ValueError(name)
        with np.load(self.root / (name + ".npz"), allow_pickle=False) as data:
            self.data = dict(data)
        for k in ("lat", "lon", "zoom", "spacing", "fallback", "name"):
            setattr(self, k, self.data[k].item())
        if self.name != name:
            raise ValueError("site name mismatch")
        self.provider = "Mapterhorn endpoint"
        self.raster = maprasters.Raster(self.data["wc"], "EPSG:4326", *self.data["geo"])

    def _sample_tiles(self, keys, progress):
        return [decoded(self.root, tuple(key)) for key in keys]

    @functools.cached_property
    def _water(self):
        with np.load(self.root / "water" / (self.name + ".npz"), allow_pickle=False) as data:
            return dict(data)

    def water(self, key):
        centre = mapcells.cell_of(self.lat, self.lon)
        if key != centre and key not in centre.neighbours():
            raise KeyError(key)
        return mapgeom.Features.from_arrays("water", self._water, str(key) + ".")

    def water_dem(self, lat, lon, zoom):
        if zoom != 15:
            raise ValueError(zoom)
        return dem.Dem.sample(self, lat, lon, zoom)

    def sample(self, lat, lon):
        return dem.Dem.sample(self, lat, lon, self.zoom)

    def classes(self, lat, lon, *, fetch=True):
        c = self.raster.sample(lon, lat)
        return c, bool(np.all(c != 0))

    def urban(self, lat, lon):
        return self.classes(lat, lon)[0] == 50

    def layers(self, layer):
        if layer == "infrastructure":
            with np.load(self.root / "walls" / (self.name + ".npz"), allow_pickle=False) as arrays:
                return [mapgeom.Features.from_arrays(layer, arrays, f"{layer}.{i}.")
                        for i in range(int(arrays[layer]))]
        return [mapgeom.Features.from_arrays(layer, self.data, f"{layer}.{i}.")
                for i in range(int(self.data[layer]))]

    def load(self, frame):
        import roads
        import surface
        cells = self.layers("roads")
        ground = surface._roads_list_enu(frame, cells, self.urban, quick=True)
        buildings = []
        for f in self.layers("buildings"):
            xy = f.xy_in(frame)
            for i in range(len(f)):
                buildings.extend(part[0] for part in f.parts(i, xy) if part and len(part[0]) >= 3)
        bridges = []
        for f in cells:
            for i, sp in enumerate(roads.road_specs(f, self.urban)):
                if sp is None:
                    continue
                levels = roads.tag_level_ranges(f, i)
                if not levels:
                    continue
                for ring in roads._parts_by_level_new(f, i, "bridge", rngs=levels):
                    e, n = mapgeom.enu_xy(f, frame, ring)
                    bridges.append((sp.cls, sp.width, np.column_stack([e, n])))
        return ground, buildings, bridges


def write_csv(path, rows):
    if rows:
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        tmp.replace(path)


def distance_km(a, b):
    x1, y1 = map(math.radians, a)
    x2, y2 = map(math.radians, b)
    h = math.sin((x2-x1)/2)**2 + math.cos(x1)*math.cos(x2)*math.sin((y2-y1)/2)**2
    return 12742 * math.asin(math.sqrt(h))


def check_pairs(rows, index=None):
    """Disallow repeated cells and near-duplicates, including the supplied pins."""
    references = []
    if index:
        references = [(float(a), float(b)) for a, b in
                      re.findall(r"(\d{2}\.\d+)\s*,\s*(-?\d+\.\d+)", index.read_text(encoding="utf-8"))]
        if len(set(references)) < 14:
            raise ValueError("could not parse reference coordinates")
    seen, cells = [], set()
    for r in rows:
        point = (r["lat"], r["lon"])
        if r["cluster"] in cells or any(distance_km(point, p) < 5 for p in seen):
            raise ValueError(f"overlapping site {r['name']}")
        if any(distance_km(point, p) < 25 for p in references):
            raise ValueError(f"reference too close to {r['name']}")
        seen.append(point)
        cells.add(r["cluster"])
    print("Checked", len(seen), "distinct cells and", len(set(references)), "reference points")


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--survey", action="store_true")
    ap.add_argument("--index", type=Path, help="check distances against original INDEX.md")
    ap.add_argument("--regional", type=Path, help="existing regional cache with country_bands.bin")
    opts = ap.parse_args()
    root = opts.root
    (root / "dem").mkdir(exist_ok=True, parents=True)
    fetcher = netfetch.Fetcher(offline=not opts.fetch)
    reader = pmtiles.Reader(str(root), fetcher, release=RELEASE)
    rasters = maprasters.Rasters(str(root), fetcher)
    if not opts.survey:
        regionaldata.configure(str(opts.regional or root), fetcher)
        if isinstance(countrybounds.bundled(), countrybounds.Absent):
            raise RuntimeError("missing regional country boundaries")
    items = sorted(frames(), key=lambda p: (p[5], p[4] != "control", int(p[0][2:]), p[0]))
    results, omitted = {}, {}
    try:
        with ThreadPoolExecutor(5) as pool, ThreadPoolExecutor(14) as terrain_pool:
            def process(row):
                survey(reader, rasters, root, row)
                if opts.survey:
                    return None
                return acquire(reader, rasters, root, terrain_pool, select(reader, rasters, root, row))
            work = {pool.submit(process, row): row for row in items}
            for task in as_completed(work):
                row = work[task]
                try:
                    results[row[0]] = task.result()
                    print(row[0], "OK", flush=True)
                except Exception as exc:
                    name, lat, lon, region, group, split, target = row
                    status = "excluded" if isinstance(exc, Excluded) else "failed"
                    omitted[name] = dict(name=name, lat=lat, lon=lon, region=REGIONS[region],
                                         group=group, split=split, target=target, status=status,
                                         reason=str(exc) if status == "excluded" else type(exc).__name__)
                    print(name, status, repr(exc), flush=True)
    finally:
        reader.close()
    write_csv(root / "exclusions.csv", [omitted[k] for k in sorted(omitted)])
    if not opts.survey:
        selected = [results[p[0]] for p in items if p[0] in results]
        check_pairs(selected, opts.index)
        for split in ("dev", "held"):
            write_csv(root / (split + ".csv"), [r for r in selected if r["split"] == split])
    if any(r["status"] == "failed" for r in omitted.values()):
        raise SystemExit("incomplete source inputs, see exclusions.csv")


if __name__ == "__main__":
    run()

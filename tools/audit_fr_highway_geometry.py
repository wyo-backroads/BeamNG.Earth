"""Bounded road geometry and support replay from independent source windows.

Load a CSV of site,lat,lon,split and fr_cliff_sample NPZ/DEM inputs. The
optional --fetch downloads missing clips. Optional Overpass JSON files are
named <site>.json. This samples the local road grader, not a full client
drive, streamed chain solve, or measurement of bridge load capacity.
Run once per revision, with distinct output directories.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

# --source permits replaying the same audit on a checkout predating the tool.
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--sites", type=Path, nargs="+", required=True)
parser.add_argument("--clips", type=Path, required=True)
parser.add_argument("--tags", type=Path)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--split", required=True)
parser.add_argument("--site", action="append", help="restrict to a site ID, repeatable")
parser.add_argument("--fetch", action="store_true")
parser.add_argument("--resume", action="store_true", help="reuse successful sites in this run directory")
parser.add_argument("--trace", action="store_true", help="save ENU path arrays for offline plots")
parser.add_argument("--full", action="store_true", help="all four central tiles, plus warm replays")
if __name__ == "__main__":
    options = parser.parse_args()
    sys.path[:0] = [str(options.source / "server"), str(options.source)]
    os.environ.update(BNE_FR_ROADS="on", BNE_EU_ROAD_DETAILS="on", BNE_TOWNSIGNS="off", BNE_TELEMETRY="off")

import cdae
import fr_cliff_sample as sample
import franceroads
import geodesy
import grading
import netfetch
import osmtags
import railtags
import rampmerges
import roadmesh
import roads
import roadsmooth
import surface


class Clip(sample.Site):
    """Same archive layout as the terrain sampler, with an independent site register."""

    def __init__(self, root, row):
        self.name, self.root = row["site"], root
        with np.load(root / (self.name + ".npz"), allow_pickle=False) as data:
            self.data = dict(data)
        for key in ("lat", "lon", "zoom"):
            setattr(self, key, self.data[key].item())
        if (self.name != self.data["name"].item() or abs(self.lat - float(row["lat"])) > 1e-7
                or abs(self.lon - float(row["lon"])) > 1e-7):
            raise ValueError("clip does not match register")
        self.raster = sample.maprasters.Raster(self.data["wc"], "EPSG:4326", *self.data["geo"])

    def sample(self, lat, lon):
        # Only remote endpoints of uncut ways need extrapolation.
        return super().sample(np.clip(lat, self.lat - .0073, self.lat + .0073),
                              np.clip(lon, self.lon - .0095, self.lon + .0095))

    def roads(self, frame):
        layers = self.layers("roads")
        tags = options.tags and options.tags / (self.name + ".json")
        if tags and tags.is_file():
            osm = json.loads(tags.read_text(encoding="utf-8"))
            ways = {int(w["id"]): w["tags"] for w in osm["elements"] if w["type"] == "way" and "tags" in w}
            lanes = railtags.LaneTags(str(options.out / "lanes"), netfetch.Fetcher(offline=True))
            source = {str(k): {a: b for a, b in t.items() if a in railtags.LANE_COLUMNS} for k, t in ways.items()}
            lanes.of_cell = lambda _: {"ways": source}
            for f in layers:
                osmtags.join(f, ways)
                lanes.join(f, None)
        for f in layers:
            f.localize(frame)
        return layers


class LocalGrade:
    """Actual grade plans, restricted to ±650 m. Does not lower underpasses."""

    def __init__(self, site, frame, ground):
        self.site, self.frame = site, frame
        ids, parts = [], []
        for fid, spec, pts, _ in ground:
            for xy in grading.clip_polyline(pts[:, :2], (-650., -650., 650., 650.)):
                la, lo, _ = frame.enu_to_geodetic(*xy.T, 0.)
                parts.append((np.column_stack((lo, la)), spec))
                ids.append(fid)
        plans = grading.plan_roads(frame, parts, site.sample)
        kept, specs, labels = [], [], {}
        for fid, (_, spec), p in zip(ids, parts, plans, strict=True):
            if p is None:
                continue
            p.rid = labels.setdefault(fid, len(labels))
            p.rank = grading.grade_rank(spec)
            kept.append((fid, p))
            specs.append(spec)
        plans = [p for _, p in kept]
        if plans:
            grading.snap_junctions(plans, specs)
            grading.hairpin_cores(kept, specs, frame)
        self.pack = grading.PlanPack(plans) if plans else None

    def __call__(self, lat, lon):
        z = np.asarray(self.site.sample(lat, lon), float)
        if self.pack is None:
            return z
        x, y, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
        return grading.grade_points(x.ravel(), y.ravel(), z.ravel(), self.pack,
                                    lift=grading.ROAD_LIFT).reshape(z.shape)


def clipped(line):
    return [p for p in roads.clip_polyline(np.asarray(line), -410., -410., 410., 410.) if len(p) > 1]


def peak(line):
    headings = np.unwrap(np.arctan2(*np.diff(line[:, :2], axis=0).T))
    return round(float(np.abs(np.diff(headings)).max(initial=0.) * 180. / np.pi), 3)


def trace(traces, key, path):
    traces[key + str(len(traces))] = np.asarray(path)


def mainlines(cells, site, frame, traces, key):
    peaks = []
    for f in cells:
        for i, spec in enumerate(roads.road_specs(f, site.urban)):
            if spec and spec.cls == "motorway" and not spec.link:
                for path in clipped(f.parts(i, f.xy_in(frame))[0][0]):
                    trace(traces, key, path)
                    peaks.append(peak(path))
    return len(peaks), max(peaks, default="")


def lower_paths(cells, frame):
    """Independent negative-level inventory. No explicit underground tunnel."""
    for f in cells:
        for i, spec in enumerate(roads.tunnel_specs(f)):
            if not spec or "level" not in f.rules:
                continue
            if not any(row[0] == -1 for row in f.rules["level"].for_feature(i)):
                continue
            if "flags" in f.rules and any(row[0] == "is_tunnel" for row in f.rules["flags"].for_feature(i)):
                continue
            for ring in roads.tunnel_parts(f, i):
                for p in clipped(np.column_stack(sample.mapgeom.enu_xy(f, frame, ring))):
                    yield np.c_[p, np.full(len(p), np.nan)], spec.width / 2


def lateral(p, paths, traces):
    """Check the exported solids independently of the clearance kernel.

    Sample the edges of the enclosing tapered wall, columns and cap every
    20 cm. Missing vertical evidence tests the full projected span.
    """
    gap = np.inf
    for cc, ht, hn, bottom, top, taper in roadmesh.pier_boxes(p):
        ht += .5 * taper * (top - bottom)
        hn += taper * (top - bottom)
        t = np.array(p[2:4])
        n = t[::-1] * [-1, 1]
        order = [(1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1)]
        corners = np.array([cc + t * a * ht + n * b * hn for a, b in order])
        trace(traces, "foot", corners)
        q = roads.densify(corners, .2)
        for line, hw in paths:
            if np.any(np.min(line[:, :2], 0) - hw - 30 > cc) or np.any(np.max(line[:, :2], 0) + hw + 30 < cc):
                continue
            _, near, _, _, dist = rampmerges.project(line, np.c_[q, np.zeros(len(q))])
            z = near[:, 2]
            overlap = ~np.isfinite(z) | ((z + 5.5 >= bottom) & (z - .5 <= top))
            if np.any(overlap):
                gap = min(gap, float(np.min(dist[overlap]) - hw))
    return round(gap, 3) if np.isfinite(gap) else ""


def bridge_probe(site, frame, cells, ground, graded, cover, traces, target):
    """Solve complete single parts with all ground lines in the clip."""
    bp = roads.BridgeProfiles(frame, None, graded)
    bp._gcls, bp._ghw = {}, {}
    lines = {}
    for fid, sp, pt, _ in ground:
        for path in clipped(pt):
            key = (fid, "g")
            lines.setdefault(key, []).append(path[:, :2])
            bp._gcls[key] = sp.cls
            bp._ghw[key] = sp.width / 2
    axes = [(p, bp._ghw[k]) for k, paths in lines.items() for p in paths]
    under = list(lower_paths(cells, frame))
    for path, _ in under:
        trace(traces, "lower", path)
    for path, _ in axes:
        trace(traces, "ground", path)
    if hasattr(roads, "pier_underpasses"):
        for f in cells:
            for key, val, hw in roads.pier_underpasses(f, frame):
                lines[key] = val
                bp._ghw[key] = hw
    corridors = [(np.c_[a, bp._ground(a)], b) for a, b in axes]
    check = cover + [dict(fixed=True, pier_paths=corridors)] if hasattr(roadmesh, "pier_clear") else cover
    spans, supports, vertical = [], [], []
    count = crossings = proposed = 0
    for f in cells:
        for i, sp in enumerate(roads.bridge_specs(f)):
            if not sp:
                continue
            for j, ring in enumerate(roads.bridge_parts(f, i)):
                xy = np.column_stack(sample.mapgeom.enu_xy(f, frame, ring))
                xy = roads.densify(roads._dedupe(xy), roads.DECK_STEP)
                if len(xy) < 2 or not clipped(xy):
                    continue
                count += 1
                cuts = roads._crossings([xy], [a for a, _ in axes] + [a[:, :2] for a, _ in under])
                chain = franceroads.stations(xy)
                length = chain[-1]
                crossings += sum(3. < arc < length - 3. for _, arc, _ in cuts)
                if length > 3800.:
                    continue
                k = (str(f.ids[i]), j)
                request = {}
                z, = bp._solve([k], {k: (sp, xy, site.lon, 1., len(ring))}, lines, req_out=request)
                if not np.isfinite(z).all():
                    continue
                depth = float(bp.depth[k])
                chunk = dict(roads.DECK, deck=True, fixed=True, n=np.c_[xy, z].tolist(), w=float(sp.width),
                             fid=k[0], dd=depth)
                heights = [np.interp(r[1], chain, z) - depth - r[2] for r in request["req"]
                           if roads.AT_GRADE_REACH_M < r[1] < length - roads.AT_GRADE_REACH_M]
                vertical.extend(heights)
                candidates = bp._precommit(k, (sp, xy, z, site.lon), lines)
                proposed += sum(max(abs(p[0]), abs(p[1])) < 410 for p in candidates)
                with patch.object(roadmesh, "_pier", wraps=roadmesh._pier) as emitted:
                    mesh = roadmesh.deck([chunk], (0., 0., 0.), candidates, ground=check)
                if mesh is None:
                    raise ValueError("deck export missing")
                roadmesh.write(str(target), mesh, collider=True, french=True, frame=frame)
                decoded = cdae.decode(target.read_bytes())
                if not decoded["names"] or not decoded["meshes"]:
                    raise ValueError("empty collider")
                trace(traces, "deck", np.c_[xy, z])
                spans.append(dict(site=site.name, key=str(k), cls=sp.cls, deck_m=round(length, 2),
                                  crossings=len(cuts), depth_m=round(depth, 2), proposed=len(candidates),
                                  retained=emitted.call_count, triangles=len(mesh[1]),
                                  vertical_m=round(min(heights), 3) if heights else "",
                                  deck_path=hashlib.sha256(np.c_[xy, z].tobytes()).hexdigest()[:16]))
                for call in emitted.call_args_list:
                    p = call.args[0]
                    if max(abs(p[0]), abs(p[1])) >= 410:
                        continue
                    gap = lateral(p, corridors + under, traces)
                    supports.append(dict(site=site.name, key=str(k), x=round(p[0], 2), y=round(p[1], 2),
                                         width=round(p[6], 2), top=round(p[4], 2), base=round(p[5], 2),
                                         lateral_m=gap))
    gaps = [r["lateral_m"] for r in supports if r["lateral_m"] != ""]
    summary = dict(level_only_paths=len(under), bridges=count, solved=len(spans),
                   interior_crossings=int(crossings), deck_faces=sum(r["triangles"] for r in spans),
                   proposed=int(proposed), emitted=len(supports), intrusions=sum(g < -.01 for g in gaps),
                   min_lateral_m=min(gaps, default=""), min_vertical_m=round(min(vertical), 3) if vertical else "")
    return summary, spans, supports


def traffic_probe(site, frame, cells, graded, traces):
    import navgraph
    graph = navgraph.build(frame, cells, graded, (0., 0.), urban_fn=site.urban, window=480., mph=False, country="FR")
    nodes = graph["nodes"]
    peaks = []
    for f in cells:
        for i, sp in enumerate(roads.road_specs(f, site.urban)):
            if sp is None or sp.cls != "motorway" or sp.link:
                continue
            fid = str(f.ids[i])
            q = [nodes[pt][:3] for a, b, *_ in graph["edges"] if fid in a or fid in b for pt in (a, b)]
            if len(q) < 3:
                continue
            pts = np.unique(np.array(q), axis=0)
            xy = f.parts(i, f.xy_in(frame))[0][0]
            path = np.c_[xy, np.zeros(len(xy))]
            pts = pts[np.argsort(rampmerges.project(path, pts)[0])]
            trace(traces, "traffic", pts)
            peaks.append(peak(pts))
            for line in clipped(path):
                samples = roads.densify(line, 2.)
                z = roadmesh.drawn_ground(frame, graded, samples[:, :2], q=1 / 512)
                trace(traces, "graded", np.c_[samples[:, :2], z])
    return dict(traffic_nodes=len(nodes), traffic_edges=len(graph["edges"]), traffic_deg=max(peaks, default=""))


def road_probe(site, frame, cells, graded, traces, target):
    timings, warm, cover, pieces, merges, peaks, gaps, hashes = [], [], [], [], [], [], [], []
    metres = dict(centre=0., lane=0., edge=0., merge=0., other=0.)
    changes = triangles = nbytes = 0
    tiles = [(-1, -1), (-1, 0), (0, -1), (0, 0)] if options.full else [(0, 0)]
    make_chunk = roads._chunk

    def tagged(look, width, line):
        # Keep the generator's boundary role, otherwise lost in _chunk.
        c = make_chunk(look, width, line)
        if look.get("m") == franceroads.PAINT_MATERIAL:
            c["_audit_role"] = look.get("kind")
        return c

    def build(i, j, context):
        start = time.process_time()
        chunks = roads.build_tile(frame, i, j, cells, graded, site.urban, walks=[], roads_out=[],
                                 cover_out=context, country="FR", mph=False)
        mesh = roadmesh.build(frame, chunks, graded, (0., 0., 0.), clip=roads.tile_bbox(i, j),
                              follow=True, q=1 / 512)
        elapsed = time.process_time() - start
        data = b""
        if mesh is not None:
            roadmesh.write(str(target), mesh, french=True, frame=frame)
            data = target.read_bytes()
            if "Collision-1" in cdae.decode(data)["names"]:
                raise ValueError("road paint has collision geometry")
        return chunks, mesh, data, elapsed

    for i, j in tiles:
        with patch.object(roads, "_chunk", tagged):
            chunks, mesh, data, duration = build(i, j, cover)
        timings.append(duration)
        hashes.append(hashlib.sha256(data).hexdigest())
        nbytes += len(data)
        if mesh is None:
            continue
        verts, tris, _, mats, mi = mesh[:5]
        triangles += len(tris)
        for c in chunks:
            if c["m"] != franceroads.PAINT_MATERIAL or len(c["n"]) < 2:
                continue
            role = c.get("_audit_role")
            if c.get("ramp_merge"):
                merges.append(c)
                role = "merge"
            if role not in metres:
                role = "other"
            for path in roads.clip_polyline(np.array(c["n"]), *roads.tile_bbox(i, j)):
                if len(path) < 2:
                    continue
                trace(traces, "line_" + role, path)
                le = float(franceroads.stations(path)[-1])
                metres[role] += le
                if le > 20.:
                    peaks.append(peak(path))
                pieces.append(tuple(sorted(tuple(p) for p in np.round(path[[0, -1]], 3))))
        if franceroads.PAINT_MATERIAL in mats:
            paint = np.asarray(mi) == list(mats).index(franceroads.PAINT_MATERIAL)
            polys = verts[np.asarray(tris)[paint]]
            if len(polys):
                points = polys.mean(axis=1)
                ez = roadmesh.drawn_ground(frame, graded, points[:, :2], q=1 / 512)
                gaps.extend((points[:, 2] - ez).tolist())
        if options.full:
            _, _, again, duration = build(i, j, [])
            warm.append(duration)
            changes += int(again != data)
    summary = dict(paint_pieces=len(pieces), paint_long_deg=max(peaks, default=""), merge_pieces=len(merges),
                   duplicate_endpoints=len(pieces) - len(set(pieces)), paint_faces=len(gaps),
                   paint_centroids_below_05mm=sum(v < .0005 for v in gaps),
                   p05_clearance_mm=round(1000 * np.percentile(gaps, 5), 3) if gaps else "",
                   triangles=triangles, cdae_bytes=nbytes, road_cpu_ms=round(sum(timings) * 1000, 2),
                   warm_cpu_ms=round(sum(warm) * 1000, 2) if warm else "", warm_changes=changes if warm else "",
                   cdae_digest=hashlib.sha256("".join(hashes).encode()).hexdigest()[:16])
    summary.update({k + "_m": round(v, 2) for k, v in metres.items()})
    return summary, cover


def run(row):
    site = Clip(options.clips, row)
    frame = geodesy.EnuFrame(site.lat, site.lon)
    traces = {}
    count, source = mainlines(site.roads(frame), site, frame, traces, "source")
    cells = site.roads(frame)
    for f in cells:
        roadsmooth.smooth(f, frame)
    ground = surface._roads_list_enu(frame, cells, site.urban, quick=True)
    graded = LocalGrade(site, frame, ground)
    _, fit = mainlines(cells, site, frame, traces, "g2")
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp) / "check.cdae"
        road, cover = road_probe(site, frame, cells, graded, traces, target)
        bridge, spans, supports = bridge_probe(site, frame, cells, ground, graded, cover, traces, target)
    traffic = traffic_probe(site, frame, cells, graded, traces) if options.trace else {}
    if options.trace:
        np.savez_compressed(options.out / (site.name + ".npz"), **traces)
    return dict(results=[dict(row, raw_ways=count, raw_deg=source, fit_deg=fit, **road, **bridge, **traffic)],
                spans=spans, supports=supports)


def download(rows):
    root = options.clips
    (root / "dem").mkdir(exist_ok=True, parents=True)
    fetcher = netfetch.Fetcher()
    reader = sample.pmtiles.Reader(str(root), fetcher, release=sample.RELEASE)
    rasters = sample.maprasters.Rasters(str(root), fetcher)
    try:
        with ThreadPoolExecutor(6) as pool:
            for row in rows:
                if not (root / (row["site"] + ".npz")).exists():
                    lat, lon = float(row["lat"]), float(row["lon"])
                    sample.acquire(reader, rasters, root, pool, dict(name=row["site"], lat=lat, lon=lon,
                                   cluster=str(sample.mapcells.cell_of(lat, lon)), target="corridor"))
    finally:
        reader.close()


def main():
    rows = []
    for path in options.sites:
        with path.open(encoding="utf-8-sig") as f:
            rows.extend(row for row in csv.DictReader(f) if row["split"] == options.split
                        and (not options.site or row["site"] in options.site))
    if (not rows or len({r["site"] for r in rows}) != len(rows) or
            any(not re.fullmatch(r"[0-9a-zA-Z_-]+", r["site"]) for r in rows)):
        parser.error("expected one or more unique alphanumeric site IDs")
    options.out.mkdir(exist_ok=True, parents=True)
    if options.fetch:
        download(rows)
    tables = dict(results=[], spans=[], supports=[])
    failed = 0
    for row in rows:
        key = row["site"]
        target = options.out / (key + ".json")
        try:
            if options.resume and target.is_file():
                result = json.loads(target.read_text(encoding="utf-8"))
            else:
                result = run(row)
                target.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            for name, batch in result.items():
                tables[name].extend(batch)
            print(key, "OK", flush=True)
        except Exception as exc:
            failed += 1
            tables["results"].append(dict(row, error=str(exc)))
            print(key, type(exc).__name__, exc, flush=True)
    for name, batch in tables.items():
        with (options.out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, dict.fromkeys(k for r in batch for k in r))
            w.writeheader()
            w.writerows(batch)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())

"""Offline mapped property mesh audit, after audit_fr_gardens.py before/after.

Compare the original Forest model geometry with measured sections from each
matched replay. No source coordinates or scene content are exported.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

import boundarymesh
import cdae


def old_panel_counts(folder):
    """Actual near / far / collision triangle counts of the reused V4 DAEs."""
    counts = {}
    for path in folder.glob("bne_fr_fence_*.dae"):
        name = path.stem[len("bne_fr_fence_"):]
        doc = ET.parse(path)
        counts[name] = [sum(int(t.attrib["count"]) for t in geo.iterfind(".//{*}triangles"))
                        for geo in doc.iterfind(".//{*}geometry")]
    return counts


def mapped(source):
    with gzip.open(source, "rt", encoding="utf-8") as f:
        return [row for row in json.load(f)["data"]["panels"] if row["group"] == "mapped"]


def inspect(before, after, baseline, work, repeat):
    original, new = mapped(before), mapped(after)
    original_counts = Counter(p["style"] for p in original)
    old_tris = [sum(baseline[k][j] * n for k, n in original_counts.items() if k in baseline) for j in range(3)]
    unknown = sum(v for k, v in original_counts.items() if k not in baseline)
    rows = [r for r in new if "na" in r]
    result = dict(block=after.name.split(".")[0], old_forest=len(original), old_unpriced=unknown,
                  old_near=old_tris[0], old_far=old_tris[1], old_collision=old_tris[2],
                  new_sections=len(rows), new_forest=len(new) - len(rows),
                  near=0, far=0, collision=0, collision_parts=0, largest_collision_tris=0,
                  surface_materials=0, render_bytes=0, collision_bytes=0, write_ms=0., unique_hashes=0)
    if not rows:
        return result
    meshes = boundarymesh.meshes(rows, (0., 0., 0.))
    result.update(near=len(meshes[0][1]), far=len(meshes[1][1]), collision=len(meshes[2][1]),
                  surface_materials=len(set(meshes[0][3] + meshes[1][3])))
    del meshes
    shape, collider = work / "panel.cdae", work / "rigid.cdae"
    samples, checksums = [], set()
    for _ in range(repeat):
        start = time.perf_counter()
        boxes = boundarymesh.write(shape, collider, rows, (0., 0., 0.))
        samples.append((time.perf_counter() - start) * 1000)
        checksums.add(hashlib.sha256(shape.read_bytes() + (collider.read_bytes() if boxes else b"")).digest())
    result.update(write_ms=round(statistics.median(samples), 2), unique_hashes=len(checksums),
                  render_bytes=shape.stat().st_size)
    if boxes:
        slots = [m for m in cdae.read(collider)["meshes"] if m["type"] == 0]
        result.update(collision_bytes=collider.stat().st_size, collision_parts=len(slots),
                      largest_collision_tris=max(m["indices"][0] // 3 for m in slots))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="baseline replay .json.gz directory")
    parser.add_argument("after", type=Path, help="candidate replay .json.gz directory")
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 50:
        parser.error("--repeat must be between 1 and 50")
    assets = ROOT / "mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_fences"
    counts = old_panel_counts(assets)
    with tempfile.TemporaryDirectory() as tmp:
        data = [inspect(args.before / item.name, item, counts, Path(tmp), args.repeat)
                for item in sorted(args.after.glob("*.json.gz")) if (args.before / item.name).is_file()]
    if not data:
        parser.error("no paired replays")
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()

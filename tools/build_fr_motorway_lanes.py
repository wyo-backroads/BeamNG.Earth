"""Compile primary-way lane counts from the trusted French sign-builder ways pass."""
import argparse
import gzip
import json
from pathlib import Path
import pickle


def counts(main):
    data = {"motorway": {}, "trunk": {}}
    for way, _, tags in main:
        kind = tags.get("highway")
        if kind not in data or tags.get("oneway", "yes" if kind == "motorway" else "") not in {"1", "yes", "-1", "true"}:
            continue
        lanes = tags.get("lanes", "")
        if lanes.isdecimal() and 1 <= int(lanes) <= 8:
            data[kind][str(way)] = int(lanes)
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ways", type=Path, required=True, help="trusted local build_sign_tags.py ways pickle")
    ap.add_argument("--snapshot", required=True, help="Geofabrik France date YYYY-MM-DD")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "server/data/fr_motorway_lanes.json.gz")
    args = ap.parse_args()
    with args.ways.open("rb") as f:
        data = counts(pickle.load(f)[0])
    raw = json.dumps(dict(source="Geofabrik France " + args.snapshot, license="© OpenStreetMap contributors, ODbL 1.0",
                          counts=data), sort_keys=True, separators=(",", ":")).encode()
    with args.out.open("wb") as out, gzip.GzipFile(fileobj=out, mode="wb", filename="", mtime=0) as stream:
        stream.write(raw)
    print({key: len(rows) for key, rows in data.items()})


if __name__ == "__main__":
    main()

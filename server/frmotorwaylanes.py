"""Restore missing primary OSM way counts on long merged French carriageways.

The primary way can lie outside the current OSM tag cell. Without its count
the native section splitter discards *all* constituent lane changes. Supply
only absent primary evidence, before splitting, grading and lane planning.
"""
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import franceroads
import osmtags
import railtags
import roadlanes

DATA = Path(__file__).resolve().parent / "data/fr_motorway_lanes.json.gz"


@lru_cache(maxsize=1)
def _digest():
    return hashlib.sha256(DATA.read_bytes()).hexdigest()


def identity():
    return _digest() if franceroads.ON else None


@lru_cache(maxsize=1)
def _counts():
    with gzip.open(DATA, "rt", encoding="utf8") as f:
        return json.load(f)["counts"]


def supplement(f):
    attrs = f.attrs
    if not franceroads.ON or not all(k in attrs for k in (
            "class", "src_record", "osm_lanes", "lane_count", railtags.LANE_PARTS)):
        return
    missing = ~np.isfinite(attrs["osm_lanes"]) & ~np.isfinite(attrs["lane_count"])
    candidates = np.flatnonzero(missing & ((attrs["class"] == "motorway") | (attrs["class"] == "trunk")))
    total = attrs.get(railtags.lane_attr("lanes"))
    changed = False
    for i in candidates.tolist():
        parts = attrs[railtags.LANE_PARTS][i]
        if (not parts or len(parts) < 2 or roadlanes.is_link(f, i) or not roadlanes.rule(f, "oneway", i)
                or (total is not None and roadlanes.count(total[i]) is not None)):
            continue
        way = osmtags.way_id(str(attrs["src_record"][i]))
        if way is None or not any(str(row[2]) == str(way) for row in parts) or not franceroads.french_feature(f, i):
            continue
        lanes = _counts()[str(attrs["class"][i])].get(str(way))
        if lanes is None:
            continue
        attrs["osm_lanes"][i] = attrs["lane_count"][i] = lanes
        if "lane_source" in attrs:
            attrs["lane_source"][i] = "fr-way"
        changed = True
    if changed:
        roadlanes.invalidate(f)

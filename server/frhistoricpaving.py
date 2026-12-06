"""Infer setts on local streets within officially mapped French historic districts."""

from collections import defaultdict
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path

import numpy as np

PATH = Path(__file__).with_name("fr_historic_districts.json.gz")
WALK_SURFACE = "historic_setts"
MATERIAL = "italy_cobblestone"
REPEAT_M = 2.5
LOCAL_STREETS = {"tertiary", "unclassified", "residential", "living_street", "service"}
LOCAL_PATHS = {"pedestrian", "footway", "path"}
SETT_SURFACES = {"", "none", "nan", "paved", "paving_stones", "sett", "cobblestone", "unhewn_cobblestone"}
BUCKETS_PER_DEGREE = 20


def enabled():
    import franceroads

    return franceroads.ON


@lru_cache(maxsize=1)
def _districts():
    with gzip.open(PATH, "rt", encoding="utf-8") as src:
        districts = json.load(src)
    index = defaultdict(list)
    for polygon in districts:
        outer, *holes = (np.asarray(ring, np.float64) for ring in polygon)
        lo, hi = outer.min(axis=0), outer.max(axis=0)
        first, last = np.floor(np.stack([lo, hi]) * BUCKETS_PER_DEGREE).astype(int)
        for x in range(first[0], last[0] + 1):
            for y in range(first[1], last[1] + 1):
                index[x, y].append((lo, hi, outer, holes))
    return dict(index)


def _candidates(lon, lat):
    return _districts().get((math.floor(lon * BUCKETS_PER_DEGREE), math.floor(lat * BUCKETS_PER_DEGREE)), ())


def _inside(points, candidates):
    from polygon import contains_points

    out = np.zeros(len(points), bool)
    for low, high, outer, holes in candidates:
        rows = np.flatnonzero(~out & np.all((points >= low) & (points <= high), axis=1))
        if len(rows):
            rows = rows[contains_points(outer, points[rows])]
            for hole in holes:
                rows = rows[~contains_points(hole, points[rows])]
            out[rows] = True
    return out


def contains(lon, lat):
    if not enabled() or not math.isfinite(lon) or not math.isfinite(lat):
        return False
    return bool(_inside(np.array([[lon, lat]]), _candidates(lon, lat))[0])


def can_use_setts(surface):
    """Keep precise modern and soft surfaces where the source actually supplies them."""
    return str(surface or "").strip().lower() in SETT_SURFACES


def _historic_line(feats, i):
    """Use the segment's interior by distance, including segments with only two vertices."""
    memo = feats.__dict__.setdefault("_fr_historic_lines", {})
    if i in memo:
        return memo[i]
    a, b = feats.coord_off[feats.ring_off[feats.part_off[i:i + 2]]]
    ll = feats.lonlat[a:b]
    result = False
    if len(ll) > 1:
        low, high = np.floor(np.stack((ll.min(axis=0), ll.max(axis=0))) * BUCKETS_PER_DEGREE).astype(int)
        index = _districts()
        if any((x, y) in index for x in range(low[0], high[0] + 1) for y in range(low[1], high[1] + 1)):
            dx, dy = np.diff(ll, axis=0).T
            along = np.r_[0., np.cumsum(np.hypot(dx * math.cos(math.radians(ll[0, 1])), dy))]
            sample = along[-1] * np.array([.25, .5, .75])
            points = np.column_stack((np.interp(sample, along, ll[:, 0]), np.interp(sample, along, ll[:, 1])))
            result = sum(contains(*p) for p in points) >= 2
    memo[i] = result
    return result


def _attr(feats, i, name):
    col = feats.attrs.get(name)
    return str(col[i] or "").strip().lower() if col is not None else ""


def walk_profile(feats, i, cls, subclass, raw):
    """Historic pedestrian streets and paths use their mapped width independently of car roads."""
    if (not enabled() or cls not in LOCAL_PATHS or subclass == "crossing"
            or not can_use_setts(raw) or not _historic_line(feats, i)):
        return None
    import europewalks
    import roads

    if roads.unbuilt(feats, i) or roads.raw_level_ranges(feats, i):
        return None
    width = roads._osm(feats, "width", i, .55, 12.)
    if width is None:
        width = roads._rule_value(feats.rules.get("width"), i)
    default = 4. if cls == "pedestrian" else 1.4
    width = float(width) if width is not None and .55 <= float(width) <= 12. else default
    return europewalks.Walk(width, .2, .02, WALK_SURFACE)


def apply(feats, specs):
    """Match the inferred pavement and its walks on locally classified historic surface streets."""
    import roads

    for i, spec in enumerate(specs):
        if (spec is None or spec.cls not in LOCAL_STREETS or spec.kind not in roads.BUILT or spec.link
                or spec.median or (spec.lanes or 0) > 2 or (spec.kmh or 0) > 50):
            continue
        if not _historic_line(feats, i) or not can_use_setts(roads._surface_value(feats, i)):
            continue
        if (roads.is_ring(feats, i) or roads.raw_level_ranges(feats, i)
                or _attr(feats, i, "subclass") in {"parking_aisle", "driveway"}
                or _attr(feats, i, "osm_service") in {"parking_aisle", "driveway", "drive-through"}
                or roads._rule_value(feats.rules.get("subclass"), i) in {"parking_aisle", "driveway"}):
            continue
        street = spec.street
        if street is not None:
            street = street._replace(left=match_walk(feats, i, "left", street.left),
                                     right=match_walk(feats, i, "right", street.right))
        specs[i] = spec._replace(kind="cobble", surf="sett", street=street)
    return specs


def match_walk(feats, i, side, walk):
    if walk is None:
        return None
    from europewalks import MAPPED_SURFACE
    from streetfront import tags_of

    tags = tags_of(feats, i)
    raw = tags.get(f"sidewalk:{side}:surface") or tags.get("sidewalk:both:surface") or tags.get("sidewalk:surface")
    style = WALK_SURFACE if can_use_setts(raw) else MAPPED_SURFACE.get(raw, walk.surface)
    return walk._replace(surface=style)

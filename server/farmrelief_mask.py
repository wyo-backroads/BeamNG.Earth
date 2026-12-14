"""Raster exclusions for physical crop rows, from map layers already available to the terrain builder."""
import math

import numpy as np

import dmath
import farmmask
import fast
import mapcells
import mapgeom
import roads

SHOULDER_M = 6.0          # includes frontage, the verge and movement of the paved face away from the mapped line
MAX_WIDTH_M = 100.0       # the maximum recognized mapping width; its half plus the shoulder fits the fetch halo
ROAD_SEARCH_M = 60.0
PROTECTED_CLASSES = (10, 50, 70, 80, 90, 95)   # forest, built, snow, water, wetland, mangrove (WorldCover)
# Sports paint can be only 35 mm above its pad. A farm crest is 80 mm.
# Mask even a partial facility before forming the tapered headland. Its whole
# outline or grading plan may arrive separately from this terrain chunk.
PROTECTED_AREAS = farmmask.SETTLEMENT_CLASSES | farmmask.MANAGED_OPEN | {
    "parking", "pedestrian", "plaza", "farmyard", "aerodrome", "runway", "taxiway", "apron"}


def road_keys(lat, lon):
    """Cells whose road layers can contribute to terrain samples, with room for road width and shoulders."""
    degrees = ROAD_SEARCH_M / 110_000.0
    cos_lat = dmath.cos(math.radians(float(np.max(np.abs(lat)))))
    return mapcells.cells_for_points(lat, lon, degrees, degrees / max(cos_lat, .25))


def _roads_in_memory(md, keys):
    """Use already decoded layers only. A complete empty Features is distinct from an absent layer."""
    memory = getattr(md, "_mem", None)
    lock = getattr(md, "_mem_lock", None)
    if memory is None or lock is None:
        return None
    with lock:
        entries = [memory.get((str(key), "roads")) for key in keys]
    return [entry[0] for entry in entries] if all(entry is not None and entry[0] is not None for entry in entries) else None


def _road_widths(feats):
    """Conservative width from the same class defaults and mapped width/lanes as the rendered roads."""
    n = len(feats)
    classes = feats.attrs.get("class", ["unknown"] * n)
    default = roads.STYLE["unknown"][0]
    result = np.array([roads.STYLE.get(str(c), (default,))[0] for c in classes], np.float64)
    tags = fast._ef.osm_values(feats.attrs.get("osm_width"), n, 0.5, MAX_WIDTH_M)
    result = np.fmax(result, tags)
    lanes = fast._ef.osm_values(feats.attrs.get("osm_lanes"), n, 1., 24.)
    result = np.fmax(result, lanes * max(roads.LANE_W.values()))
    widths = feats.rules.get("width")
    if widths is not None and len(widths):
        value = np.asarray(widths.value, np.float64)
        valid = np.isfinite(value) & (value >= 0.5) & (value <= MAX_WIDTH_M)
        np.maximum.at(result, widths.feature[valid], value[valid])
    return result * .5 + SHOULDER_M


def _road_polylines(frame, feats):
    """Keep the ENU road polylines and bounds per decoded cell, with a single cached anchor."""
    key = (frame.lat0, frame.lon0, frame.h0)
    found = getattr(feats, "_farmrelief_lines", None)
    if found is not None and key == found[0]:
        return found[1]
    radius = _road_widths(feats)
    all_xy = feats.xy_in(frame)
    lines, widths, bounds = [], [], []
    for i in np.flatnonzero(feats.kind == mapgeom.LINE):
        for part in feats.parts(i, all_xy):
            for line in part:
                if len(line) >= 2:
                    half = radius[i]
                    lines.append(line)
                    widths.append(half)
                    bounds.append([*(line.min(axis=0) - half), *(line.max(axis=0) + half)])
    polylines = lines, widths, np.asarray(bounds, np.float64).reshape(-1, 4).T
    feats._farmrelief_lines = (key, polylines)
    return polylines


def _area_polygons(frame, feats):
    key = (frame.lat0, frame.lon0, frame.h0)
    found = getattr(feats, "_farmrelief_areas", None)
    if found is not None and key == found[0]:
        return found[1]
    if getattr(feats, "layer", "") == "water":
        parts = (part for i in np.flatnonzero(feats.kind == mapgeom.POLYGON) for part in feats.parts(i))
    else:
        parts = (part for _, _, part in farmmask.parts((feats,), PROTECTED_AREAS))
    polygons = []
    for part in parts:
        if part and len(part[0]) >= 3:
            rings = [np.column_stack(mapgeom.enu_xy(feats, frame, r)) for r in part if len(r) >= 3]
            polygons.append((rings, *rings[0].min(axis=0), *rings[0].max(axis=0)))
    feats._farmrelief_areas = key, polygons
    return polygons


def _areas(mask, frame, land, origin, square):
    points, rings, polygons = [], [0], [0]
    x0, y0 = origin
    x1, y1 = origin + (np.asarray(mask.shape[::-1]) - 1) * square
    for feats in land:
        if feats is None or not len(feats):
            continue
        for part, left, bottom, right, top in _area_polygons(frame, feats):
            if left > x1 or right < x0 or bottom > y1 or top < y0:
                continue
            for ring in part:
                points.append((ring - origin) / square + .5)
                rings.append(rings[-1] + len(ring))
            polygons.append(len(points))
    if points:
        fast._ef.gg_fill_polys(mask, np.concatenate(points), np.asarray(rings, np.int64),
                              np.asarray(polygons, np.int64), np.ones(len(polygons) - 1, np.uint32))


def blocked(frame, lat, lon, md, *, origin, square, classes=None, land=(), road_layers=None):
    """Boolean exclusion mask on a haloed regular south-first ENU grid, or None if roads are unavailable.

    A caller supplying road_layers certifies it has complete data across road_keys(). This function does no loading
    and never asks road planners or measured-width caches for new work. Mapped land layers can include water.
    """
    if road_layers is None:
        road_layers = _roads_in_memory(md, road_keys(lat, lon))
        if road_layers is None:
            return None
    elif any(f is None for f in road_layers):
        return None

    shape = lat.shape
    origin = np.asarray(origin, np.float64)
    x0, y0 = origin
    x1, y1 = origin + (np.asarray(shape[::-1]) - 1) * square
    mask = np.zeros(shape, np.uint32)
    points, ends, widths = [], [0], []
    for feats in road_layers:
        if not len(feats):
            continue
        lines, halves, (left, bottom, right, top) = _road_polylines(frame, feats)
        for i in np.flatnonzero((left <= x1) & (right >= x0) & (bottom <= y1) & (top >= y0)):
            line, half = lines[i], halves[i]
            points.append((line - origin) / square + .5)
            ends.append(ends[-1] + len(line))
            widths.append(half / square)
    if points:
        fast._ef.gg_fill_lines(mask, np.concatenate(points), np.asarray(ends, np.int64),
                              np.asarray(widths, np.float64), np.ones(len(points), np.uint32))
    _areas(mask, frame, land, origin, square)
    if classes is not None:
        mask[np.isin(classes, PROTECTED_CLASSES)] = 1
    return mask != 0

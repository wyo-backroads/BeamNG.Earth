"""Mapped French public fountains fitted to their basins and clear of traffic."""

import math
from typing import NamedTuple

import numpy as np

import dmath
import dnp
import geotiles
import mapgeom
import signplacement


MIN_RADIUS_M = .72   # Forest scales individual props to .3–2.5 times the source mesh.
MAX_RADIUS_M = 6.
POINT_RADIUS_M = 1.4
MAX_PER_TILE = 12
SAMPLES = np.array([(0., 0.), *((dmath.cos(i * math.tau / 8), dmath.sin(i * math.tau / 8)) for i in range(8))])
MODELS = (('fr_fountain_round', 2.38), ('fr_fountain_octagonal', 2.65), ('fr_fountain_mirror', .20))
MIRROR_PROBES = np.array([(x, y) for x in (-4.8, 0., 4.8) for y in (-2.4, 0., 2.4)])


class Site(NamedTuple):
    priority: int
    ident: str
    point: np.ndarray
    radius: float
    variant: int
    axis: np.ndarray | None = None


def _mirror(ident, ring):
    from buildings import oriented_box
    from frchurches import _inside_rectangle

    centre, axis, along, across = oriented_box(ring)
    if not 1.6 <= along / max(across, .01) <= 2.6:
        return None
    side = np.array([-axis[1], axis[0]])
    scale = min((along - .1) / 4.8, (across - .1) / 2.4, 2.5)
    for use in (scale, .93 * scale, .84 * scale):
        if use >= .3 and _inside_rectangle(ring, centre, axis, side, 4.8 * use, 2.4 * use):
            return Site(0, ident, centre, 2.4 * use, 2, axis)
    return None

def _source(frame, box, layers):
    from streetfront import tags_of

    near_lo = np.asarray(box[:2]) - MAX_RADIUS_M
    near_hi = np.asarray(box[2:]) + MAX_RADIUS_M
    for feats in layers:
        if feats is None or not len(feats):
            continue
        cls, subtype = (feats.attrs.get(key, np.broadcast_to('', (len(feats),))) for key in ('class', 'subtype'))
        possible = ((cls == 'fountain') | (subtype == 'fountain') |
                    (feats.attrs.get('amenity', '') == 'fountain'))
        if 'tags' in feats.attrs:
            possible |= np.isin(cls, ('amenity', 'water', 'water_feature'))
        indices = np.flatnonzero(possible & np.isin(feats.kind, (mapgeom.POINT, mapgeom.POLYGON)))
        if not len(indices):
            continue
        boxes = feats.boxes(frame)[indices]
        near = np.all(boxes[:, :2] <= near_hi, axis=1) & np.all(boxes[:, 2:] >= near_lo, axis=1)
        for i in indices[near]:
            tags = tags_of(feats, i)
            if cls[i] != 'fountain' and subtype[i] != 'fountain' and tags.get('amenity') != 'fountain' and (
                    'amenity' not in feats.attrs or feats.attrs['amenity'][i] != 'fountain'):
                continue
            if tags.get('covered') == 'yes' or tags.get('indoor') == 'yes' or tags.get('disused') == 'yes':
                continue
            if feats.clipped is not None and feats.clipped[i]:
                continue
            for part in feats.parts(i):
                if not part or not len(part[0]):
                    continue
                xy = np.column_stack(mapgeom.enu_xy(feats, frame, part[0]))
                ident = str(feats.ids[i])
                if feats.kind[i] == mapgeom.POINT:
                    yield Site(1, ident, xy[0], POINT_RADIUS_M, sum(ident.encode('utf-8')) % 2)
                    continue
                ring = signplacement.ring_of(xy)
                if ring is None:
                    continue
                if tags.get('natural') == 'water':
                    if (mirror := _mirror(ident, ring)) is not None:
                        yield mirror
                    continue
                width, depth = np.ptp(ring, axis=0)
                point = (ring.min(0) + ring.max(0)) * .5
                if (not signplacement.inside(point, ring) or min(width, depth) < 2 * MIN_RADIUS_M
                        or max(width, depth) > 2.7 * min(width, depth)):
                    continue
                if any(signplacement.inside(point, hole) for hole in (signplacement.ring_of(
                        np.column_stack(mapgeom.enu_xy(feats, frame, h))) for h in part[1:]) if hole is not None):
                    continue
                radius = min(signplacement.distance(point, ring), MAX_RADIUS_M)
                if radius >= MIN_RADIUS_M:
                    yield Site(0, ident, point, radius, 1 if len(ring) == 8 else 0)


def rows(frame, box, layers, carriageways, drives, rings, parking, z_at):
    """Emit at most one prop per mapped fountain without blocking a road or driveway."""
    candidates = sorted(_source(frame, box, layers), key=lambda v: v[:2])
    if not candidates:
        return []
    lanes = [(spec.width / 2., p) for _, spec, p, _ in carriageways
             if spec.cls not in ('footway', 'pedestrian', 'steps', 'path')]
    lanes.extend((ch['w'] / 2., np.asarray(ch['n'], np.float64)) for ch in drives if len(ch.get('n', ())) > 1)
    clearance = signplacement.pavement(lanes, (*rings, *parking))
    placed, used, seen = [], [], set()
    for _, ident, point, radius, variant, axis in candidates:
        if ident in seen or not np.isfinite(point).all() or any(
                dnp.norm(point - other) <= max(r, radius) + .65 for other, r in used):
            continue
        scale, yaw = radius / 2.4, 0.
        if axis is None:
            if not clearance.clear(point, radius + .45):
                continue
            samples = point + radius * SAMPLES
        else:
            side = np.array([-axis[1], axis[0]])
            yaw = math.degrees(dmath.atan2(axis[1], axis[0])) % 360.
            samples = point + dnp.matmul(scale * MIRROR_PROBES, np.array([axis, side]))
            if (not clearance.clear(point, .25) or any(not clearance.visible(point, q, .25) for q in samples) or
                    any(not clearance.visible(samples[a], samples[b], .25) for a, b in ((0, 2), (2, 8), (8, 6), (6, 0)))):
                continue
        seen.add(ident)
        used.append((point, radius))
        if not geotiles.box_owns(box, *point):
            continue
        z = np.asarray(z_at(*samples.T), np.float64)
        if not np.isfinite(z).all() or np.ptp(z) > min(.55, .14 + radius * .12):
            continue
        group, model_height = MODELS[variant]
        placed.append([group, round(float(point[0]), 3), round(float(point[1]), 3), round(float(np.min(z)), 3),
                       yaw, scale, round(model_height * scale, 3), .1])
        if len(placed) == MAX_PER_TILE:
            break
    return placed

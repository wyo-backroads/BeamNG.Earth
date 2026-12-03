"""Fit the shared French road width to verified single-carriageway ring connectors."""
from collections import defaultdict
import math

import numpy as np

import dmath
import dnp


CLASSES = {'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street'}
RING_CLASSES = CLASSES | {'trunk'}
CONNECTOR_WIDTH_M = 4.
MAX_ARM_M = 85.
RING_REACH_M = 135.
MAX_ROADS = 128


def _line(feats, i):
    import mapgeom

    if feats.kind[i] != mapgeom.LINE or (feats.clipped is not None and feats.clipped[i]):
        return None
    parts = feats.parts(i)
    if len(parts) == 1 and len(parts[0]) == 1:
        line = parts[0][0]
        if len(line) >= 2 and np.isfinite(line).all():
            return line
    return None


def _node(point):
    # Match mapped vertices, never the neighbouring pavement at a nearby crossing.
    return round(float(point[0]), 7), round(float(point[1]), 7)


def _metric(latitude):
    return np.array([111320. * dmath.cos(math.radians(latitude)), 110540.])


def _directed(feats, i, direction):
    table = feats.rules.get('oneway')
    if table is not None:
        parts = table.rows(i)
        if len(parts):
            return (all(table.value[j] == direction for j in parts)
                    and any(table.start[j] <= .001 and table.end[j] >= .999 for j in parts))
    tags = feats.attrs.get('osm_oneway')
    value = str(tags[i]).lower() if tags is not None else ''
    return value in ({'yes', 'true', '1'} if direction > 0 else {'-1'})


def _short_pair(branches, unmeasured, specs, lanes):
    if len(branches) != 2:
        return None
    a, b = branches
    if a[1] == b[1] or specs[a[0]].cls != specs[b[0]].cls:
        return None
    incoming, outgoing = (a, b) if a[1] else (b, a)
    if any(i not in unmeasured or max(specs[i].lanes or 0, lanes[i]) >= 2 for i, _, _ in branches):
        return None
    if not any(specs[i].width > CONNECTOR_WIDTH_M for i, _, _ in branches):
        return None
    return incoming, outgoing


def _same_ring(rows, joins):
    import islands

    verified = islands.ring_directions(rows)
    if not verified:
        return False
    endpoints = defaultdict(list)
    paths = {}
    for i, _, line, _ in rows:
        if i not in verified:
            continue
        # Use its mapped vertex joins to establish one closed component.
        left, right = _node(line[0]), _node(line[-1])
        endpoints[left].append(i)
        endpoints[right].append(i)
        paths[i] = (left, right, {_node(p) for p in line})
    first, second = map(_node, joins)
    starts = [i for i, (_, _, vertices) in paths.items() if first in vertices]
    ends = [i for i, (_, _, vertices) in paths.items() if second in vertices]
    if not starts or not ends:
        return False
    todo, seen = [starts[0]], set()
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        left, right, _ = paths[i]
        for node in (left, right):
            if len(endpoints[node]) != 2:
                return False
            todo.extend(endpoints[node])
    return seen.issuperset(starts) and seen.issuperset(ends)


def fit(feats, specs, unmeasured):
    """Indices of paired roundabout arms whose fallback pavement is too wide."""
    import roads
    import roundabouts

    if not unmeasured or not roundabouts.enabled():
        return set()
    if not any(specs[i].oneway and specs[i].cls in CLASSES and specs[i].width > CONNECTOR_WIDTH_M
               and (specs[i].lanes or 0) < 2 for i in unmeasured):
        return set()
    forks = defaultdict(list)
    for i, spec in enumerate(specs):
        if (spec is None or not spec.france or spec.cls not in CLASSES or spec.mountain or spec.median
                or not spec.oneway or spec.dir not in (-1, 1) or roads.is_ring(feats, i)):
            continue
        line = _line(feats, i)
        if line is None or _node(line[0]) == _node(line[-1]) or roads.raw_level_ranges(feats, i):
            continue
        length = float(dnp.norm(np.diff(line, axis=0) * _metric(line[0, 1]), axis=1).sum())
        if not 7. <= length <= MAX_ARM_M or not _directed(feats, i, spec.dir):
            continue
        line = line[::spec.dir]
        forks[_node(line[0])].append((i, True, line))
        forks[_node(line[-1])].append((i, False, line[::-1]))

    fitted = set()
    boxes = feats.lonlat_boxes()
    lanes = roads._lane_evidence(feats)
    for fork, arms in forks.items():
        pair = _short_pair(arms, unmeasured, specs, lanes)
        if pair is None:
            continue
        incoming, outgoing = pair
        if any(roads._osm(feats, 'width', a[0]) is not None for a in pair):
            continue
        joins = np.array([incoming[2][-1], outgoing[2][-1]])
        centre = joins.mean(axis=0)
        scale = _metric(centre[1])
        axis = (centre-fork)*scale
        separation = (joins[1]-joins[0])*scale
        # French traffic enters on the right of the separating space.
        length = dnp.norm(axis)
        if length < 5. or not 1.5 < (axis[0]*separation[1]-axis[1]*separation[0])/length < 32.:
            continue
        radius = RING_REACH_M/scale
        nearby = np.flatnonzero(np.all(boxes[:, :2] <= centre+radius, axis=1)
                                & np.all(boxes[:, 2:] >= centre-radius, axis=1))
        if len(nearby) > MAX_ROADS:
            continue
        local = []
        for i in nearby:
            spec = specs[i]
            if spec is None or spec.cls not in RING_CLASSES or not spec.france:
                continue
            if (line := _line(feats, i)) is not None and not roads.raw_level_ranges(feats, i):
                local.append((int(i), spec, (line-centre)*scale, 0.))
        if _same_ring(local, (joins-centre)*scale):
            fitted.update((incoming[0], outgoing[0]))
    return fitted

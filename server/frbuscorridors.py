"""Leave room for mapped, centrally running French busways in inferred road widths."""

from collections import defaultdict
import math

import numpy as np

import dmath
import furniture


CLASSES = {'primary', 'secondary', 'tertiary', 'unclassified', 'residential'}
SAMPLE_M = 8.
MIN_PAIR_M = 64.
CURB_GAP_M = .70
MIN_GAP_M = .25
TRAFFIC_LANE_M = 3.10
BUS_LANE_M = 2.80


def _lines(feats, rows):
    import roads

    for i in rows:
        parts = feats.parts(i)
        if len(parts) != 1 or len(parts[0]) != 1 or roads.raw_level_ranges(feats, i) or roads.is_ring(feats, i):
            continue
        p = np.asarray(parts[0][0], dtype=np.float64)
        if len(p) >= 2 and np.isfinite(p).all():
            yield i, p


def _side(road, direction, samples, axes):
    along = furniture._project(road, samples)
    points, headings = furniture._at(road, along)
    forward = headings * direction
    delta = samples - points
    inward = forward[:, 0] * delta[:, 1] - forward[:, 1] * delta[:, 0]
    alignment = np.sum(forward * axes, axis=1)
    valid = ((inward >= 4.4) & (inward <= 12.)
             & (np.abs(alignment) >= .92) & (np.abs(np.sum(headings * delta, axis=1)) <= 1.4)
             & (along >= 2.) & (along <= furniture._arclen(road)[-1] - 2.))
    return inward, alignment, valid


def _sustained(mask):
    count = int(MIN_PAIR_M / SAMPLE_M)
    return len(mask) >= count and np.max(np.convolve(mask, np.ones(count, dtype=np.uint8), mode='valid')) == count


def _flank_width(spec, can_narrow):
    if can_narrow:
        return min(spec.width, TRAFFIC_LANE_M * (spec.lanes or 1))
    return spec.width


def fit(feats, specs, unmeasured):
    """Fit unmeasured traffic lanes only where a real busway has a matching opposing pair.

    Both flanks must face the reservation and run parallel to it for a sustained
    distance. Their centre lines and any measured road or busway width take precedence.
    """
    names = feats.attrs.get('name')
    if names is None or not unmeasured:
        return
    busways = [i for i, spec in enumerate(specs) if spec is not None and spec.france and spec.urban
               and spec.cls == 'busway' and not spec.oneway and 5.5 <= spec.width <= 8.5 and names[i]]
    if not busways:
        return
    names_with_busways = {names[i] for i in busways}
    flanks = defaultdict(list)
    candidates = [i for i, spec in enumerate(specs)
                  if spec is not None and spec.france and spec.kind == 'paved' and spec.cls in CLASSES
                  and spec.oneway and spec.dir in (-1, 1) and not spec.link and not spec.mountain
                  and (spec.kmh is None or spec.kmh <= 60) and names[i] in names_with_busways]
    for i, road in _lines(feats, candidates):
        flanks[names[i]].append((i, road))
    fits = defaultdict(list)
    for i, busway in _lines(feats, busways):
        origin = busway[0]
        scale = [111320. * dmath.cos(math.radians(float(origin[1]))), 111132.]
        path = (busway - origin) * scale
        length = furniture._arclen(path)[-1]
        if length < MIN_PAIR_M:
            continue
        stations = np.arange(SAMPLE_M / 2, length, SAMPLE_M)
        samples, axes = furniture._at(path, stations)
        road_min, road_max = path.min(0) - 13., path.max(0) + 13.
        sides = []
        for j, raw in flanks[names[i]]:
            road = (raw - origin) * scale
            if (road.min(0) > road_max).any() or (road.max(0) < road_min).any():
                continue
            inward, alignment, valid = _side(road, specs[j].dir, samples, axes)
            if _sustained(valid):
                sides.append((j, inward, alignment, valid, furniture._arclen(road)[-1]))
        paired_sides = []
        for j, inward, direction, matched, run in sides:
            opposite = np.zeros_like(matched)
            for k, _, axis, valid, _ in sides:
                if k != j:
                    opposite |= valid & (direction * axis <= -.84)
            paired = matched & opposite
            if not _sustained(paired):
                continue
            paired_sides.append((j, paired, run, float(inward[paired].min())))
        if not paired_sides:
            continue
        bus = specs[i]
        width = bus.width
        covered = np.logical_or.reduce([pair for _, pair, _, _ in paired_sides])
        if i in unmeasured and covered.sum() * SAMPLE_M >= .62 * length:
            # Squeeze the default busway only enough to leave a usable car lane
            # and a slim buffer. Wider portions still fit a raised curb band.
            maximum = min(2 * (inward - MIN_GAP_M) - _flank_width(specs[j], j in unmeasured)
                          for j, _, _, inward in paired_sides)
            if BUS_LANE_M * (bus.lanes or 2) <= maximum < width:
                width = maximum
                specs[i] = bus._replace(width=width)
        for j, paired, run, inward in paired_sides:
            if j in unmeasured:
                fits[j].append((paired.sum() * SAMPLE_M, run, inward - width / 2))
    for i, evidence in sorted(fits.items()):
        spec = specs[i]
        run = evidence[0][1]
        # A brief crossing of a bus street must not narrow the rest of a long way.
        if sum(e[0] for e in evidence) < .62 * run:
            continue
        space = min(e[2] for e in evidence)
        minimum = TRAFFIC_LANE_M * (spec.lanes or 1)
        if space < minimum / 2 + MIN_GAP_M - 1.e-6:
            continue
        usable = max(minimum, 2 * (space - CURB_GAP_M))
        if usable >= spec.width:
            continue
        specs[i] = spec._replace(width=usable, parking=False)

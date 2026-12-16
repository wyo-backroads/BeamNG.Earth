"""Infer small private gardens behind plausible French residential footprints."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice

import dnp
import numpy as np

import fences
import streetfront
from francehouses import HOUSE_CLASSES, UNTYPED


MIN_WIDTH_M = 3.5
MIN_DEPTH_M = 3.5
MIN_COMPACT_M = 2.6
MIN_COMPACT_AREA_M2 = 8.0
MAX_DEPTH_M = 14.0
APPROACH_M = 48.0
FRONT_CLEARANCE_M = .65
FENCE_CLEARANCE_M = .40
NEIGHBOUR_GAP_M = .60
BUILDING_BUCKET_M = 22.
MAX_GRADE = .35
_LAYOUT_BATCH = 128


@dataclass(frozen=True)
class Yard:
    seed: object
    poly: np.ndarray
    boundaries: tuple
    green: bool
    plots: object = None
    own: object = None
    house: str = ""
    fitted: bool = False
    entry: object = None


def _wall_frames(ring, front, approach, *, compact):
    """Prefer the rear façade and consider wider side yards when the rear is crowded."""
    from buildings import _area2

    edges = np.roll(ring, -1, axis=0) - ring
    widths = dnp.norm(edges, axis=1)
    tangent = edges / np.maximum(widths, .001)[:, None]
    winding = 1 if _area2(ring) > 0 else -1
    normals = np.c_[tangent[:, 1], -tangent[:, 0]] * winding
    mid = ring + edges * .5
    away = front[5] if front is not None else approach
    if not compact:
        if front is None:
            return
        depths = dnp.matmul(mid - front[1], away)
        rear = ((dnp.matmul(normals, away) >= .75) & (np.abs(dnp.matmul(tangent, front[2])) >= .72)
                & (depths >= 4.) & (widths >= MIN_WIDTH_M + 1.))
        order = np.flatnonzero(rear)
        if len(order):
            score = depths + .30 * np.minimum(widths, 15.)
            order = [order[np.argmax(score[order])]]
    elif away is None:
        order = np.argsort(-widths, kind="stable")
        depths = np.full(len(ring), 4.)
    else:
        bearing = dnp.matmul(normals, away)
        depths = dnp.matmul(mid, away) - np.min(dnp.matmul(ring, away))
        order = np.flatnonzero((bearing >= -.35) & (widths >= MIN_COMPACT_M + 1.))
        lateral = depths + .30 * np.minimum(widths, 15.)
        order = order[np.lexsort((-lateral[order], bearing[order] < .65))]
    for i in order:
        if widths[i] >= MIN_COMPACT_M + 1.:
            yield (mid[i] + normals[i] * FRONT_CLEARANCE_M, -tangent[i] * winding,
                   normals[i], widths[i], depths[i])


def _approach(spec, ring, streets, accesses):
    """Find a property approach even on a bend, a service lane, or a long driveway."""
    middle = (ring.min(axis=0) + ring.max(axis=0)) * .5
    chosen = None
    for a, tangent, length, half, _ in (streets, accesses):
        station = np.clip(np.sum((middle - a) * tangent, axis=1), 0., length)
        delta = middle - (a + station[:, None] * tangent)
        distance = dnp.norm(delta, axis=1)
        clearance = distance - half
        scores = np.where((clearance >= .10) & (clearance <= APPROACH_M), clearance, np.inf)
        if len(scores) and np.isfinite(scores.min()):
            best = int(scores.argmin())
            if chosen is None or clearance[best] < chosen[0]:
                chosen = clearance[best], delta[best] / distance[best]
    if chosen is not None:
        return chosen[1]
    door = getattr(spec, "door", None)
    if door is not None and 0 <= door[0] < len(ring):
        from buildings import _area2
        edge = ring[(door[0] + 1) % len(ring)] - ring[door[0]]
        span = dnp.norm(edge)
        if span > .01:
            return np.array([-edge[1], edge[0]]) * (1 if _area2(ring) > 0 else -1) / span
    return None


class _NeighbourCentres:
    """Nearby footprint centres form a deterministic divider across house rows."""

    def __init__(self, rings):
        self.cells = defaultdict(list)
        for ring in rings:
            if len(ring) >= 3:
                centre = (np.min(ring, axis=0) + np.max(ring, axis=0)) * .5
                self.cells[self._cell(centre)].append(centre)

    @staticmethod
    def _cell(point):
        x, y = np.floor(point / BUILDING_BUCKET_M).astype(int)
        return x, y

    def partition(self, own, reach):
        low, high = self._cell(own - reach), self._cell(own + reach)
        centres = [centre for x in range(low[0], high[0] + 1) for y in range(low[1], high[1] + 1)
                   for centre in self.cells.get((x, y), ())]
        delta = np.asarray(centres, dtype=float).reshape(-1, 2) - own
        distance = dnp.norm(delta, axis=1)
        keep = (distance > .8) & (distance <= reach)
        return delta[keep] / distance[keep, None], distance[keep] * .5 - NEIGHBOUR_GAP_M


def _garden_shapes(wall, neighbours, own, box, *, compact):
    middle, axis, out, width, house_depth = wall
    half = min((width - 1.) * .5, 8.5)
    depth = min(5. + house_depth * .42, MAX_DEPTH_M)
    minimum = MIN_COMPACT_M if compact else MIN_DEPTH_M
    # A farther house cannot own any point in this yard, regardless of the fence setback.
    reach = 2. * (dnp.norm(middle - own) + dnp.hypot(half, depth) + NEIGHBOUR_GAP_M)
    normals, limits = neighbours.partition(own, reach)
    side = dnp.matmul(normals, axis)
    end = dnp.matmul(normals, out)
    room = limits - dnp.matmul(normals, middle - own)
    if compact:
        # Fit the garden to the owning tile instead of discarding an otherwise clear site at a seam.
        clearance = FENCE_CLEARANCE_M * (np.abs(axis) + np.abs(out))
        side = np.r_[side, -axis, axis]
        end = np.r_[end, -out, out]
        room = np.r_[room, middle - box[:2] - clearance, box[2:] - middle - clearance]
        room -= minimum * np.maximum(end, 0.)
    left, right = side < -1e-8, side > 1e-8
    if np.any(room[~(left | right)] < 0.):
        return
    lo = max(-half, np.max(room[left] / side[left], initial=-np.inf))
    hi = min(half, np.min(room[right] / side[right], initial=np.inf))
    minimum_width = MIN_COMPACT_M if compact else MIN_WIDTH_M
    if hi - lo < minimum_width:
        return
    if compact:
        room += minimum * np.maximum(end, 0.)
    positive = end > 1e-8
    ranges = {(lo, hi)}
    if compact:
        widths_and_steps = ((max(minimum_width, (hi - lo) * .65), (0., .5, 1.)),
                            (minimum_width, (0., .25, .5, .75, 1.)))
        for span, offsets in widths_and_steps:
            for share in offsets:
                start = lo + (hi - lo - span) * share
                ranges.add((start, start + span))
    fits = []
    for l, r in sorted(ranges):
        front_room = room - np.maximum(side * l, side * r)
        max_depth = min(depth, np.min(front_room[positive] / end[positive], initial=np.inf))
        min_depth = max(minimum, (MIN_COMPACT_AREA_M2 if compact else 14.) / (r - l))
        if max_depth + 1e-7 < min_depth:
            continue
        a, b = middle + l * axis, middle + r * axis
        lengths = {max_depth, max(min_depth, max_depth * .76), max(min_depth, max_depth * .53)}
        if compact:
            lengths.add(min_depth)
        for length in lengths:
            protected = _protected_quad(a, b, out, length)
            if np.any(protected < np.asarray(box[:2]) - 1e-7) or np.any(protected > np.asarray(box[2:]) + 1e-7):
                continue
            quad = np.array([a, b, b + length * out, a + length * out])
            fits.append(((r - l) * length, abs(r + l), quad, protected))
    for _, _, quad, protected in sorted(fits, key=lambda fit: (-fit[0], fit[1])):
        yield quad, protected


def _observed_shapes(wall, neighbours, own, box, plots):
    """Share the same neighbour partition and tile ownership as ordinary lawns."""
    middle, axis, out, width, _ = wall
    # Most rear facades lack two credible side runs. Avoid constructing an
    # 80 m neighbourhood of clipping planes for an empty lot proposal.
    if not plots.shapes(middle, axis, out, float(width), []):
        return
    reach = 2. * (dnp.norm(middle - own) + 40. + NEIGHBOUR_GAP_M)
    normals, limits = neighbours.partition(own, reach)
    room = limits - dnp.matmul(normals, middle - own)
    side = dnp.matmul(normals, axis)
    end = dnp.matmul(normals, out)
    clearance = .43 * (np.abs(axis) + np.abs(out))
    planes = np.column_stack((np.r_[side, -axis, axis], np.r_[end, -out, out],
                              np.r_[room, middle - box[:2] - clearance, box[2:] - middle - clearance]))
    for poly, margin in plots.shapes(middle, axis, out, float(width), planes.tolist()):
        yield np.asarray(poly), np.asarray(margin)


def _linear_obstructions(walks, carriageways, driveways, drives, box, *, paths=()):
    """Use finite-width path polygons so a thin diagonal path cannot pass between probes."""
    runs = [(line, spec.width / 2) for _, spec, line, _ in carriageways]
    runs += [(line, spec.width / 2) for _, spec, line in driveways]
    runs += [(np.asarray(d["n"]), d["w"] / 2) for d in drives if len(d["n"]) >= 2]
    for line, half in (*runs, *paths):
        q = np.asarray(line, float)[:, :2]
        if len(q) < 2:
            continue
        lo = np.minimum(q[:-1], q[1:]) - half - .8
        hi = np.maximum(q[:-1], q[1:]) + half + .8
        relevant = np.all(hi >= box[:2], axis=1) & np.all(lo <= box[2:], axis=1)
        a, b = q[:-1][relevant], q[1:][relevant]
        v = b - a
        span = dnp.norm(v, axis=1)
        keep = span > .03
        a, b, v = a[keep], b[keep], v[keep] / span[keep, None]
        across = np.c_[v[:, 1], -v[:, 0]] * (half + .30)
        a, b = a - .35 * v, b + .35 * v
        yield from np.stack((a - across, b - across, b + across, a + across), axis=1)
    for walk in walks:
        if "pts" in walk or "corner" in walk:
            curb, back = streetfront._walk_outline(walk)
            if len(curb) >= 2 and len(back) >= 2:
                yield np.concatenate((curb, back[::-1]))


def _protected_quad(a, b, out, depth):
    edge = b - a
    side = edge * (FENCE_CLEARANCE_M / dnp.norm(edge))
    a, b = a - side - FENCE_CLEARANCE_M * out, b + side - FENCE_CLEARANCE_M * out
    back = (depth + 2 * FENCE_CLEARANCE_M) * out
    return np.array([a, b, b + back, a + back])


def _yard_grade(yards, z_at):
    """Fence stages and lawn share the same graded ground, including their interior."""
    q = np.asarray(yards)
    # Evaluate both sides of a tapered plot, increasing the longitudinal
    # sampling only when an observed long plot is present in this batch.
    stages = 12 if np.any(dnp.norm(q[:, 3] - q[:, 0], axis=1) > MAX_DEPTH_M + .1) else 4
    depth = np.linspace(0., 1., stages + 1)[None, :, None, None]
    lateral = np.linspace(0., 1., 3)[None, None, :, None]
    edges = q[:, None, :2] * (1 - depth) + q[:, None, 3:1:-1] * depth
    places = edges[:, :, :1] * (1 - lateral) + edges[:, :, 1:] * lateral
    z = np.asarray(z_at(*places.reshape(-1, 2).T)).reshape(places.shape[:-1])
    cross = np.abs(np.diff(z, axis=2)) <= .13 + MAX_GRADE * dnp.norm(np.diff(places, axis=2), axis=3)
    along = np.abs(np.diff(z, axis=1)) <= .13 + MAX_GRADE * dnp.norm(np.diff(places, axis=1), axis=3)
    return np.isfinite(z).all(axis=(1, 2)) & cross.all(axis=(1, 2)) & along.all(axis=(1, 2))


def plan(houses, rings, walks, carriageways, barriers, paved, green, drives, z_at, photo=None, *,
         box, residential=(), public=(), driveways=(), plots=None):
    """Give each suitable house the largest clear rear garden it can fit, or a smaller side garden."""
    if not houses:
        return []
    streets = fences._street_segments(carriageways, kinds=("paved", "cobble", "dirt", "gravel"))
    service_ways = [(key, spec._replace(cls="residential"), line, 0.)
                    for key, spec, line, *_ in (*carriageways, *driveways) if spec.cls in {"service", "track"}]
    accesses = fences._street_segments(service_ways, kinds=("paved", "cobble", "dirt", "gravel"))
    road_ends = streets[0] + streets[1] * streets[2][:, None]
    road_lo, road_hi = np.minimum(streets[0], road_ends), np.maximum(streets[0], road_ends)
    homes = streetfront._RingBounds(residential)
    neighbours = _NeighbourCentres(rings)
    candidates = []
    for spec, ring in houses:
        ring = np.asarray(ring, float)
        if len(ring) > 3 and np.array_equal(ring[0], ring[-1]):
            ring = ring[:-1]
        if len(ring) < 3 or not np.isfinite(ring).all() or (np.ptp(ring, axis=0) > 60.).any():
            continue
        cls = str(getattr(spec, "cls", "") or "").lower()
        if any(getattr(spec, attr, None) for attr in ("fr_apartment", "fr_hospital", "fr_commercial", "industrial")):
            continue
        if cls not in HOUSE_CLASSES and cls != "residential":
            if cls not in UNTYPED or not (getattr(spec, "fr_house", None)
                                         or streetfront._inside(ring.mean(0, keepdims=True), homes)[0]):
                continue
        nearby = (np.all(road_hi >= ring.min(0) - 28., axis=1) &
                  np.all(road_lo <= ring.max(0) + 28., axis=1))
        front = fences._street_front(ring, tuple(column[nearby] for column in streets),
                                     getattr(spec, "door", None), minimum_setback=.15)
        # Neighbour rings use the mapped footprint. The renderer can fit that
        # same house to a box shifted relative to its original bounds.
        mapped = getattr(spec, "ring", None)
        mapped = np.asarray(mapped, float) + box[:2] if mapped is not None and len(mapped) >= 3 else ring
        own = (mapped.min(axis=0) + mapped.max(axis=0)) * .5
        candidates.append((spec, ring, front, own))
    if not candidates:
        return []

    blocked = [*rings, *(ring for _, ring, _, _ in candidates), *paved, *public,
               *_linear_obstructions(walks, carriageways, driveways, drives, box)]
    blocked_bounds = streetfront._RingBounds(blocked)
    walls = streetfront._walls(blocked, barriers)
    planted_bounds = streetfront._RingBounds(green)
    result = {}

    def choices(compact, planned):
        for i, (spec, ring, front, own) in enumerate(candidates):
            if i in planned:
                continue
            approach = _approach(spec, ring, streets, accesses) if compact and front is None else None
            for n, wall in enumerate(_wall_frames(ring, front, approach, compact=compact)):
                if plots is not None and n == 0 and (not compact or front is None):
                    for quad, protected in _observed_shapes(wall, neighbours, own, box, plots):
                        yield i, quad, protected, True
                for quad, protected in _garden_shapes(wall, neighbours, own, box, compact=compact):
                    yield i, quad, protected, False

    # Bound candidate polygons as well as ray and terrain sample arrays.
    # Freeze the exclusion list at the beginning of each pass so batch
    # membership and sampling remain identical to an eager enumeration.
    for compact in (False, True):
        pending = choices(compact, set(result))
        while chunk := list(islice(pending, _LAYOUT_BATCH)):
            batch = [choice for choice in chunk if choice[0] not in result]
            if not batch:
                continue
            polygons = np.array([choice[1] for choice in batch])
            viable = ~streetfront._green_overlap(np.array([choice[2] for choice in batch]),
                                                 blocked_bounds, walls, barriers)
            if not viable.any():
                continue
            checked = polygons[viable]
            known_green = streetfront._inside(checked.mean(axis=1), planted_bounds)
            supported = np.ones(len(checked), dtype=bool)
            if photo is not None:
                known_green |= photo.strip_share(checked, photo.green) >= .30
                supported = known_green | (photo.strip_share(checked, photo.mask) < .50)
            if supported.any():
                supported[supported] = _yard_grade(checked[supported], z_at)
            for k, planted in zip(np.flatnonzero(viable)[supported], known_green[supported]):
                i, quad, _, fitted = batch[k]
                if i not in result:
                    spec, ring, _, own = candidates[i]
                    entry = (quad[0] + quad[1]) * .5
                    door = getattr(spec, "door", None)
                    if door is not None and 0 <= door[0] < len(ring):
                        a, b = ring[door[0]], ring[(door[0] + 1) % len(ring)]
                        where = a + (b - a) * np.clip(door[1] / max(.01, dnp.norm(b - a)), 0., 1.)
                        if dnp.norm(where - entry) <= .5 * dnp.norm(quad[1] - quad[0]) + 1.:
                            entry = where
                    # An unclassified building was already required to have
                    # either a modelled house or mapped residential use.
                    cls = str(getattr(spec, "cls", "") or "").lower()
                    if cls in UNTYPED:
                        cls = "house" if getattr(spec, "fr_house", None) else "residential"
                    result[i] = Yard(spec.seed, quad, (quad[[0, 3, 2, 1]],), bool(planted),
                                     plots, own, cls, fitted, entry)
    return [result[i] for i in sorted(result)]

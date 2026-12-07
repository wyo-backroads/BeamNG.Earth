"""Infer small private gardens behind plausible French residential footprints."""

from collections import defaultdict
from dataclasses import dataclass

import dnp
import numpy as np

import fences
import roads
import streetfront
from francehouses import HOUSE_CLASSES, UNTYPED


MIN_WIDTH_M = 3.5
MIN_DEPTH_M = 3.5
MAX_DEPTH_M = 14.0
FRONT_CLEARANCE_M = .65
FENCE_CLEARANCE_M = .40
NEIGHBOUR_GAP_M = .60
BUILDING_BUCKET_M = 22.
MAX_GRADE = .35


@dataclass(frozen=True)
class Yard:
    seed: object
    poly: np.ndarray
    boundaries: tuple
    green: bool


def _rear_wall(ring, front):
    """Find an outward-facing rear edge roughly parallel to the street frontage."""
    from buildings import _area2

    _, front_mid, front_along, _, _, away, _, _, _, _ = front
    next_point = np.roll(ring, -1, axis=0)
    edges = next_point - ring
    widths = dnp.norm(edges, axis=1)
    tangent = edges / np.maximum(widths, .001)[:, None]
    normals = np.c_[tangent[:, 1], -tangent[:, 0]] * (1 if _area2(ring) > 0 else -1)
    mid = (ring + next_point) * .5
    reach = (mid - front_mid) @ away
    candidates = np.flatnonzero((normals @ away >= .75) & (np.abs(tangent @ front_along) >= .72)
                                & (reach >= 4.) & (widths >= MIN_WIDTH_M + 1.))
    if not len(candidates):
        return None
    # A long rear façade is a useful boundary. Do not take a tiny projecting
    # stair or shed just because its wall sticks out farther.
    place = candidates[np.argmax(reach[candidates] + .30 * np.minimum(widths[candidates], 15.))]
    out = normals[place]
    axis = np.array([out[1], -out[0]])
    return mid[place] + out * FRONT_CLEARANCE_M, axis, out, widths[place], reach[place]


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


def _garden_shape(ring, front, neighbours, own):
    back = _rear_wall(ring, front)
    if back is None:
        return None
    middle, axis, out, width, house_depth = back
    half = min((width - 1.) * .5, 8.5)
    depth = min(5. + house_depth * .42, MAX_DEPTH_M)
    # Anything farther away than twice the yard's maximum reach cannot
    # own any point in the yard, even before the extra clearance is applied.
    reach = 2. * (dnp.norm(middle - own) + np.hypot(half, depth) + NEIGHBOUR_GAP_M)
    normals, limits = neighbours.partition(own, reach)
    side = normals @ axis
    room = limits - normals @ (middle - own)
    left, right = side < -1e-8, side > 1e-8
    if np.any(room[~(left | right)] < 0.):
        return None
    lo = max(-half, np.max(room[left] / side[left], initial=-np.inf))
    hi = min(half, np.min(room[right] / side[right], initial=np.inf))
    if hi - lo < MIN_WIDTH_M:
        return None
    end = normals @ out
    positive = end > 1e-8
    front_room = room - np.maximum(side * lo, side * hi)
    depth = min(depth, np.min(front_room[positive] / end[positive], initial=np.inf))
    if depth < MIN_DEPTH_M:
        return None
    return middle + lo * axis, middle + hi * axis, out, depth


def _linear_obstructions(walks, carriageways, driveways, drives, box):
    """Use finite-width path polygons so a thin diagonal path cannot pass between probes."""
    runs = [(line, spec.width / 2) for _, spec, line, _ in carriageways]
    runs += [(line, spec.width / 2) for _, spec, line in driveways]
    runs += [(np.asarray(d["n"]), d["w"] / 2) for d in drives if len(d["n"]) >= 2]
    for line, half in runs:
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


def _drivable_grade(yards, z_at):
    """Fence stages and lawn share the same graded ground, including their interior."""
    q = np.asarray(yards)
    axis, rear = q[:, 1] - q[:, 0], q[:, 3] - q[:, 0]
    places = (q[:, 0, None, None] + axis[:, None, None] * np.linspace(0., 1., 3)[None, None, :, None]
              + rear[:, None, None] * np.linspace(0., 1., 5)[None, :, None, None])
    z = np.asarray(z_at(*places.reshape(-1, 2).T)).reshape(places.shape[:-1])
    cross = np.abs(np.diff(z, axis=2)) <= .13 + MAX_GRADE * dnp.norm(axis, axis=1)[:, None, None] / 2
    along = np.abs(np.diff(z, axis=1)) <= .13 + MAX_GRADE * dnp.norm(rear, axis=1)[:, None, None] / 4
    return np.isfinite(z).all(axis=(1, 2)) & cross.all(axis=(1, 2)) & along.all(axis=(1, 2))


def plan(houses, rings, walks, carriageways, barriers, paved, green, drives, z_at, photo=None, *,
         box, residential=(), public=(), driveways=()):
    """Return clear, open-fronted back gardens for the houses owned by one tile."""
    if not houses:
        return []
    streets = fences._street_segments(carriageways, kinds=("paved", "cobble"))
    if not len(streets[0]):
        return []
    road_ends = streets[0] + streets[1] * streets[2][:, None]
    road_lo, road_hi = np.minimum(streets[0], road_ends), np.maximum(streets[0], road_ends)
    homes = streetfront._RingBounds(residential)
    neighbours = _NeighbourCentres(rings)
    plans, clearance, owners = [], [], []
    for spec, ring in houses:
        ring = np.asarray(ring, float)
        if len(ring) > 3 and np.array_equal(ring[0], ring[-1]):
            ring = ring[:-1]
        if len(ring) < 3 or not np.isfinite(ring).all() or (np.ptp(ring, axis=0) > 60.).any():
            continue
        cls = str(getattr(spec, "cls", "") or "").lower()
        if cls not in HOUSE_CLASSES:
            if cls not in UNTYPED or not (getattr(spec, "fr_house", None)
                                         or streetfront._inside(ring.mean(0, keepdims=True), homes)[0]):
                continue
        nearby = (np.all(road_hi >= ring.min(0) - 28., axis=1) &
                  np.all(road_lo <= ring.max(0) + 28., axis=1))
        if not nearby.any():
            continue
        front = fences._street_front(ring, tuple(column[nearby] for column in streets),
                                     getattr(spec, "door", None), minimum_setback=.15)
        if front is None:
            continue
        # Neighbour rings use the mapped footprint. The renderer can fit that
        # same house to a box shifted relative to its original bounds.
        mapped = getattr(spec, "ring", None)
        mapped = np.asarray(mapped, float) + box[:2] if mapped is not None and len(mapped) >= 3 else ring
        own = (mapped.min(axis=0) + mapped.max(axis=0)) * .5
        shape = _garden_shape(ring, front, neighbours, own)
        if shape is None:
            continue
        a, b, out, depth = shape
        owner = len(owners)
        owners.append(spec.seed)
        for length in sorted({depth, max(MIN_DEPTH_M, depth * .76), max(MIN_DEPTH_M, depth * .53)}, reverse=True):
            protected = _protected_quad(a, b, out, length)
            # The tile owns both the fences and the terrain pad.
            if (np.any(protected < box[:2]) or np.any(protected > box[2:])
                    or length * dnp.norm(b - a) < 14.):
                continue
            plans.append((owner, np.array([a, b, b + length * out, a + length * out])))
            clearance.append(protected)

    if not plans:
        return []
    blocked = [*rings, *paved, *public, *_linear_obstructions(walks, carriageways, driveways, drives, box)]
    viable = ~streetfront._green_overlap(np.asarray(clearance), streetfront._RingBounds(blocked),
                                         streetfront._walls(blocked, barriers), barriers)
    polygons = np.array([quad for _, quad in plans])
    known_green = streetfront._inside(polygons.mean(axis=1), streetfront._RingBounds(green))
    if photo is not None:
        known_green |= photo.strip_share(polygons, photo.green) >= .30
        viable &= known_green | (photo.strip_share(polygons, photo.mask) < .50)
    if viable.any():
        viable[viable] = _drivable_grade(polygons[viable], z_at)
    result, used = [], set()
    for (owner, quad), accept, planted in zip(plans, viable, known_green):
        if accept and owner not in used:
            used.add(owner)
            result.append(Yard(owners[owner], quad, (quad[[0, 3, 2, 1]],), bool(planted)))
    return result

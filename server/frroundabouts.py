"""French B21-1 central-island signs for the approaches that enter a roundabout."""
import numpy as np

import dnp
import furniture
import geotiles
import islands
import roundabouts
import signmesh
import signplacement


WIDTH = signmesh.ROUNDABOUT_ARROW_DIAMETER
EDGE_CLEAR_M = .22
MIN_SEPARATION_M = 1.5
SHARED_VERTEX_M = .6


def has_island_in_tile(found, box):
    if not roundabouts.enabled():
        return False
    lo, hi = np.asarray(box[:2]), np.asarray(box[2:4])
    for island in found:
        if island.get('round'):
            ring = island['ring'] if island['ring'] is not None else island['poly']
            xy = ring[:, :2]
            if np.all(xy.min(0) <= hi) and np.all(xy.max(0) >= lo):
                return True
    return False


def _first_crossing(origin, direction, ring):
    """First boundary hit ahead of the entry; None for a tangent that misses."""
    edge = np.roll(ring, -1, axis=0) - ring
    delta = ring - origin
    den = signplacement.cross(direction, edge)
    active = abs(den) > 1e-9
    safe = np.where(active, den, 1.)
    along = signplacement.cross(delta, edge) / safe
    segment = signplacement.cross(delta, direction) / safe
    hits = along[active & (along >= -1e-6) & (segment >= -1e-6) & (segment <= 1.+1e-6)]
    return max(0., float(hits.min())) if len(hits) else None


def _candidate(line, spec, found, pavement, obstacles, occupied):
    inset = found['ring']
    ring = inset[:, :2] if inset is not None else found['poly']
    entry = line[0, :2]
    length = float(furniture._arclen(line)[-1])
    if length < 3.:
        return None
    stations = np.array([min(.55 * length, 7.), min(.85 * length, 15.)])
    points, outbound = furniture._at(line, stations)
    approach = entry - points[0, :2]
    approach_len = dnp.norm(approach)
    centre = ring.mean(0) - entry
    centre_len = dnp.norm(centre)
    if min(approach_len, centre_len) < 1e-6:
        return None
    approach = approach / approach_len
    centre = centre / centre_len
    eye = points[1, :2]
    if not spec.oneway:
        # The arm is stored away from the junction. Incoming traffic uses its left half.
        eye = eye + spec.width / 4 * np.array([-outbound[1, 1], outbound[1, 0]])

    if inset is None:
        # Some mapped rings surround a planted island even when the curb inset
        # solver finds no stable interior seed. Require actual pavement clearance.
        rim_width = 0.
        setbacks = ((3., 4.5, 6., 7.5, 9., 11.),)
        if found.get('large_sign_island'):
            setbacks += ((13., 15., 17.),)
    else:
        layers = roundabouts.island_layers(found, (islands.ISLAND_BAND_M / 2, islands.ISLAND_BAND_M))
        rim_width = max(offset + width / 2 for offset, width, _, _ in layers)
        # Prefer the verge of the island. An irregular paved apron may extend
        # farther inward at one entrance, where a deeper position can stay clear.
        setbacks = ((.38, .58, .85, 1.4, 2.1), (2.8, 3.7, 4.8, 6.2, 7.8))
    # Prefer the incoming driver's axis. Curved approaches may need a small
    # inward correction to hit the central island within the driver's view.
    rays = []
    for blend in (0., .35, .70, 1.):
        ray = (1 - blend) * approach + blend * centre
        ray = ray / max(dnp.norm(ray), 1e-9)
        hit = _first_crossing(entry, ray, ring)
        if hit is not None:
            rays.append((ray, hit + rim_width))
    for option in setbacks:
        for ray, start in rays:
            for setback in option:
                point = entry + (start + setback) * ray
                travel = point - eye
                travel = travel / max(dnp.norm(travel), 1e-9)
                if dnp.dot(travel, -outbound[1]) < .70:
                    continue
                if any(dnp.norm(point - q) < MIN_SEPARATION_M for q in occupied):
                    continue
                span = signplacement.span(point, travel, WIDTH)
                if not all(signplacement.inside(p, ring) and signplacement.distance(p, ring) >= rim_width + EDGE_CLEAR_M
                           for p in span):
                    continue
                if not pavement.visible(span[0], span[-1], EDGE_CLEAR_M):
                    continue
                if obstacles is not None and not obstacles.post(point, travel, WIDTH, [eye]):
                    continue
                return point, travel
    return None


def _interior_entries(entries, rings, roads):
    """Find incoming roads attached at a ring's interior vertices, including closed OSM ways."""
    ring_ids = {fid for f in rings for fid in f['inner']}
    parts = [line[1:-1] for fid, _, line, _ in roads if fid in ring_ids and len(line) > 2]
    if not parts:
        return []
    vertices = np.concatenate(parts)
    lo, hi = vertices.min(0) - SHARED_VERTEX_M, vertices.max(0) + SHARED_VERTEX_M
    used = {(fid, *line[0, :2]) for fid, _, line, _ in entries}
    added = []
    for fid, spec, line, _ in roads:
        if fid in ring_ids or spec.kind != 'paved' or len(line) < 2:
            continue
        for at_start, end in ((True, line[0]), (False, line[-1])):
            if spec.oneway and spec.dir and (spec.dir > 0) == at_start:
                continue
            if (fid, *end[:2]) in used or np.any(end < lo) or np.any(end > hi):
                continue
            if float(dnp.norm(vertices - end, axis=1).min()) <= SHARED_VERTEX_M:
                added.append((fid, spec, line if at_start else line[::-1], 0.))
    return added


def placements(entries, found, roads, box, *, occupied=(), obstacles=None, pavement_rings=(), decks=()):
    """One approach-facing arrow per usable entry, on its own central island.

    `entries` is roundabouts.entry_arms; the remaining geometry is from the
    same tile. Return (position XY, direction into the sign), with tile owners
    determined after spacing so adjacent tiles agree on close pairs.
    """
    flow = {fid: spec.dir for fid, spec, _, _ in roads if spec.oneway and spec.dir}
    rings = [f for f in found if f.get('round') and all(flow.get(fid, side) == side for fid, side in f['inner'].items())]
    if not rings or not roundabouts.enabled():
        return []
    entries = [*entries, *_interior_entries(entries, rings, roads)]
    if not entries:
        return []
    pavement = None
    placed = []
    taken = [np.asarray(p)[:2] for p in occupied]
    seen = set()
    for fid, spec, line, _ in sorted(entries, key=lambda a: (str(a[0]), *a[2][0, :2])):
        mouth = (fid, *line[0, :2])
        if mouth in seen:
            continue
        seen.add(mouth)
        candidates = ((signplacement.distance(line[0, :2], f['poly']), f) for f in rings if fid not in f['inner'])
        distance, found_ring = min(candidates, key=lambda candidate: candidate[0], default=(np.inf, None))
        if distance > islands.JOIN_APPROACH_M:
            continue
        if pavement is None:
            pavement = signplacement.pavement(
                [(spec.width / 2, line) for _, spec, line, _ in roads] + [(half, line) for line, half in decks],
                rings=pavement_rings,
            )
        result = _candidate(line, spec, found_ring, pavement, obstacles, taken)
        if result is not None:
            placed.append(result)
            taken.append(result[0])
    return [(p, travel) for p, travel in placed if geotiles.box_owns(box, *p)]

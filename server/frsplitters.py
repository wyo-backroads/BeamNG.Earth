"""French J5 boards at the incoming nose of usable roundabout splitters."""
import numpy as np

import dnp
import furniture
import islands
import roundabouts
import signmesh
import signplacement


ROADS = {'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street'}
WIDTH = signmesh.ISLAND_MARKER_WIDTH
MAX_ARM_M = 85.
SEP_M = 3.


def _near(point, box, margin=SEP_M):
    x, y = point[:2]
    return box[0]-margin <= x < box[2]+margin and box[1]-margin <= y < box[3]+margin


def _arms(roads, rings, box):
    ring_ids = {fid for ring in rings for fid in ring['inner']}
    # Retain interior vertices: Overture often supplies one closed ring way.
    nodes = [np.concatenate(parts) for ring in rings
             if (parts := [line[:, :2] for fid, _, line, _ in roads if fid in ring['inner']])]
    arms = []
    for fid, spec, line, _ in roads:
        if (fid in ring_ids or spec.kind != 'paved' or spec.cls not in ROADS
                or not spec.oneway or not spec.dir or len(line) < 2):
            continue
        line = line[::spec.dir]
        if not any(_near(end, box, MAX_ARM_M) for end in line[[0, -1]]):
            continue
        ends = [set() for _ in range(2)]
        for i, vertices in enumerate(nodes):
            for k, end in enumerate(line[[0, -1], :2]):
                if np.any(dnp.norm(vertices-end, axis=1) < islands.JOIN_APPROACH_M):
                    ends[k].add(i)
        if bool(ends[0]) == bool(ends[1]):
            continue
        if not 7. < furniture._arclen(line)[-1] <= MAX_ARM_M:
            continue
        arms.append((fid, spec.width/2, line, ends[0] or ends[1], bool(ends[1])))
    return sorted(arms, key=lambda arm: (str(arm[0]), *arm[2][0, :2]))


def _noses(roads, rings, box):
    """An entry/exit pair encloses a divider only if both share its outer junction."""
    arms = _arms(roads, rings, box)
    outgoing = [arm for arm in arms if not arm[-1]]
    for fid, half, incoming, ring, enters in arms:
        if not enters:
            continue
        choices = [(width, leaving) for other, width, leaving, destination, _ in outgoing if fid != other
                   and not ring.isdisjoint(destination) and dnp.norm(incoming[0, :2]-leaving[-1, :2]) < islands.JOIN_M]
        if len(choices) != 1:
            continue
        other_half, opposite = choices[0]
        last = furniture._arclen(incoming)[-1]-3.
        stations = np.array([d for d in (4., 6., 8., 11., 14., 18., 23., 29.) if d < last])
        if not len(stations):
            continue
        samples, headings = furniture._at(incoming, stations)
        other, facing = furniture._at(opposite, furniture._project(opposite, samples[:, :2]))
        for a, travel, b, back in zip(samples, headings, other, facing):
            left = np.array([-travel[1], travel[0]])
            gap = dnp.dot(b[:2]-a[:2], left)-half-other_half
            if gap < WIDTH+.35 or gap > 8. or dnp.dot(travel, back) > -.65 or abs(a[2]-b[2]) > .7:
                continue
            q = a[:2]+left*(half+gap/2.)
            yield fid, q, travel


def placements(found, refuges, roads, box, *, obstacles=None, decks=(), pavement_rings=()):
    """Return physical noses near the owning tile, before overlap/deduplication at its seam."""
    if not roundabouts.enabled():
        return []
    rings = [ring for ring in found if ring.get('round')]
    if not rings:
        return []
    noses = list(_noses(roads, rings, box))
    if not noses and not any('marker' in refuge for refuge in refuges):
        return []
    from roads import _blocker_segments
    from streetfront import _road_overlap

    pavement = [(fid, spec.width/2+.15, line) for fid, spec, line, _ in roads if len(line) > 1]
    pavement.extend((None, deck[1]+.15, deck[0]) for deck in decks)
    bounds = np.asarray([[*(path[:, :2].min(0)-half), *(path[:, :2].max(0)+half)]
                         for _, half, path in pavement]).reshape(-1, 4)
    placed, used = [], set()
    occupied_surface = None

    def add(fid, point, travel, z, refuge=False):
        if fid in used or any(dnp.norm(point-q) < SEP_M for q, _, _ in placed):
            return
        a, _, b = signplacement.span(point, travel, WIDTH+.12)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        nearby = np.flatnonzero(np.all(bounds[:, :2] <= hi, axis=1) & np.all(bounds[:, 2:] >= lo, axis=1))
        blockers = [(pavement[i][2], pavement[i][1]) for i in nearby if not refuge or pavement[i][0] != fid]
        if blockers and _road_overlap(np.array([[a, b]]), _blocker_segments(blockers))[0]:
            return
        if not refuge and occupied_surface is not None and not occupied_surface.visible(a, b, .08):
            return
        if obstacles is not None and not obstacles.post(point, travel, WIDTH, [point-travel*8.]):
            return
        used.add(fid)
        placed.append((point, travel, z))

    for refuge in refuges:
        if 'marker' in refuge:
            point, travel = refuge['marker']
            add(refuge['fid'], point[:2], travel, point[2], refuge=True)
    for fid, point, travel in noses:
        if fid not in used and occupied_surface is None:
            occupied_surface = signplacement.pavement([], rings=pavement_rings)
        add(fid, point, travel, None)
    return [(p, d, z) for p, d, z in placed if _near(p, box)]

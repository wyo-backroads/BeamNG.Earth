"""French C208 boards on mapped transitions off a motorway."""
import numpy as np

import dnp
import euguardrails
import frroadmesh
import furniture
import geotiles
import signmesh as sm
import signplacement

SIGNATURE = 'fr-motorway-end-2'
LOCAL = frozenset(('trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential'))
WIDTH = .90
LOWER_EDGE = 1.45
RING_JOIN_M = .6
BRIDGE_JOIN_M = .8


def _near_tile(point, box):
    return box[0]-40 <= point[0] <= box[2]+40 and box[1]-40 <= point[1] <= box[3]+40


def has_terminal_near(roads, box):
    """Could a motorway terminate where its board might lie in this tile?"""
    return any(spec.cls == 'motorway' and spec.kind == 'paved' and spec.oneway and spec.dir and len(line) >= 2
               and _near_tile(line[-1] if spec.dir > 0 else line[0], box) for _, spec, line, _ in roads)


def _stripe(mesh, a, b, width, y, material):
    a, b = np.asarray(a), np.asarray(b)
    dx, dz = b - a
    n = np.array([-dz, dx]) * (width / (2 * dnp.hypot(dx, dz)))
    mesh.face(material, [(x, y, z) for x, z in (a-n, b-n, b+n, a+n)])


def draw(mesh, position, travel):
    mesh.transform(position, travel)
    centre = LOWER_EDGE + WIDTH / 2
    mesh.box(sm.METAL, (0., .055, LOWER_EDGE / 2), (.035, .035, LOWER_EDGE / 2 + .14))
    frroadmesh.board(mesh, WIDTH, WIDTH, centre, sm.BLUE, edge=sm.WHITE, r=.036)
    # C208's white motorway pictogram is crossed by a red diagonal.
    for a, b, depth in (((-.06, .30), (-.20, -.30), -.10),
                        ((.06, .30), (.20, -.30), -.10),
                        ((-.19, .04), (.19, .04), -.128),
                        ((-.12, .165), (.12, .165), -.128),
                        ((0., -.30), (0., .015), -.10)):
        _stripe(mesh, (a[0], centre+a[1]), (b[0], centre+b[1]), .056, depth, sm.WHITE)
    _stripe(mesh, (-.35, centre-.32), (.35, centre+.32), .067, -.165, sm.RED)


def add(roads, box, country_at, mesh, *, ground=None, obstacles=None, decks=(),
        guardrails=(), pavement_rings=(), roundabouts=(), bridge_ends=()):
    """Place a board before a motorway exit road connects to a local road.

    Roundabout IDs allow a connection at a mapped interior vertex. Bridge
    ends are directed onward abutments, never approaches on which to place signs.
    """
    if not has_terminal_near(roads, box):
        return []
    indexed = [(i, spec, np.asarray(line), lon) for i, (_, spec, line, lon) in enumerate(roads)
               if spec.kind == 'paved' and len(line) >= 2]
    ring_ids = set(roundabouts)
    vertices = [line[1:-1] for i, spec, line, _ in indexed
                if roads[i][0] in ring_ids and spec.cls in LOCAL and len(line) > 2]
    ring_nodes = np.concatenate(vertices) if vertices else np.empty((0, 3))
    bridge_ends = [(np.asarray(xy)[:2], spec.cls) for xy, spec in bridge_ends]
    lines = {i: line for i, _, line, _ in indexed}
    ends = furniture._arms(indexed)
    pavement = barrier_segments = None
    obstacles = obstacles or signplacement.Context(ground=ground)
    records = []
    for key in sorted(ends):
        arms = ends[key]
        for arm in arms:
            fid, spec, _, junction, starts, length = arm
            if spec.cls != 'motorway' or not spec.oneway or not spec.dir or furniture._outbound(arm) or length < 12.:
                continue
            if not _near_tile(junction, box):
                continue
            outgoing = {other[1].cls for other in arms if other[0] != fid and abs(other[3][2]-junction[2]) <= 1.2
                        and (not other[1].oneway or furniture._outbound(other))}
            outgoing.update(cls for xy, cls in bridge_ends if dnp.norm(xy - junction[:2]) <= BRIDGE_JOIN_M)
            if 'motorway' in outgoing:
                continue
            if not outgoing.intersection(LOCAL) and not np.any(dnp.norm(ring_nodes - junction, axis=1) <= RING_JOIN_M):
                continue
            if country_at(*junction) != 'FR':
                continue
            if pavement is None:
                pavement = signplacement.pavement([(s.width / 2, line) for _, s, line, _ in indexed]
                                                    + [(half, line) for line, half in decks], pavement_rings)
                barrier_segments = euguardrails._rail_segments(guardrails)
            approach = lines[fid] if starts else lines[fid][::-1]
            point, tangent = furniture._at(approach, np.array([min(24., length - 4.)]))
            xy, road_z = point[0, :2], float(point[0, 2])
            travel = -tangent[0, :2]
            right = np.array([travel[1], -travel[0]])
            for extra in (1.2, 1.85, 2.55, 3.35):
                q = xy + right * (spec.width / 2 + WIDTH / 2 + extra)
                a, _, b = signplacement.span(q, travel, WIDTH)
                if (not pavement.visible(a, b, .35)
                        or not obstacles.post(q, travel, WIDTH, [xy-travel*25.])
                        or any(euguardrails._near_barrier(p, barrier_segments, .65) for p in (a, q, b))):
                    continue
                z = obstacles.z(q, road_z)
                if not np.isfinite(z) or abs(z-road_z) > 1.1 or country_at(*q, z) != 'FR':
                    continue
                if geotiles.box_owns(box, *q) and not any(dnp.norm(q-r['xy']) < 5. for r in records):
                    draw(mesh, (*q, z), travel)
                    records.append({'kind': 'fr_motorway_end', 'xy': q.tolist(), 'into': travel.tolist()})
                break
    return records

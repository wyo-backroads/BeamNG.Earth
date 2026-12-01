"""French C208 boards at directed mainline motorway ends."""

import numpy as np

import dnp
import exitsigns
import frhighwaysigns
import frmotorwayentry as entry
import frroadmesh
import signlayout
import signmesh as sm
import signroads


FACE_M = 1.25
STATIONS = (2., 8., 16., 24., 35., 48.)
MARGIN = max(STATIONS) + 40.


def _ends(graph, area):
    mainlines = {i for i in graph.main if not signroads.is_link(graph.features, i)}
    for node in graph.transitions:
        if not mainlines.intersection(graph.by_node[node]):
            continue
        incoming, outgoing = graph.at(node)
        for edge in incoming:
            if not edge.motorway:
                continue
            x, y = edge.path[-1]
            if not (area[0] <= x <= area[2] and area[1] <= y <= area[3]):
                continue
            onward = [other for other in outgoing if not other.link and other.target != edge.origin
                      and dnp.norm(other.path[0]-edge.path[-1]) <= 6.]
            if any(other.motorway for other in onward):
                continue
            forward = [other for other in onward if entry._continues(edge, other)]
            if len(forward) == 1 and forward[0].kind in entry.APPROACH:
                yield (node, edge.ident, forward[0].ident), edge


def placements(frame, context, features, box, elev, chunks=(), left_hand=False, occupied=()):
    """Place one C208 near each real same-direction motorway-to-local transition."""
    if left_hand or features is None or not len(features):
        return []
    area = tuple(v+d*MARGIN for v, d in zip(box, (-1., -1., 1., 1.)))
    graph = entry.Graph(frame, features, context, area, box, reach=MARGIN)
    planned = []
    for ident, edge in sorted(_ends(graph, area), key=lambda row: row[0]):
        for distance in STATIONS:
            if distance >= edge.length:
                break
            point, travel, _ = exitsigns._station(edge.path, edge.length-distance)
            sign = entry.mount_shoulder(frame, context, elev, chunks, (edge, point, travel), FACE_M, FACE_M)
            if sign is None or any(signlayout.overlap(sign, other, clearance=1.4) for other in (*occupied, *planned)):
                continue
            sign.update(kind='motorway_exit', id=ident)
            planned.append(sign)
            break
    return [sign for sign in planned if signlayout.owns(box, sign)]


def mesh(placements, origin):
    out = sm.Mesh(origin)
    out.materials = frhighwaysigns.MATERIALS
    for sign in placements:
        out.transform(sign['centre'], sign['travel'])
        face = sign['bottom']-sign['centre'][2]+FACE_M/2
        frroadmesh.board(out, FACE_M, FACE_M, face, frhighwaysigns.BLUE, edge=sm.WHITE)
        frroadmesh.pictogram(out, 'motorway', 0., face, FACE_M*1.04, white=True)
        y = frroadmesh.LETTERING_Y-sm.PRINT_GAP_M
        out.face(sm.print_ink(sm.RED), [(x, y, face+z)
                                       for x, z in ((-.40, -.48), (.48, .40), (.40, .48), (-.48, -.40))])
        top = face+.44*FACE_M
        out.box(sm.METAL, (0., .087, (top-.26)/2), (.042, .042, (top+.26)/2))
        out.box(sm.METAL, (0., .039, face), (.22, .028, .036))
    if not out.t:
        return None
    return np.asarray(out.p), np.asarray(out.t), np.asarray(out.uv), out.materials, np.asarray(out.tm)

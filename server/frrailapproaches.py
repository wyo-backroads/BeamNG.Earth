"""Advance warnings for French at-grade rail crossings.

Roadside stations and J10 faces follow IISR part 1, article 9-2 and part 2,
articles 34–35. The crossing collector supplies the actual crossing equipment.
"""

from functools import lru_cache

import numpy as np

import dnp
import frlocaldirections as directions
import frroadmesh as fr
import frwarningsmesh as warnings
import furniture
import geotiles
import signmesh as sm
import signplacement


RURAL_STATIONS = ((150., 3), (100., 2), (50., 1))
URBAN_STATIONS = ((45., 0),)
SHORT_URBAN_STATIONS = ((25., 0),)
REACH_M = 180.
TRIANGLE_WIDTH = .90
PLAQUE_WIDTH = 1.05
MARKER_WIDTH = .20
POST_GAP = 4.
CLASSES = frozenset(('trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'service', 'living_street'))


def _triangle(mesh, code, z):
    warnings._triangle(mesh, TRIANGLE_WIDTH, z)
    if code == 'A7':
        ink = warnings._Ink(mesh, TRIANGLE_WIDTH * .79, z - .070)
        for x in (-.173, 0., .173):
            ink.polygon(((x-.018, -.181), (x+.018, -.181), (x+.018, .061), (x, .095), (x-.018, .061)))
        for x in (-.173, 0.):
            ink.stroke(((x+.014, -.129), (x+.159, .037)), .027)
            ink.stroke(((x+.014, .037), (x+.159, -.129)), .027)
    else:
        ink = warnings._Ink(mesh, TRIANGLE_WIDTH * .92, z - .067)
        # Steam locomotive: cab, boiler, chimney, cowcatcher and three wheels.
        # The sign mesh uses triangle fans. Keep each piece convex so the
        # cab does not fill the space beside the chimney when viewed head-on.
        ink.polygon(((-.204, -.122), (.174, -.122), (.136, -.071), (-.173, -.071)))
        ink.rect(-.125, -.071, .116, .006)
        ink.rect(-.125, .006, .015, .060)
        ink.rect(.065, -.012, .091, .056)
        ink.rect(.049, .056, .105, .073)
        ink.polygon(((-.103, -.021), (-.031, -.021), (-.031, .030), (-.103, .030)), sm.WHITE, layer=1)
        for x, radius in ((-.092, .057), (.017, .047), (.109, .042)):
            ink.disc(x, -.119, radius)
            ink.disc(x, -.119, radius*.41, sm.WHITE, layer=1)


def _marker(mesh, top, stripes):
    face = fr.BOARD_FACE_Y
    half = MARKER_WIDTH / 2
    corners = ((-half, top-1.), (half, top-1.), (half, top), (-half, top))
    front = [(x, face, z) for x, z in corners]
    back = [(x, .018, z) for x, z in corners]
    mesh.face(sm.METAL, back[::-1])
    for i, after in enumerate((1, 2, 3, 0)):
        mesh.face(sm.METAL, (front[i], back[i], back[after], front[after]))
    mesh.face(sm.WHITE, front)
    # Seen from the incoming lane, the right shoulder is on the right and
    # each printed stripe descends toward the carriageway on the left.
    for i in range(stripes):
        z = top - .166 - .130*i
        y = fr.LETTERING_Y
        mesh.face(sm.print_ink(sm.RED), ((-half,y,z-.060), (half,y,z+.060),
                                        (half,y,z+.130), (-half,y,z+.010)))


def _face(mesh, pos, travel, code, stripes, legend):
    mesh.transform(pos, travel)
    top = 2.12 if code else 1.09
    mesh.box(sm.METAL, (0., .042, top/2), (.028, .028, top/2))
    if stripes:
        _marker(mesh, 1.21 if code else top, stripes)
    if code:
        _triangle(mesh, code, 2.06)
    if legend:
        fr.board(mesh, PLAQUE_WIDTH, .33, 1.47, sm.WHITE, r=.035)
        for text, z in zip(legend, (1.534, 1.408)):
            fr.lettering(mesh, text, z, .095, PLAQUE_WIDTH - .145)


def _approach(crossing, station, outward, graph_for_tile, reach):
    """Cut at the outermost rail, following a unique onward road if split."""
    line = np.asarray(crossing.line, dtype=float)[:, :2]
    lengths = furniture._arclen(line)
    [start], _ = furniture._at(line, np.array([station]))
    tail = line[lengths > station + .02] if outward > 0 else line[lengths < station - .02][::-1]
    ray = np.column_stack((np.vstack((start, tail)), np.zeros(1 + len(tail))))
    length = furniture._arclen(ray)[-1]
    # At a shared road endpoint each half supplies its own direction. Extending
    # the empty side would repeat the opposite half's complete sign series.
    if length <= .5 or length >= reach:
        return ray
    graph = graph_for_tile()
    at = ray[-1]
    arm = directions.Arm(-1, crossing.spec, ray[-2:], None, outward, False, True)
    following = directions._continuation(graph, arm, False, stop_at_junction=True)
    if following is None:
        return ray
    more = directions._approach_line(graph, following, reach=reach-length, stop_at_junction=True)
    start_index = int(dnp.norm(at[:2] - more[0, :2]) < .05)
    return np.concatenate((ray, more[start_index:]))


def _mount(box, clearance_for_tile, ground, line, length, station, width, road_width):
    pts, tangent = furniture._at(line, np.array([station, min(length, station+9.), min(length, station+19.)]))
    road, travel, eyes = pts[0, :2], -tangent[0], pts[1:, :2]
    right = directions._right(travel)
    shoulder = road_width/2 + max(1.15, width/2 + .65)
    # Establish the owner from the nominal verge, even if the post moves.
    if not geotiles.box_owns(box, *(road + right*shoulder)):
        return None
    clearance = clearance_for_tile()
    [z] = ground(np.asarray([road]))
    for offset in (shoulder, max(shoulder+.6, road_width/2+2.), shoulder+1.55, shoulder+2.65):
        q = road + right*offset
        if not clearance.face(q, z, travel, width, eyes):
            continue
        zz = clearance.obstacles.z(q, z)
        if np.isfinite(zz) and abs(zz-z) <= 1.45:
            return (float(q[0]), float(q[1]), zz), travel
    return None


def add(frame, box, mesh, *, approaches, roads, ground, obstacles=None, decks=(), guardrails=(),
        pavement_rings=(), occupied=(), country_at=None, context_roads=(), urban=None):
    """Paint warnings and directional countdowns on the local permanent sign mesh."""
    sites = [row for row in approaches if (row.gated or row.explicit_ungated or row.disused_passive)
             and row.spec.cls in CLASSES]
    if not sites:
        return []
    roads = tuple(roads)
    local_specs = {fid: spec for fid, spec, *_ in roads}

    @lru_cache(maxsize=1)
    def graph_for_tile():
        # Most through ways already span the series.
        view = [(fid, spec, np.column_stack((line[:, :2], np.zeros(len(line)))), lon)
                for fid, spec, line, lon in (*roads, *context_roads) if spec.cls in CLASSES]
        return directions.RoadGraph(view, {}, ())

    @lru_cache(maxsize=1)
    def clearance_for_tile():
        # Neighboring tiles see a crossing even if all of its posts are elsewhere.
        paved = [(spec.width/2, line) for _, spec, line, _ in roads if len(line) >= 2]
        pavement = signplacement.pavement(paved + [(half, line) for line, half in decks], pavement_rings)
        terrain = obstacles or signplacement.Context(ground=lambda x, y: ground(np.column_stack((x, y))))
        french = (lambda x, y, z: country_at(x, y, z) == 'FR') if country_at else (lambda x, y, z: True)
        return directions.Clearance(box, french, pavement, terrain, directions.barrier_context(guardrails),
                                    [(np.asarray(p)[:2], POST_GAP, None) for p in occupied])

    sign_rows = []
    for row in sorted(sites, key=lambda row: (row.road_id, row.first, row.last)):
        code = 'A7' if row.gated else 'A8'
        legend = (('SIGNAL', 'AUTOMATIQUE') if row.gated else ('FEU', 'CLIGNOTANT')) if row.automatic else ()
        local = local_specs.get(row.road_id, row.spec)
        road_width = local.width
        middle, _ = furniture._at(row.line[:, :2], np.array([(row.first+row.last)/2]))
        # The wide rail search has no land-cover sampler. Use the finalized
        # road's built-up evidence too: the rail bed can be an isolated grass
        # pixel in a town, where the rural series may not fit either approach.
        urban_crossing = (urban is not None and local.urban) or directions._urban(
            frame, (*middle[0], 0.), row.spec, urban)
        stations = URBAN_STATIONS if urban_crossing else RURAL_STATIONS
        for outer_station, outward in ((row.first, -1), (row.last, 1)):
            if row.spec.oneway and outward != -int(row.spec.dir or 1):
                continue
            line = _approach(row, outer_station, outward, graph_for_tile, stations[0][0]+19.)
            length = furniture._arclen(line)[-1]
            if not directions._near_box(box, line[0, :2], REACH_M):
                continue
            latitude, longitude, _ = frame.enu_to_geodetic(*line[0])
            # Keep a warning on the crossing's own approach when a junction
            # leaves too little room for its usual built-up-area placement.
            short_approach = urban_crossing and row.inventory_id is not None and length < stations[0][0] + 4.
            for station, stripes in SHORT_URBAN_STATIONS if short_approach else stations:
                if length < station + 4.:
                    continue
                warning = code if stripes in (0, 3) else None
                plate = legend if warning else ()
                width = PLAQUE_WIDTH if plate else TRIANGLE_WIDTH if warning else MARKER_WIDTH
                mount = _mount(box, clearance_for_tile, ground, line, length, station, width, road_width)
                if mount is None:
                    continue
                pos, travel = mount
                _face(mesh, pos, travel, warning, stripes, plate)
                clearance_for_tile().occupied.append((np.asarray(pos)[:2], POST_GAP, None))
                sign_rows.append(dict(id=f'{row.road_id}/{latitude:.7f},{longitude:.7f}/{outward}/{int(station)}',
                                      kind='fr-rail-approach', code=warning or 'J10', stripes=stripes,
                                      inventory_id=row.inventory_id, disused_passive=row.disused_passive,
                                      legend=' '.join(plate), distance_m=int(station), pos=pos, into=travel.tolist()))
    return sign_rows

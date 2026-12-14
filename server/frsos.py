"""French CE2a approach boards for physically placed emergency phones."""
from functools import lru_cache

import numpy as np

import dnp
import exitsigns
import frroadmesh
import roadphones
import signlayout
import signmesh as sm

DISTANCE_M = 200.
SHOULDER_LIMIT_M = 35.
HALO_M = DISTANCE_M + roadphones.ROAD_REACH_M + SHOULDER_LIMIT_M + 8.
WIDTH = 1.10
TAB_HEIGHT = .38
GAP = .055
HEIGHT = WIDTH + TAB_HEIGHT + GAP
BASE = 2.20
PANEL_RADIUS = WIDTH / 2. + .24

# The continuous handset is triangulated as a concave shape before being
# printed flat on the white field.
HANDSET = np.array([
    (-.29, .23), (-.28, .32), (-.23, .36), (-.17, .34), (-.10, .26),
    (-.10, .20), (-.17, .14), (-.14, .06), (-.06, -.04), (.03, -.10),
    (.11, -.12), (.18, -.05), (.25, -.07), (.33, -.15), (.34, -.21),
    (.28, -.28), (.18, -.29), (.07, -.25), (-.05, -.19), (-.17, -.09),
    (-.25, .03), (-.29, .14),
])


def version():
    return ('fr-sos-ce2a-v4', roadphones.signature())


def _advance(phone, paths, ends, left_hand):
    import furniture
    from frtollsites import Crossing, _upstream

    match = exitsigns._nearest(phone['roadpoint'][:2], paths)
    if match is None:
        return None
    _, fid, spec, line, segment, _, point, tangent = match
    if not spec.oneway or not spec.dir:
        return None
    travel = tangent * spec.dir
    # A median or opposite shoulder phone cannot be promised to this lane.
    shoulder = np.array([travel[1], -travel[0]]) * (-1. if left_hand else 1.)
    if dnp.dot(shoulder, phone['normal']) < .65:
        return None
    seed = Crossing(str(phone['id']), point, travel, {}, spec, line, segment, fid)
    for start, arc, path, approach, _ in _upstream(seed, ends, DISTANCE_M + 1.):
        if start + .01 <= DISTANCE_M <= start + arc[-1] - .01:
            # Keep the sign on a compatible paved continuation of the same road.
            if approach.kind != 'paved' or approach.cls not in ('motorway', 'trunk') or approach.link:
                return None
            q, axis = furniture._at(path, np.array([DISTANCE_M - start]))
            return q[0], -axis[0], approach.width
    return None


def _approaches(pavements):
    from frtollsites import _approach_ends

    # The directed graph depends only on this immutable source neighbourhood.
    memo = getattr(pavements, 'plans', {})
    if (result := memo.get('frsos_approaches')) is None:
        paths = {}
        for row in pavements:
            paths.setdefault(row[0], []).append(row)
        result = memo.setdefault('frsos_approaches', (paths, _approach_ends(pavements)))
    return result


def placements(md, frame, box, elev, context, chunks=(), left_hand=False, occupied=()):
    """Use the phone's own road match and its connected approach, then choose one clear shoulder."""
    import euguardrails
    import frsignshoulder
    import revisit
    import signplacement
    from dem import DemUnavailable
    from frtollsites import _mapped_barriers, local_decks

    candidates = roadphones.nearby(frame, box, HALO_M)
    if not candidates:
        return []
    points = np.array([(phone['lon'], phone['lat']) for phone in candidates])
    pavements = context.pavements(frame, points, left_hand)
    if not pavements:
        return []
    phones = roadphones.on_highways(frame, pavements, box, phones=candidates)
    if not phones:
        return []
    chunks = (*chunks, *local_decks(frame, context, points))
    area = np.asarray(box) + SHOULDER_LIMIT_M * np.array([-1., -1., 1., 1.])
    plans = []
    approaches = None
    for phone in sorted(phones, key=lambda row: row['id']):
        if exitsigns._on_deck(phone['point'][:2], chunks, .65):
            continue
        if approaches is None:
            approaches = _approaches(pavements)
        paths, ends = approaches
        station = _advance(phone, paths[phone['road_id']], ends, left_hand)
        if station is None:
            continue
        q, travel, width = station
        if area[0] <= q[0] < area[2] and area[1] <= q[1] < area[3]:
            plans.append((phone, q, travel, width))
    if not plans:
        return []
    ground = signplacement.Context(exitsigns._outlines(pavements))
    barriers = _mapped_barriers(md, frame, [phone['point'] for phone, *_ in plans], search_box=area)
    selected = []
    for phone, q, travel, width in plans:
        right = np.array([travel[1], -travel[0]]) * (-1. if left_hand else 1.)
        for offset in (1.6, 2.4, 3.5, 1.05):
            if width / 2. + offset > SHOULDER_LIMIT_M:
                break
            point = q + right * (width / 2. + offset)
            if (not ground.clear(point, PANEL_RADIUS) or not barriers.clear(point, .20)
                    or exitsigns._on_deck(point, chunks, PANEL_RADIUS)):
                continue
            try:
                support = frsignshoulder.supports(frame, elev, q, point, travel, WIDTH, (0.,),
                                                 clearance=BASE, road_clearance=2.35)
            except DemUnavailable:
                revisit.fault(here=True)
                continue
            if support is None:
                continue
            z, _, bottom = support
            sign = dict(id=phone['id'], centre=(*map(float, point), z), travel=travel,
                        width=WIDTH, height=HEIGHT, bottom=bottom, road_point=q, distance_m=200)
            if (euguardrails.country_at(frame, sign['centre']) != 'FR'
                    or any(signlayout.overlap(sign, other) for other in occupied)
                    or any(signlayout.overlap(sign, other) for other in selected)):
                continue
            selected.append(sign)
            break
    return [sign for sign in selected if signlayout.owns(box, sign)]


@lru_cache(maxsize=1)
def _handset():
    import buildings

    points = HANDSET if buildings._area2(HANDSET) > 0 else HANDSET[::-1]
    return points, buildings.triangulate(points)


def draw(mesh, sign):
    """Blue-framed CE2a field, white M1 distance tab, and grounded metal post."""
    mesh.transform(sign['centre'], sign['travel'])
    base = sign['bottom'] - sign['centre'][2]
    advance = bool(sign['distance_m'])
    centre = base + WIDTH / 2. + (TAB_HEIGHT + GAP if advance else 0.)
    face_y = frroadmesh.BOARD_FACE_Y
    mesh.panel_body(WIDTH, WIDTH, centre, .060, face_y=face_y, close_front=False)
    rings = [frroadmesh._outline(WIDTH - 2 * gap, WIDTH - 2 * gap, centre, max(.006, .060 - gap))
             for gap in (0., .023, .115)]
    for outer, inner, material in zip(rings, rings[1:], (sm.WHITE, sm.BLUE)):
        for index, first in enumerate(outer):
            following = (index + 1) % len(outer)
            polygon = (first, outer[following], inner[following], inner[index])
            mesh.face(material, [(x, face_y, z) for x, z in polygon])
    mesh.face(sm.WHITE, [(x, face_y, z) for x, z in rings[-1]])
    points, triangles = _handset()
    for triangle in triangles:
        mesh.face(sm.print_ink(sm.BLACK), [(x + .018, frroadmesh.LETTERING_Y, centre + .065 + z)
                                          for x, z in points[triangle]])
    frroadmesh.lettering(mesh, 'S.O.S.', centre - .315, .112, .45, x=-.205)
    plate = base + TAB_HEIGHT / 2.
    if advance:
        frroadmesh.board(mesh, WIDTH, TAB_HEIGHT, plate, sm.WHITE, r=.036)
        frroadmesh.lettering(mesh, f"{sign['distance_m']} m", plate, .212, .87, mixed=True)
    top = centre + WIDTH * .34
    mesh.box(sm.METAL, (0., .083, (top - .18) / 2.), (.050, .047, (top + .18) / 2.))
    for z in ((plate, centre) if advance else (centre,)):
        mesh.box(sm.METAL, (0., .047, z), (.29, .035, .034))


def build(md, frame, box, elev, context, chunks, left_hand, origin, occupied=()):
    mesh = sm.Mesh(origin)
    for sign in placements(md, frame, box, elev, context, chunks, left_hand, occupied):
        draw(mesh, sign)
    if not mesh.t:
        return None
    return np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv), sm.MATERIALS, np.asarray(mesh.tm)


def add(frame, roads, box, elev, mesh, delivered, *, ground=None, cover_fn=None, guardrails=(),
        pavement_rings=(), decks=(), occupied=(), obstacles=None):
    """Ground CE2a in the phone's tile. Use a position board if the verified 200 m advance
    would require promising an independently streamed device or crosses a junction.
    """
    from dem import DemUnavailable
    from frlocaldirections import barrier_context
    from geotiles import box_owns
    import euguardrails
    import revisit
    import signplacement

    if not delivered:
        return []
    rails = barrier_context(guardrails)
    pavement = signplacement.pavement([(sp.width/2, line) for _, sp, line, *_ in roads], pavement_rings)
    bridges = signplacement.pavement([(half, line) for line, half in decks])
    paths, ends = _approaches(roads)
    taken = list(occupied)
    records = []
    for phone in delivered:
        if not phone['direction']:
            continue
        travel = phone['travel'] * phone['direction']
        station = _advance(phone, paths[phone['road_id']], ends, False)
        attempts = [(*station, int(DISTANCE_M))] if station else []
        for shift in (-1.5, 1.5):
            attempts.append((phone['roadpoint'][:2] + shift*travel, travel, 2*phone['half'], 0))
        for q, axis, width, distance in attempts:
            right = np.array([axis[1], -axis[0]])
            for offset in (1.6, 2.4, 3.5, 1.05):
                point = q + right*(width/2 + offset)
                if (not box_owns(box, *point) or mesh.excluded(point, WIDTH)
                        or any(dnp.norm(point - other) < 1.25 for other in taken)
                        or not pavement.clear(point, PANEL_RADIUS) or not rails.clear(point, .20)
                        or not bridges.clear(point, PANEL_RADIUS)
                        or (obstacles is not None and not obstacles.clear(point, PANEL_RADIUS))
                        or euguardrails.country_at(frame, point) != 'FR'):
                    continue
                footprint = np.array([point, point-.35*axis, point+.35*axis, q+right*width/2])
                try:
                    z = roadphones.supported(frame, footprint, elev, ground, cover_fn)
                except DemUnavailable:
                    revisit.fault(here=True)
                    continue
                if z is None:
                    continue
                pos = [*map(float, point), z]
                board = sm.Mesh(mesh.origin)
                draw(board, dict(centre=pos, travel=axis, bottom=z+BASE, distance_m=distance))
                if mesh.append_mesh(board):
                    records.append(dict(kind='fr_sos_ce2a', pos=pos, into=axis.tolist(), distance_m=distance,
                                        phone=str(phone['id']), inferred=bool(phone.get('inferred'))))
                    taken.append(point)
                break
            else:
                continue
            break
    return records

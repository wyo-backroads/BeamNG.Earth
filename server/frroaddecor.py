"""Mapped French motorway traffic-camera gantries and variable-message signs."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

import dnp
import exitsigns
import signlayout
import signmesh as sm
import signshards
import throughsigns

DATA = Path(__file__).with_name('data') / 'fr_motorway_decor.json'
GANTRY_GAP_M = 36.
HALO_M = GANTRY_GAP_M + 25.


@lru_cache(maxsize=1)
def version():
    try:
        data = DATA.read_bytes()
    except OSError:
        return None
    return hashlib.sha256(data).hexdigest()[:16]


@lru_cache(maxsize=1)
def index():
    try:
        rows = json.loads(DATA.read_text(encoding='utf-8'))['gantries']
    except (OSError, ValueError, KeyError):
        return {}
    by_tile = defaultdict(list)
    for row in rows:
        lon, lat = row['point']
        by_tile[signshards.tile(lat, lon)].append(row)
    return dict(by_tile)


def records(frame, box):
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.asarray([x0, x1, x0, x1]) + [-HALO_M, HALO_M, -HALO_M, HALO_M],
                                        np.asarray([y0, y0, y1, y1]) + [-HALO_M, -HALO_M, HALO_M, HALO_M], 0.)
    west, east, south, north = min(lon), max(lon), min(lat), max(lat)
    xa, ya = signshards.tile(north, west)
    xb, yb = signshards.tile(south, east)
    by_tile = index()
    return [row for x in range(xa, xb+1) for y in range(ya, yb+1) for row in by_tile.get((x, y), ())
            if west <= row['point'][0] <= east and south <= row['point'][1] <= north]


def competes(gantry, other):
    """Avoid a second span beside an existing support over the same roadway."""
    centre = np.asarray(gantry['centre'][:2])
    travel = np.asarray(gantry['travel'])
    right = np.array([travel[1], -travel[0]])
    delta = np.asarray(other['centre'][:2]) - centre
    if dnp.dot(delta, delta) > dnp.sq(GANTRY_GAP_M + 60.) or not other.get('poles'):
        return False
    forward = np.asarray(other['travel'])
    across = np.array([forward[1], -forward[0]])
    ends = delta + np.asarray(other['poles'])[:, None]*across
    stations = dnp.matmul(ends, travel)
    lanes = dnp.matmul(ends, right)
    gap = GANTRY_GAP_M if abs(dnp.dot(travel, forward)) >= .85 else 12.
    return (stations.min() < gap and stations.max() > -gap and
            lanes.min() < max(gantry['poles'])+.45 and lanes.max() > min(gantry['poles'])-.45)


def plan(frame, row, context, box, elev, chunks=(), left_hand=False):
    """Project onto the same directed OSM way and check both supports and the span."""
    point = row['point']
    q, = exitsigns._xy(frame, [point])
    direction = np.asarray(row['travel'], float)
    ways = tuple(row.get('ways', (row['way'],)))
    pavements = context.pavements(frame, np.asarray([point]), left_hand)
    match = throughsigns._candidate(pavements, q, direction, ways, exact=True)
    if match is None or match[0] > 24.:
        return None
    obj = dict(id=row['id'], through=dict(main_ids=ways, fr_bundled=True))
    panel = dict(width=5.4 if row.get('display') else 3.0, height=1.2)
    result = throughsigns._assembly(frame, obj, pavements, q, direction, box, elev, chunks, None,
                                     branch_panels=[panel], match=match, check_span=True)
    if (result is None or not np.isfinite([*result['bases'], result['bottom']]).all()
            or result['bottom'] - min(result['bases']) > 15.):
        return None
    return dict(result, display=bool(row.get('display')), heads=min(6, int(row.get('heads', 0))),
                road_width=match[4])


def draw(mesh, gantry):
    """A maintenance walkway, attached cameras and an opaque standby display."""
    mesh.transform(gantry['centre'], gantry['travel'])
    left, right = gantry['poles']
    span, middle = right-left, (left+right)/2
    datum = gantry['centre'][2]
    soffit = gantry['bottom'] - datum
    deck = soffit+.44
    for x, ground in zip((left, right), gantry['bases']):
        ground -= datum
        mesh.box(sm.METAL, (x, 0., (ground-.42+deck)/2), (.15, .21, (deck-ground+.42)/2))
        mesh.box(sm.METAL, (x, 0., ground-.03), (.29, .33, .18))
    for y in (-.39, .39):
        mesh.box(sm.METAL, (middle, y, soffit+.15), (span/2+.15, .079, .15))
    mesh.box(sm.METAL, (middle, 0., deck-.07), (span/2+.15, .48, .07))
    for y in (-.44, .44):
        for z in (.54, 1.06):
            mesh.box(sm.METAL, (middle, y, deck+z), (span/2+.13, .022, .022))
        for x in np.linspace(left, right, max(3, int(span/2.55)+1)):
            mesh.box(sm.METAL, (x, y, deck+.53), (.028, .027, .54))
    if gantry['display']:
        width = min(7.2, max(4.4, gantry['road_width']*.35))
        centre_z = deck+.79
        mesh.panel_body(width, 1.34, centre_z, .06, face_y=-.67, back_y=-.35, close_front=False)
        mesh.rect(sm.BLACK, width-.088, 1.252, centre_z, -.665, .032)
        mesh.box(sm.METAL, (0., -.506, deck+.12), (width*.29, .087, .13))
    heads = gantry['heads']
    if heads:
        reach = min(span*.33, gantry['road_width']*.35)
        mounts = (0.,) if heads == 1 else np.linspace(-reach, reach, heads)
        for x in mounts:
            # Cameras on a separate line above the rail remain visible alongside a display.
            high = deck + (1.47 if gantry['display'] else 1.02)
            mesh.box(sm.METAL, (x, -.454, (deck+high)/2), (.033, .044, (high-deck)/2))
            mesh.box(sm.METAL, (x, -.54, high+.042), (.12, .14, .09))
            mesh.box(sm.BLACK, (x, -.681, high+.039), (.073, .012, .053))


def build(frame, context, box, elev, chunks, left_hand, occupied, origin, rows):
    import euguardrails

    mesh = sm.Mesh(origin)
    seen = list(occupied)
    area = (box[0]-HALO_M, box[1]-HALO_M, box[2]+HALO_M, box[3]+HALO_M)
    for row in rows:
        gantry = plan(frame, row, context, area, elev, chunks, left_hand)
        if gantry is None or euguardrails.country_at(frame, gantry['centre']) != 'FR':
            continue
        if any(competes(gantry, other) for other in seen):
            continue
        seen.append(gantry)
        if signlayout.owns(box, gantry):
            draw(mesh, gantry)
    return (np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv), sm.MATERIALS, np.asarray(mesh.tm)) if mesh.t else None

"""Details for French road structures and accessories on the rendered deck."""

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import dmath
import dnp
import exitsigns
import frmotorwaymarkers
import frroadmesh
import geotiles
import inferredsigns
import roadmesh
import roadphones
import signmesh


VERSION = 'fr-bridge-decor-3'
# The photo places the plaque just beyond the eastbound Chamoise portal.
# Approximate longitudinal station on the surveyed exit deck, OSM w990570483.
NANTUA = (46.14140, 5.61376)
NANTUA_WAYS = frozenset({156266182, 990570483})
NANTUA_LINES = ('Viaduc de', 'Nantua', 'Neyrolles', 'Long: 1900m')
NANTUA_WIDTH = 1.66
NANTUA_HEIGHT = 1.47
BRIDGE_ID_DATA = Path(__file__).with_name('data') / 'fr_bridge_ids.json'
BRIDGE_ID_WIDTH = .58
BRIDGE_ID_HEIGHT = .52
PLATE_ROADS = frozenset(('motorway', 'trunk', 'primary', 'secondary'))


@lru_cache(maxsize=1)
def _bridge_id_catalogue():
    try:
        data = BRIDGE_ID_DATA.read_bytes()
        payload = json.loads(data)
        if payload['format'] == 1:
            rows = [row for row in payload['sites'] if row.get('source') and row.get('structure_ref')
                    and row.get('ways') and row.get('side') in (-1, 1) and len(row.get('lines', ())) == 3]
            return hashlib.sha256(data).hexdigest()[:16], rows
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return 'no-bridge-ids', ()


def bridge_id_version():
    return _bridge_id_catalogue()[0]


def highways(parts):
    """Solved, directed carriageway centrelines used for the bridge surface."""
    return [(fid, spec, np.c_[xy, z], float(longitude)) for fid, spec, xy, z, longitude in parts
            if roadphones._highway(spec) and spec.oneway and spec.dir and len(xy) >= 2]


def _project(point, line):
    """Nearest panel or carriageway station and its interpolation weights."""
    near = exitsigns._nearest(point, ((None, None, line, 0.),))
    return near[0], near[4], near[5], near[6], near[7]


def _between(values, i, t):
    return values[i] + t * (values[i + 1] - values[i])


def _parapet(q, travel, level, half_width, parapets, lowered, side):
    """Find the deck's physical kerb at the given lane station."""
    outward = side * np.array([travel[1], -travel[0]])
    expected = q + outward * half_width
    result = []
    for run in parapets:
        if run.get('nose'):
            continue
        line = np.asarray(run['edge'], float)
        if len(line) < 2:
            continue
        distance, i, t, edge, along = _project(expected, line)
        if distance > 2.0 or abs(float(dnp.dot(travel, along))) < .86:
            continue
        normal = _between(np.asarray(run['out'], float), i, t)
        if dnp.dot(normal, outward) < .80 or abs(float(dnp.dot(edge-q, travel))) > 1.2:
            continue
        z = float(_between(np.asarray(run['z'], float), i, t))
        if not np.isfinite(z) or abs(z-level) > 1.35:
            continue
        # Use the same tapered top and the same low-kerb choice as the deck renderer.
        french_rail = run.get('fr_rail') is not None
        cap = roadmesh.BRIDGE_CURB_H if french_rail or run['deck'] in lowered else roadmesh.PARAPET_H
        top = min(cap, float(roadmesh.parapet_heights(edge[None, :], run['ends'])[0]))
        if top < .17:
            continue
        clearance = 0.
        if french_rail:
            from frbridgerails import RAIL_TOP_M

            clearance = RAIL_TOP_M-top
        result.append((distance, np.r_[edge, z+top], normal / dnp.norm(normal), clearance))
    best = min(result, key=lambda row: row[0], default=None)
    return None if best is None else best[1:]


def _station(road, point):
    _, spec, line, _ = road
    distance, i, t, q, axis = _project(point, line)
    return distance, q, axis * spec.dir, float(_between(line[:, 2], i, t))


def _outside(centre, z, width, travel, roads, skip):
    """Check the whole mounted face against neighbouring carriageways at this height."""
    right = np.array([travel[1], -travel[0]])
    for road in roads:
        if road[0] == skip:
            continue
        half = road[1].width / 2
        for offset in (-width/2, 0., width/2):
            distance, _, _, level = _station(road, centre + right*offset)
            if distance < half + .16 and abs(z-level) < 2.5:
                return False
    return True


def phones(frame, box, roads, parapets, lowered):
    """Give each surveyed SOS phone one compatible mounting on its mapped side."""
    if not roads or not parapets:
        return {}
    posts = {}
    for phone in roadphones.nearby(frame, box, pad=0.):
        point = phone['point'][:2]
        if not geotiles.box_owns(box, *point):
            continue
        candidates = []
        for road in roads:
            fid, spec = road[:2]
            distance, q, travel, level = _station(road, point)
            half = spec.width / 2.
            right = np.array([travel[1], -travel[0]])
            across = float(dnp.dot(point - q, right))
            if not (max(1.75, half - 4.5) <= abs(across) <= half + 5.5 and distance < half + 5.6):
                continue
            mount = _parapet(q, travel, level, half, parapets, lowered, 1 if across > 0. else -1)
            if mount is None:
                continue
            edge, normal, _ = mount
            edge[:2] -= normal * .07
            if _outside(edge[:2], edge[2], .30, travel, roads, fid):
                # The orange phone's face is on its local -Y, facing the carriageway.
                yaw = math.degrees(dmath.atan2(-normal[0], normal[1]))
                offset = float(dnp.norm(edge[:2] - point))
                candidates.append((offset, str(fid), ['fr_sos_phone', *map(float, edge), yaw, .88, 1.606, 0.]))
        if candidates:
            posts[phone['id']] = min(candidates, key=lambda row: row[:2])[2]
    return posts


def _marker_support(roads, point, parapets, lowered, guardrails):
    pair = frmotorwaymarkers._median(roads, point)
    if pair is not None:
        xy, travel, _, _, fids = pair
        bracket = frmotorwaymarkers._concrete(xy, travel, guardrails)
        if bracket is not None and abs(float(bracket[2]-xy[2])) <= 1.4:
            if _outside(bracket[:2], bracket[2], frmotorwaymarkers.WIDTH, travel,
                        [r for r in roads if r[0] not in fids], None):
                return bracket, travel, 'deck-median-barrier', .14
    candidates = []
    for road in roads:
        fid, spec = road[:2]
        distance, q, travel, level = _station(road, point[:2])
        half = spec.width / 2.
        if distance > 20. or dnp.dot(point[:2]-q, np.array([-travel[1], travel[0]])) < half - 3.:
            continue
        mount = _parapet(q, travel, level, half, parapets, lowered, -1)
        if mount is None:
            continue
        edge, normal, clearance = mount
        edge[:2] -= normal * .07
        if _outside(edge[:2], edge[2], frmotorwaymarkers.WIDTH, travel, roads, fid):
            candidates.append((float(dnp.norm(edge[:2]-point[:2])), str(fid), edge, travel, clearance))
    if not candidates:
        return None
    _, _, edge, travel, clearance = min(candidates, key=lambda row: row[:2])
    return edge, travel, 'deck-inner-parapet', clearance + .14


def markers(frame, box, roads, parapets, lowered, guardrails, data, french, mesh):
    """Mount sourced PRs on a median barrier or the appropriate split-deck parapet."""
    placed, remaining = [], []
    roads = [row for row in roads if row[1].cls == 'motorway']
    if not roads:
        return placed, data
    for row in data:
        lon, lat, route, pr = row
        at = np.asarray(frame.geodetic_to_enu(lat * 1e-7, lon * 1e-7, 0.))
        mount = (_marker_support(roads, at, parapets, lowered, guardrails)
                 if geotiles.box_owns(box, *at[:2]) and french(*at) else None)
        if mount is None:
            remaining.append(row)
            continue
        bracket, travel, support, bottom = mount
        frroadmesh.motorway_marker(mesh, bracket, travel, route, str(pr), bottom, frmotorwaymarkers.WIDTH)
        placed.append(dict(id=f"pr/{route.replace(' ', '')}/{pr}/{lon},{lat}", kind='motorway-pr',
                           name=f'{route} {pr}', route=route, pr=pr, pos=bracket.tolist(),
                           source='RRN 2026', support=support))
    return placed, remaining


def nantua(frame, box, roads, parapets, lowered, ways, mesh):
    point = np.asarray(frame.geodetic_to_enu(*NANTUA, 0.))[:2]
    if not geotiles.box_owns(box, *point):
        return []
    candidates = []
    for road in roads:
        fid, spec = road[:2]
        if ways.get(fid) not in NANTUA_WAYS:
            continue
        distance, q, travel, level = _station(road, point)
        mount = _parapet(q, travel, level, spec.width / 2, parapets, lowered, 1)
        if distance <= 8. and travel[0] > .6 and mount is not None:
            candidates.append((distance, str(fid), travel, mount))
    if not candidates:
        return []
    _, fid, travel, (edge, normal, _) = min(candidates, key=lambda row: row[:2])
    face = edge + np.r_[normal * .78, 0.]
    if not _outside(face[:2], face[2], NANTUA_WIDTH, travel, roads, fid):
        return []
    mesh.transform(face, travel)
    board_h = .37 + NANTUA_HEIGHT / 2
    frroadmesh.board(mesh, NANTUA_WIDTH, NANTUA_HEIGHT, board_h, signmesh.WINTER_GREY_INK, r=.05)
    for index, label in enumerate(NANTUA_LINES):
        frroadmesh._italic_label(mesh, label, 0., board_h + .51 - .34 * index,
                                 .227, NANTUA_WIDTH - .18, 'white')
    for y in (-.14, .14):
        # Cantilever brackets wrap the top of the rendered kerb and carry the sign beyond the lane edge.
        mesh.box(signmesh.METAL, (-.46, y, -.05), (.52, .055, .047))
    for x in (-.46, .46):
        mesh.box(signmesh.METAL, (x, .056, .51), (.046, .040, .63))
    return [dict(id='viaduc-nantua-chamoise-east', kind='bridge-name', name='Viaduc de Nantua Neyrolles',
                 pos=face.tolist(), route='A 40', length_m=1900, support='deck-parapet',
                 source='User reference photo and OpenStreetMap bridge alignment')]


def _bridge_id_mount(roads, point, row, parapets, lowered, ways):
    candidates = []
    for road in roads:
        fid, spec = road[:2]
        if ways.get(fid) not in row['ways']:
            continue
        distance, station, travel, level = _station(road, point)
        if distance > 4. or dnp.dot(travel, row['travel']) < .92:
            continue
        mount = _parapet(station, travel, level, spec.width / 2, parapets, lowered, row['side'])
        if mount is None:
            continue
        edge, outward, clearance = mount
        face = edge + np.r_[outward * .29, clearance]
        if _outside(face[:2], face[2], BRIDGE_ID_WIDTH, travel, roads, fid):
            candidates.append((distance, str(fid), face, travel))
    return min(candidates, key=lambda item: item[:2], default=None)


def _draw_bridge_id(mesh, face, travel, labels, side):
    mesh.transform(face, travel)
    centre_z = BRIDGE_ID_HEIGHT / 2 + .04
    frroadmesh.board(mesh, BRIDGE_ID_WIDTH, BRIDGE_ID_HEIGHT, centre_z, signmesh.BLUE, r=.028)
    for label, offset, cap in zip(labels, (.147, .014, -.130), (.088, .096, .084)):
        frroadmesh.lettering(mesh, label, centre_z + offset, cap, BRIDGE_ID_WIDTH - .09, white=True)
    # A short outer-side arm keeps the face clear of the road and bolts to the rendered rail or kerb.
    mesh.box(signmesh.METAL, (-.15 * side, .045, -.033), (.17, .035, .029))
    mesh.box(signmesh.METAL, (0., .043, .15), (.026, .026, .18))


def plate_source(feats, i, way):
    """Public bridge labels only. A road reference is not a structure number."""
    from frrouteinfo import _value
    from genground import _tags

    tags = _tags(feats, i)
    access = (tags.get('motor_vehicle') or tags.get('vehicle') or tags.get('access')
              or _value(feats, i, 'osm_access'))
    if access in ('private', 'no', 'employees', 'customers', 'permit'):
        return None
    refs = tags.get('ref') or _value(feats, i, 'osm_ref') or _value(feats, i, 'ref')
    ref = next((value.strip() for value in refs.split(';')
                if frroadmesh.ROUNDABOUT_ROUTE_REF.fullmatch(value.strip())), '')
    name = _value(feats, i, 'osm_bridge_name') or tags.get('bridge:name') or ''
    road_name = tags.get('name') or _value(feats, i, 'name')
    if not name and road_name.casefold().startswith(('pont ', 'viaduc ')):
        name = road_name
    return way, ref, signmesh.clean(name)


def inferred_plates(frame, box, parts, parapets, lowered, mapped, occupied, mesh):
    """Mount neutral identification plates where the mapped bridge has a usable edge."""
    from furniture import _arclen, _at

    network = [(fid, spec, np.c_[xy, z], lon) for fid, spec, xy, z, lon in parts
               if spec.kind in ('paved', 'cobble') and len(xy) >= 2 and np.isfinite(z).all()]
    reviewed = [(np.asarray(frame.geodetic_to_enu(row['point'][1], row['point'][0], 0.))[:2],
                 row['travel'], set(row['ways'])) for row in _bridge_id_catalogue()[1]
                if not row.get('inferred')]
    reviewed.append((np.asarray(frame.geodetic_to_enu(*NANTUA, 0.))[:2], (1., 0.), NANTUA_WAYS))
    placed, seen, positions = [], set(), list(occupied)
    for fid, spec, line, _ in sorted(network, key=lambda road: str(road[0])):
        info = mapped.get(fid)
        if info is None or spec.link or spec.cls not in PLATE_ROADS or spec.width < 6.:
            continue
        way, ref, name = info
        length = float(_arclen(line)[-1])
        if length < (15. if spec.cls in ('motorway', 'trunk') else 28.):
            continue
        for sense in (spec.dir,) if spec.oneway else (1, -1):
            if not sense:
                continue
            directed = line[::sense]
            (point,), (travel,) = _at(directed, np.array([min(16., .33*length)]))
            if not geotiles.box_owns(box, *point[:2]):
                continue
            if any(way in ids and dnp.dot(travel, heading) > .72 and _project(anchor, line)[0] <= 4.
                   for anchor, heading, ids in reviewed):
                continue
            mount = _parapet(point[:2], travel, point[2], spec.width/2, parapets, lowered, 1)
            if mount is None:
                continue
            edge, outward, clearance = mount
            face = edge + np.r_[outward * .29, clearance]
            if (not _outside(face[:2], face[2], BRIDGE_ID_WIDTH, travel, network, fid)
                    or any(dnp.norm(face[:2]-pos[:2]) < 2. for pos in positions)):
                continue
            lat, lon, _ = frame.enu_to_geodetic(*point[:2], 0.)
            ident = f'bridge-plate/{way or fid}/{lat:.5f},{lon:.5f}'
            if ident in seen:
                continue
            seen.add(ident)
            positions.append(face)
            label = name or ref
            lines = ('PONT', label, '') if label else ('', 'PONT', '')
            _draw_bridge_id(mesh, face, travel, lines, 1)
            placed.append(dict(id=ident, kind='bridge-id', name=' '.join(s for s in lines if s),
                               pos=face.tolist(), into=travel.tolist(), route=ref,
                               support='deck-parapet', inferred=True, source='Mapped bridge geometry'))
    return placed


def bridge_ids(frame, box, roads, parapets, lowered, ways, mesh):
    """Mount sourced structure numbers on corresponding solved carriageway edges."""
    candidates = inferredsigns.prioritized(
        frame, _bridge_id_catalogue()[1], distance=22., lateral=6.,
        family=lambda row: (row['route'], row['structure_ref']))
    result = []
    for row in candidates:
        lon, lat = row['point']
        point = np.asarray(frame.geodetic_to_enu(lat, lon, 0.))[:2]
        if not geotiles.box_owns(box, *point):
            continue
        mount = _bridge_id_mount(roads, point, row, parapets, lowered, ways)
        if mount is None:
            continue
        _, _, face, travel = mount
        _draw_bridge_id(mesh, face, travel, row['lines'], row['side'])
        result.append(dict(id=row['id'], kind='bridge-id', name=' '.join(row['lines']),
                           structure_ref=row['structure_ref'], pos=face.tolist(), into=travel.tolist(),
                           route=row['route'], support='deck-parapet', source=row['source']))
    return result

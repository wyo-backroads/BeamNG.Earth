"""French bend warnings, J4 chevrons and mapped ramp controls."""
from concurrent.futures import CancelledError
import json
import re

import numpy as np

import dnp
import euguardrails
import exitsigns
import frhighwaysigns
import frregulatory
import frroadmesh
import frsignshoulder
import frwarningsmesh
import frmotorway_layout
import furniture
import islands
import mapcells
import mapgeom
import signlayout
import signmesh as sm
import signroads
from frscenery_signs import _paint


MARGIN = 145.
CURVE_WIDTH = 1.15
CURVE_HEIGHT = .8660254037844386*CURVE_WIDTH
MAINS = ('trunk', 'primary', 'secondary')
LINKS = ('motorway', *MAINS)
CONTROLS = {'B2A': 'no_left', 'B2B': 'no_right', 'AB3A': 'yield', 'AB4': 'stop'}
# These mapped rings are still roundabouts when a render snapshot drops their
# junction tag or divides their loop into separate ground and bridge pieces.
REVIEWED_RINGS = frozenset((724298547, 1499100486, 866760295, 720559650, 39297642, 42331722))
# OSM from/via/to restrictions or a direction-tagged give_way on the ramp.
# Live pavement must contain the named ways at their mapped junction.
REVIEWED = (
    ('r10837299', 'no_left', (2.5353938, 50.4635431), 1240770788, 751114534, (2.5368038, 50.4623073)),
    ('r11960453', 'no_left', (2.5399526, 50.4586350), 1240770808, 790447234, (2.5392190, 50.4593144)),
    ('r6179919', 'no_left', (2.1792152, 48.7287446), 423114712, 22763028, (2.1785848, 48.7288800)),
    ('n7996584632', 'yield', (2.1659517, 48.7293426), 686318836, 606996749, (2.1667638, 48.7284330)),
    ('n7773532723', 'yield', (2.1645879, 48.7294479), 741703401, 720559664, (2.1629490, 48.7298151)),
)


def _within(point, box, pad=0.):
    x, y = point[:2]
    return box[0]-pad <= x < box[2]+pad and box[1]-pad <= y < box[3]+pad


def _bends(path, speed):
    """Sustained heading changes over 54 metres of rendered road."""
    length = float(dnp.norm(np.diff(path, axis=0), axis=1).sum())
    if length < 64.:
        return ()
    centres = np.arange(27., length-27.+1.e-6, 8.)
    before, _ = furniture._at(path, centres-27.)
    centre, _ = furniture._at(path, centres)
    after, _ = furniture._at(path, centres+27.)
    a, b = centre-before, after-centre
    signed = dnp.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1))
    import fast
    result = []
    for peak, start, end, count in fast._ef.curve_runs(signed.tolist(), speed):
        station = float(centres[peak])
        if count == 2 or (count and centres[end]-centres[start] < 48.):
            markers = (station-7., station+15.)
        elif count:
            # The heading-change filter already spans 27 m on either side.
            # Keep all but the leading post within the sustained arc.
            markers = tuple(np.linspace(centres[start]-5., centres[end]+3., count))
        else:
            markers = ()
        result.append((station, -1 if signed[peak] > 0. else 1, markers))
    return result


def _chevron_size(spec, width):
    # IISR 1 art. 9-2 D, square J4 monochevrons. No repeated multi-board.
    if spec.oneway:
        return 1. if spec.cls == 'motorway' or spec.link else .8
    return .6 if width >= 5.2 else .4


def _travel_paths(row):
    ident, spec, line, _ = row
    if spec.kind != 'paved' or (spec.oneway and spec.dir not in (-1, 1)):
        return ()
    if spec.link:
        if spec.cls not in LINKS or not spec.oneway:
            return ()
    elif spec.cls not in MAINS or spec.sides or (spec.kmh or 0.) < 60.:
        return ()
    directions = (spec.dir,) if spec.oneway else (1, -1)
    return ((ident, direction, line[::direction, :2]) for direction in directions)


def _support(frame, elev, chunks, outlines, row, q, travel, occupied, *, ident, kind, side, width, height,
             face=None, offset_side=1):
    near = exitsigns._nearest(q, [row])
    if near is None or near[0] > 4. or exitsigns._on_deck(q, chunks, 2.25):
        return None
    right = np.array([travel[1], -travel[0]])
    edge = frmotorway_layout.lane_edge(near, row[3], right)
    for verge in (1.35, 2.2, .95, 3.2, 4.7):
        centre = near[6]+right*offset_side*(edge+width/2+verge)
        if (not exitsigns._clear(centre, width/2+.55, outlines)
                or exitsigns._on_deck(centre, chunks, width/2+.6)):
            continue
        support = frsignshoulder.supports(frame, elev, near[6], centre, travel, width, (0.,),
                                         clearance=1. if kind == 'j4' else 1.49,
                                         road_clearance=1. if kind == 'j4' else 2.0)
        if support is None or euguardrails.country_at(frame, (*centre, support[0])) != 'FR':
            continue
        z, _, bottom = support
        sign = dict(id=ident, kind=kind, side=side, centre=(*centre, z), road_point=near[6],
                    travel=travel if face is None else face, width=width, height=height, bottom=bottom)
        if not any(signlayout.overlap(sign, other, clearance=1.) for other in occupied):
            return sign
    return None


def _shared(row, path, station, side, regulatory, occupied):
    apex, _, _ = exitsigns._station(path, station)
    for speed in regulatory:
        if speed['kind'] != 'exit_speed' or speed['id'] != row[0] or station > 135.:
            continue
        dist = dnp.norm(apex-speed['road_point'])
        if not (20. <= dist <= 175. and dnp.dot(path[1]-path[0], speed['travel']) > 0.):
            continue
        sign = dict(speed, kind='bend', side=side, shared=True, width=CURVE_WIDTH, height=CURVE_HEIGHT,
                    bottom=speed['bottom']+speed['height']+.12)
        if not any(signlayout.overlap(sign, o, clearance=1.) for o in occupied if o is not speed):
            return sign
    return None


def _bend_signs(frame, elev, chunks, pavement, rings, box, occupied, regulatory):
    outlines = exitsigns._outlines(pavement)
    low, high = np.asarray(box[:2])-MARGIN, np.asarray(box[2:])+MARGIN
    rows = np.flatnonzero(np.all(outlines.lo <= high, axis=1) & np.all(outlines.hi >= low, axis=1))
    geometry = getattr(pavement, 'plans', {})
    plans = []
    for i in rows:
        row = pavement[i]
        if row[0] in rings:
            continue
        for ident, sense, path in _travel_paths(row):
            key = ('fr-interchange-bend', i, sense)
            bends = geometry.get(key)
            if bends is None:
                bends = geometry[key] = _bends(path, row[1].kmh or (60. if row[1].link else 80.))
            for station, side, markers in bends:
                apex, tangent, _ = exitsigns._station(path, station)
                if not markers and not _within(apex, box, MARGIN):
                    continue
                key = (ident, sense, round(station))
                blockers = (*occupied, *plans)
                if _within(apex, box, MARGIN) and not any(p['kind'] == 'bend' and dnp.norm(apex-p['road_point']) < 85.
                           and dnp.dot(tangent, p['travel']) > .85 for p in plans):
                    warning = _shared(row, path, station, side, regulatory, blockers)
                    leads = (65., 49., 34., 21.) if row[1].link else (115., 90., 65., 43.)
                    for lead in leads:
                        if warning is not None:
                            break
                        if station-lead >= 6.:
                            q, travel, _ = exitsigns._station(path, station-lead)
                            warning = _support(frame, elev, chunks, outlines, row, q, travel, blockers,
                                               ident=key, kind='bend', side=side, width=CURVE_WIDTH, height=CURVE_HEIGHT)
                    if warning is not None:
                        plans.append(warning)
                if not markers:
                    continue
                size = _chevron_size(row[1], row[3])
                lookback = np.clip((row[1].kmh or 60.)/3.6*1.65, 18., 35.)
                for repeat, station_m in enumerate(markers):
                    for delta in (0., 3., -3., 6.):
                        at = station_m + delta
                        q, unit, length = exitsigns._station(path, at)
                        if not (4. <= at <= length-5. and _within(q, box, 25.)):
                            continue
                        eye, forward, _ = exitsigns._station(path, max(0., at-lookback))
                        ray = q-eye
                        face = ray / max(dnp.norm(ray), 1.e-6)
                        if dnp.dot(forward, face) < .65:
                            continue
                        if any(p['kind'] == 'j4' and dnp.norm(q-p['road_point']) < 12.
                               and dnp.dot(face, p['travel']) > .6 for p in plans):
                            continue
                        marker = _support(frame, elev, chunks, outlines, row, q, unit, (*occupied, *plans),
                                          ident=(*key, repeat), kind='j4', side=side, width=size, height=size,
                                          face=face, offset_side=-side)
                        if marker is not None:
                            plans.append(marker)
                            break
    return plans


def _mapped_controls(md, frame, box, ramps):
    """Read infrastructure only in the local cells of a possible control."""
    if md is None or not hasattr(md, 'cell') or not ramps:
        return ()
    ns = np.asarray(box)+np.array([-MARGIN, -MARGIN, MARGIN, MARGIN])
    lat, lon, _ = frame.enu_to_geodetic(ns[::2], ns[1::2], 0.)
    cells = mapcells.cells_for_bbox(float(lat.min()), float(lon.min()), float(lat.max()), float(lon.max()), max_cells=9)
    seen, out = set(), []
    for key in cells:
        try:
            feats = md.cell(key, layers=('infrastructure',), kind='demand').layers.get('infrastructure')
        except CancelledError:
            raise
        except Exception:
            import revisit

            revisit.fault(here=True)
            continue
        if feats is None or not len(feats) or 'class' not in feats.attrs:
            continue
        classes, tags = feats.attrs['class'], feats.attrs.get('tags')
        source = feats.attrs.get('src_record')
        eligible = np.flatnonzero((feats.kind == mapgeom.POINT)
                                  & np.isin(classes, ('road_sign', 'traffic_sign', 'give_way', 'stop')))
        for i in eligible:
            ident = str(feats.ids[i])
            origin = str(source[i]).split('@', 1)[0] if source is not None else ''
            if re.fullmatch(r'n\d+', origin):
                ident = origin
            elif ident.isdecimal():
                ident = 'n'+ident
            if ident in seen:
                continue
            seen.add(ident)
            try:
                values = json.loads(str(tags[i])) if tags is not None else {}
            except (TypeError, ValueError):
                continue
            if not isinstance(values, dict):
                continue
            raw = str(values.get('traffic_sign', '')).upper()
            codes = [v.strip().removeprefix('FR:') for v in re.split(r'[;,]', raw)]
            kind = classes[i] if classes[i] == 'stop' else ('yield' if classes[i] == 'give_way' else
                   next((CONTROLS[c] for c in codes if c in CONTROLS), None))
            if kind:
                point = exitsigns._xy(frame, feats.parts(i)[0][0])[0]
                if _within(point, box, MARGIN):
                    out.append((ident, kind, point, str(values.get('direction', '')).lower()))
    return out


def _match_control(pavements, point, way=None, want_link=False, far=8.):
    rows = [pavements[i] for i in exitsigns._near_rows(pavements, point, far)
            if (way is None or exitsigns._way_id(pavements[i][0]) == way)
            and (not want_link or pavements[i][1].link) and pavements[i][1].cls in LINKS]
    matches = [(near[0], row[0], row, near) for row in rows
               if (near := exitsigns._nearest(point, [row])) is not None and near[0] < far]
    matches.sort(key=lambda match: match[:2])
    if not matches or (way is None and len(matches) > 1 and matches[1][0]-matches[0][0] < 1.3):
        return None
    return matches[0][2:]


def _merge_target(pavements, row, rings, ids, connectors, target):
    spec, line = row[1:3]
    end = line[-1 if spec.dir > 0 else 0, :2]
    choices = [pavements[i] for i in exitsigns._near_rows(pavements, end, 5.)
               if pavements[i][0] != row[0] and not pavements[i][1].link
               and exitsigns._nearest(end, [pavements[i]])[0] < 3.7]
    if any(r[0] in rings for r in choices):
        return False
    if connectors is None or row[0] not in ids:
        return False
    known = {str(connectors.value[j]) for j in connectors.rows(ids[row[0]])
             if abs(connectors.start[j]-(1. if spec.dir > 0 else 0.)) < .005}
    for r in choices:
        if r[0] in ids and r[1].cls in LINKS and (target is None or exitsigns._way_id(r[0]) == target):
            if any(str(connectors.value[j]) in known for j in connectors.rows(ids[r[0]])):
                return True
    return False


def _control_signs(md, frame, elev, chunks, feats, pavement, rings, box, occupied):
    outlines = exitsigns._outlines(pavement)
    ramps = any(row[1].link and row[1].cls in LINKS and row[1].dir in (-1, 1)
                and _within(row[2][-1 if row[1].dir > 0 else 0, :2], box, MARGIN)
                for row in pavement)
    nodes = _mapped_controls(md, frame, box, ramps)
    plans, sources = [], []
    for ident, kind, point, way, target, preceding in REVIEWED:
        q, before = exitsigns._xy(frame, [point, preceding])
        if _within(q, box, MARGIN):
            sources.append((ident, kind, q, way, target, q-before, ''))
    sources.extend((ident, kind, q, None, None, None, direction) for ident, kind, q, direction in nodes if kind != 'stop')
    if not sources:
        return plans
    ids = {signroads.feature_id(feats, i): i for i in range(len(feats))}
    connectors = feats.rules.get('connectors')
    seen = set()
    for ident, kind, point, way, target, expected, direction in sources:
        if (ident, kind) in seen or direction not in ('', 'forward', 'backward'):
            continue
        match = _match_control(pavement, point, way, kind == 'yield')
        if match is None:
            continue
        row, near = match
        spec, line = row[1], row[2][:, :2]
        if direction in ('forward', 'backward'):
            sign_dir = 1 if direction == 'forward' else -1
            if spec.oneway and spec.dir != sign_dir:
                continue
        elif spec.oneway and spec.dir in (-1, 1):
            sign_dir = spec.dir
        elif expected is not None and not spec.oneway:
            sign_dir = 1 if dnp.dot(expected, near[7]) > 0. else -1
        else:
            continue
        travel = near[7]*sign_dir
        if expected is not None and dnp.dot(travel, expected) <= .15*dnp.norm(expected):
            continue
        if any(o.get('kind') == kind and dnp.norm(np.asarray(o['centre'][:2])-point) < 25.
               and dnp.dot(o['travel'], travel) > .85 for o in (*plans, *occupied)):
            continue
        if any(o['kind'] == kind and o['road_source'] == row[0] and o['source_dir'] == sign_dir
               and dnp.norm(o['control_point']-point) < 15. for o in plans):
            continue
        if kind == 'yield':
            if not spec.link or not spec.oneway or not _merge_target(pavement, row, rings, ids, connectors, target):
                continue
            end = line[-1 if sign_dir > 0 else 0]
            if not 1. <= dnp.norm(end-point) <= 42.:
                continue
            if any(k == 'stop' and dnp.norm(q-point) < 16. for _, k, q, _ in nodes):
                continue
            if any(o.get('kind') in ('give_way', 'prio.give_way') and
                   dnp.norm(np.asarray(o['centre'][:2])-point) < 24. for o in occupied):
                continue
        elif target is not None and _match_control(pavement, point, target, far=6.) is None:
            continue
        path = line[::sign_dir]
        at = exitsigns._nearest(point, [('', None, path, 0.)])
        lengths = dnp.norm(np.diff(path[:at[4]+2], axis=0), axis=1)
        station = float(lengths[:-1].sum()+lengths[-1]*at[5])
        shift = 0. if kind == 'yield' or way is None else 15.
        if station < shift+1.:
            continue
        q, travel, _ = exitsigns._station(path, station-shift)
        width, height = ((CURVE_WIDTH, frwarningsmesh.yield_height(CURVE_WIDTH, plaque=True))
                         if kind == 'yield' else (frregulatory.DIAMETER, frregulatory.DIAMETER))
        sign = _support(frame, elev, chunks, outlines, row, q, travel, (*plans, *occupied),
                        ident=ident, kind=kind, side=-1 if kind == 'no_left' else 1, width=width, height=height)
        if sign is not None:
            sign.update(road_source=row[0], source_dir=sign_dir, control_point=point)
            plans.append(sign)
            seen.add((ident, kind))
    return plans


def placements(md, frame, context, features, box, elev, chunks=(), left_hand=False, occupied=(), regulatory=()):
    if left_hand or features is None or not len(features):
        return []
    classes = features.attrs.get('class')
    if classes is None or not np.isin(classes, LINKS).any():
        return []
    bounds = features.boxes(frame)
    low, high = np.asarray(box[:2])-MARGIN, np.asarray(box[2:])+MARGIN
    nearby = np.all(bounds[:, :2] <= high, axis=1) & np.all(bounds[:, 2:] >= low, axis=1)
    sub = features.rules.get('subclass')
    links = sub is not None and np.any((sub.value == 'link') & nearby[sub.feature])
    if not links and not np.any(nearby & np.isin(classes, MAINS)):
        return []
    lat, lon, _ = frame.enu_to_geodetic(np.asarray(box[::2]), np.asarray(box[1::2]), 0.)
    pavement = context.pavements(frame, np.c_[lon, lat], False)
    if not pavement:
        return []
    memo = getattr(pavement, 'plans', {})
    ring_key = ('fr-interchange-rings',)
    if ring_key not in memo:
        memo[ring_key] = frozenset(islands.ring_fids(pavement))
    rings = set(memo[ring_key])
    junction = features.attrs.get('osm_junction')
    if junction is not None:
        rings.update(signroads.feature_id(features, i) for i in np.flatnonzero(np.isin(junction, ('roundabout', 'circular'))))
    rings.update(row[0] for row in pavement if exitsigns._way_id(row[0]) in REVIEWED_RINGS)
    bends = _bend_signs(frame, elev, chunks, pavement, rings, box, occupied, regulatory)
    controls = _control_signs(md, frame, elev, chunks, features, pavement, rings, box, (*occupied, *bends))
    return [sign for sign in (*bends, *controls) if signlayout.owns(box, sign)]


def _no_turn(mesh, z, side):
    frregulatory._disc(mesh, z)
    branch = [(-.130, -.240), (-.050, -.240), (-.050, -.032), (-.024, .032),
              (.109, .080), (.102, .007), (.232, .133), (.076, .185), (.094, .126),
              (-.040, .102), (-.102, .053), (-.129, -.019)]
    _paint(mesh, sm.print_ink(sm.BLACK), [(side*x, z+h) for x, h in branch])
    _paint(mesh, sm.print_ink(sm.RED), [(-.313, z+.206), (-.260, z+.263), (.301, z-.212), (.243, z-.269)],
           y=frroadmesh.LETTERING_Y-sm.PRINT_GAP_M)


def mesh(placed, origin):
    mesh = sm.Mesh(origin)
    mesh.materials = frhighwaysigns.MATERIALS
    for sign in placed:
        centre, travel = sign['centre'], sign['travel']
        mesh.transform(centre, travel)
        start = sign['bottom']-centre[2]
        z, kind = start+sign['height']/2, sign['kind']
        if kind == 'j4':
            size = sign['width']
            frroadmesh.board(mesh, size, size, z, frhighwaysigns.BLUE, edge=sm.WHITE)
            _paint(mesh, sm.print_ink(sm.WHITE), [(sign['side']*x*size/.65, z+h*size/.59) for x, h in
                   ((-.227, -.183), (-.060, -.183), (.214, 0.), (-.060, .183), (-.227, .183), (.045, 0.))])
        elif kind == 'bend':
            code = 'A1A' if sign['side'] > 0 else 'A1B'
            frwarningsmesh.draw(mesh, code, size=sign['width'], centre_z=z)
        elif kind == 'yield':
            z = start + sign['height'] - frwarningsmesh.yield_height(sign['width']) / 2.
            frwarningsmesh.draw_yield(mesh, sign['width'], z, plaque=True)
        else:
            _no_turn(mesh, z, sign['side'])
        low = start-.18 if sign.get('shared') else -.22
        post_z = z+.045 if sign.get('shared') else z+.15
        x = sign.get('post_offset', 0.)
        mesh.box(sm.METAL, (x, .067, (low+post_z)/2), (.042, .044, (post_z-low)/2))
        mesh.box(sm.METAL, (x/2, .048, z), (max(.12, abs(x)/2+.04), .033, .036))
    if not mesh.t:
        return None
    return np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv), mesh.materials, np.asarray(mesh.tm)

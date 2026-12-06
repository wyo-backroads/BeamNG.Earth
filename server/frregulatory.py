"""French exit-arrow speed panels and scenery-only 3.5 t bridge restrictions."""
import math

import numpy as np

import dmath
import dnp
import exitsigns
import frroadmesh
import frsignshoulder
import signlayout
import signmesh as sm


DIAMETER = .96
TAB_H = .33
TAB_GAP = .045
WIDTH = 1.10
HEIGHT = DIAMETER + TAB_H + TAB_GAP
URBAN_RAPPEL_WIDTH = .84
URBAN_RAPPEL_HEIGHT = 1.06
ENTRY_MARGIN = 170.
MAX_RAMP_BRIDGE_M = 450.
MOTORWAYS = 'motorway', 'trunk'
EXPRESSWAYS = 'primary', 'secondary'
BRIDGE_CLASSES = (*MOTORWAYS, *EXPRESSWAYS, 'tertiary', 'unclassified', 'residential', 'service')


def _within(q, box):
    return box[0] <= q[0] < box[2] and box[1] <= q[1] < box[3]


def _points(frame, points):
    a, b, _ = frame.geodetic_to_enu(points[:, 1], points[:, 0], 0.)
    return np.column_stack((a, b))


def _ramp_entries(feats, frame, box, context, left_hand, decks):
    """Find actual motorway-link starts, including links without a destination sign tag."""
    import signroads

    if feats is None or not len(feats):
        return ()
    linked = feats.rules.get('subclass')
    if linked is None:
        return ()
    specs = signroads.cell_specs(feats, getattr(context, 'urban', None), getattr(context, 'widths', None), left_hand)
    decks_by_id = {ident: spec for ident, spec, _ in decks}
    out = []
    for i in np.unique(linked.feature[linked.value == 'link']):
        ident = signroads.feature_id(feats, i)
        spec = specs[i] or decks_by_id.get(ident)
        if (spec is None or spec.cls not in (*MOTORWAYS, *EXPRESSWAYS) or spec.kind != 'paved'
                or not spec.oneway or not spec.dir):
            continue
        for part in feats.parts(i):
            for ring in part:
                if len(ring) < 2:
                    continue
                route = np.asarray(ring, float)[::spec.dir]
                q, = _points(frame, route[:1])
                if not _within(q, box):
                    continue
                path = _points(frame, route)
                if dnp.norm(np.diff(path, axis=0), axis=1).sum() < 12.:
                    continue
                out.append((ident, path, _ramp_speed(feats, i, spec, path)))
    return out


def _ramp_speed(feats, i, spec, path):
    import navgraph
    import speedsigns

    limits = feats.rules.get('max_speed_kmh')
    at = .025 if spec.dir > 0 else .975
    if limits is not None and any(limits.start[r] <= at <= limits.end[r] for r in limits.rows(i)):
        mph = navgraph.road_mph(feats, i, spec, False, at=at, country='FR')
        return int(speedsigns.posted(mph, mph=False))
    tagged = feats.attrs.get('osm_maxspeed', feats.attrs.get('maxspeed'))
    if tagged is not None:
        try:
            exact = float(tagged[i])
        except (TypeError, ValueError):
            exact = 0.
        if math.isfinite(exact) and exact > 0.:
            return int(round(exact))
    # An unsigned ramp gets a scenery estimate from the first bend and available lanes.
    tangent = exitsigns._station(path, 0.)[1]
    _, after, metres = exitsigns._station(path, 65.)
    facing = dnp.dot(tangent, after)
    if facing < .77 or metres < 36.:
        return 50
    return 90 if facing >= .96 and metres >= 100. and spec.lanes and spec.lanes >= 2 else 70


def _bridge_entries(chunks):
    out = []
    for chunk in chunks:
        spec = chunk.get('bridge_road')
        if spec is None or spec.cls not in BRIDGE_CLASSES or spec.kind != 'paved':
            continue
        path = np.asarray(chunk['n'], float)[:, :2]
        if len(path) < 2 or dnp.norm(np.diff(path, axis=0), axis=1).sum() < 4.:
            continue
        directions = (spec.dir or 1,) if spec.oneway else (1, -1)
        for direction in directions:
            line = path[::direction]
            out.append((chunk['bridge_id'], spec, line))
    return out


def _incoming(pavements, point, direction, bridge=None):
    import furniture
    import frmotorway_layout

    choices = []
    for i in exitsigns._near_rows(pavements, point, 7.):
        row = pavements[i]
        fid, spec, line, width = row
        if spec.kind != 'paved' or (bridge is None and (spec.link or not spec.oneway
                                                       or spec.cls not in (*MOTORWAYS, *EXPRESSWAYS))):
            continue
        if bridge is not None and (spec.cls != bridge[1].cls or spec.link != bridge[1].link):
            continue
        near = exitsigns._nearest(point, [row])
        if near is None or near[0] > (5. if bridge is None else 7.):
            continue
        if bridge is not None and fid != bridge[0] and dnp.norm(line[[0, -1], :2]-point, axis=1).min() > 5.:
            continue
        travel = near[7] * (spec.dir or 1) if spec.oneway else exitsigns._travel(near, direction)
        if dnp.dot(travel, direction) < (.52 if bridge is None else .76):
            continue
        if bridge is None and spec.cls in EXPRESSWAYS and not frmotorway_layout.divided_expressway(
                pavements, (near[0], fid, near, travel, width)):
            continue
        arc = furniture._arclen(line)
        k, t = near[4:6]
        station = arc[k] + t*(arc[k+1]-arc[k])
        sign_dir = 1 if dnp.dot(near[7], travel) > 0. else -1
        upstream = station if sign_dir > 0 else arc[-1]-station
        if upstream < 10.:
            continue
        key = (bridge is not None and fid != bridge[0], near[0], -dnp.dot(travel, direction), str(fid))
        choices.append((key, row, near, travel, arc, station, sign_dir))
    return min(choices, key=lambda row: row[0], default=None)


def _mount(frame, elev, incoming, area, chunk_list, outlines, occupied, *, kind, ident, leads, side=1, kmh=0):
    import euguardrails
    import furniture
    import frmotorway_layout

    _, row, near, travel, arc, station, along = incoming
    for lead in leads:
        s = station-along*lead
        if not 0. <= s <= arc[-1]:
            continue
        points, tangents = furniture._at(row[2][:, :2], np.array([s]))
        q, direction = points[0], tangents[0]*along
        if dnp.dot(travel, direction) < .77 or exitsigns._on_deck(q, chunk_list, 2.):
            continue
        across = np.array([direction[1], -direction[0]])
        edge = frmotorway_layout.lane_edge(near, row[3], across)
        mount_sides = (-1, 1) if kind.startswith('exit_') and side < 0 else (1,)
        for mount_side in mount_sides:
            for verge in (1.8, 1.15, 2.8, 4.2, 5.5):
                centre = q+across*mount_side*(edge+WIDTH/2+verge)
                if (not _within(centre, area) or not exitsigns._clear(centre, WIDTH/2+.48, outlines)
                        or exitsigns._on_deck(centre, chunk_list, WIDTH/2+.60)):
                    continue
                hold = frsignshoulder.supports(frame, elev, q, centre, direction, WIDTH, (0.,),
                                              clearance=1.65, road_clearance=2.30)
                if hold is None or euguardrails.country_at(frame, centre) != 'FR':
                    continue
                ground, _, bottom = hold
                sign = dict(id=ident, kind=kind, centre=(*centre, ground), travel=direction, road_point=q,
                            bottom=bottom, width=WIDTH, height=HEIGHT, side=side, kmh=kmh)
                if not any(signlayout.overlap(sign, other, clearance=2.) for other in occupied):
                    return sign
    return None


def _ramp_deck(ident, ramp, decks, pavements):
    """A deck is on the exit alignment or on its unambiguous continuation."""
    import furniture

    candidates = [deck for deck in decks if deck[1].link and dnp.norm(deck[2][0]-ramp[0]) <= MAX_RAMP_BRIDGE_M]
    if not candidates:
        return False
    seen = {ident}
    remaining = MAX_RAMP_BRIDGE_M
    for _ in range(4):
        arc = furniture._arclen(ramp)
        for fid, _, path in candidates:
            near = exitsigns._nearest(path[0], [(ident, None, ramp, 0.)])
            k, t = near[4:6]
            at = arc[k]+t*(arc[k+1]-arc[k])
            aligned = dnp.dot(near[7], exitsigns._station(path, 0.)[1]) > .80
            if near[0] <= 4. and at <= remaining and aligned and (fid == ident or arc[-1]-at <= 5.):
                return True
        remaining -= arc[-1]
        if remaining <= 0.:
            break
        end, travel, _ = exitsigns._station(ramp, arc[-1])
        next_rows = []
        for i in exitsigns._near_rows(pavements, end, 4.):
            fid, spec, xy, _ = pavements[i]
            if fid in seen or not spec.link or not spec.oneway or not spec.dir:
                continue
            path = xy[::spec.dir, :2]
            if dnp.norm(path[0]-end) <= 4. and dnp.dot(travel, exitsigns._station(path, 0.)[1]) > .80:
                next_rows.append((fid, path))
        if len(next_rows) != 1:
            break
        ident, ramp = next_rows[0]
        seen.add(ident)
    return False


def placements(frame, context, features, box, elev, chunks=(), left_hand=False, occupied=()):
    """Plan once per static sign tile using the local rendered road network."""
    area = np.asarray(box) + np.array([-1., -1., 1., 1.])*ENTRY_MARGIN
    decks = _bridge_entries(chunks)
    ramps = _ramp_entries(features, frame, area, context, left_hand, decks)
    bridges = [row for row in decks if _within(row[2][0], area)]
    if not ramps and not bridges:
        return []
    x0, y0, x1, y1 = area
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1]), np.array([y0, y1]), 0.)
    pavement = context.pavements(frame, np.column_stack((lon, lat)), left_hand)
    if not pavement:
        return []
    outlines = exitsigns._outlines(pavement)
    out = []
    for ident, path, speed in sorted(ramps, key=lambda row: row[0]):
        ahead, direction, _ = exitsigns._station(path, 22.)
        incoming = _incoming(pavement, path[0], direction)
        if incoming is None:
            continue
        travel = incoming[3]
        offset = dnp.dot(ahead-path[0], [travel[1], -travel[0]])
        if abs(offset) < .4 and dnp.dot(travel, direction) >= .98:
            # A connector can start straight. Look further along the branch before deciding it is a through link.
            farther, _, _ = exitsigns._station(path, 52.)
            offset = dnp.dot(farther-path[0], [travel[1], -travel[0]])
        side = 1 if offset >= .0 else -1
        sign = _mount(frame, elev, incoming, area, chunks, outlines, (*occupied, *out), kind='exit_speed',
                      ident=ident, leads=(32., 45., 20., 12., 58.), kmh=speed, side=side)
        if sign is not None and not any(other['kind'] == 'exit_speed' and other['kmh'] == speed
                and other['side'] == side and dnp.dot(sign['travel'], other['travel']) > .94
                and dnp.norm(sign['road_point']-other['road_point']) < 32. for other in out):
            out.append(sign)
        if _ramp_deck(ident, path, decks, pavement):
            sign = _mount(frame, elev, incoming, area, chunks, outlines, (*occupied, *out), kind='exit_weight',
                          ident=ident, leads=(58., 72., 48., 35.), side=side)
            if sign is not None:
                out.append(sign)
    for ident, spec, path in sorted(bridges, key=lambda row: row[0]):
        _, direction, _ = exitsigns._station(path, 0.)
        incoming = _incoming(pavement, path[0], direction, (ident, spec))
        if incoming is None:
            continue
        sign = _mount(frame, elev, incoming, area, chunks, outlines, (*occupied, *out), kind='weight',
                      ident=ident, leads=(92., 70., 52., 35., 22., 12.))
        if sign is not None and not any(other['kind'] == 'weight'
                and dnp.dot(sign['travel'], other['travel']) > .94
                and dnp.norm(sign['road_point']-other['road_point']) < 55. for other in out):
            out.append(sign)
    return [sign for sign in out if signlayout.owns(box, sign)]


def _disc(mesh, z, diameter=DIAMETER, *, painted=False):
    radius = diameter/2
    y = frroadmesh.BOARD_FACE_Y
    front, back = [], []
    for i in range(36):
        a = 2.*math.pi*i/36
        px, pz = radius*dmath.cos(a), radius*dmath.sin(a)
        front.append((px, y, z+pz))
        back.append((px, .025, z+pz))
    if not painted:
        mesh.face(sm.WHITE, front)
        mesh.face(sm.METAL, back[::-1])
    red = sm.print_ink(sm.RED)
    ink = y-sm.PRINT_GAP_M
    for i, p in enumerate(front):
        j = (i+1) % len(front)
        q = front[j]
        if not painted:
            mesh.face(sm.METAL, [p, back[i], back[j], q])
        mesh.face(red, [(xx*factor, ink, z+(zz-z)*factor) for xx, _, zz, factor in
                        ((*p, .97), (*q, .97), (*q, .729), (*p, .729))])


def _arrow(mesh, z, side, *, x=0., scale=1.):
    from frscenery_signs import _paint

    points = ((-.14, .115), (-.103, .155), (.061, -.017), (.079, .035), (.144, -.115),
              (-.009, -.105), (.041, -.062))
    _paint(mesh, sm.print_ink(sm.BLACK), [(x+side*dx*scale, z+dz*scale) for dx, dz in points])


def _truck(mesh, z):
    from frscenery_signs import _paint

    black = sm.print_ink(sm.BLACK)
    for shape in (((-.245,-.072),(.248,-.072),(.248,.009),(.191,.084),(.083,.084),(.083,.148),(-.245,.148)),
                  ((-.178,-.133),(-.112,-.133),(-.112,-.077),(-.178,-.077)),
                  ((.104,-.133),(.168,-.133),(.168,-.077),(.104,-.077))):
        _paint(mesh, black, [(x, z+dz) for x, dz in shape])


def draw_sign(mesh, sign):
    """Draw flat painted faces on a single grounded post using shared sign materials."""
    centre, travel = sign['centre'], sign['travel']
    base = sign['bottom']-centre[2]
    kind = sign['kind']
    if kind == 'overtaking':
        from frovertaking import draw
        draw(mesh, sign)
        return
    if sign.get('town_plate'):
        height = URBAN_RAPPEL_HEIGHT
        low, high = -.18, base+height-.07
        mesh.transform(centre, travel)
        mesh.box(sm.METAL, (0., .067, (low+high)/2.), (.042, .044, (high-low)/2.))
        frroadmesh.board(mesh, URBAN_RAPPEL_WIDTH, height, base+height/2., sm.WHITE, r=.041)
        _disc(mesh, base+.65, .65, painted=True)
        frroadmesh.lettering(mesh, str(int(sign['kmh'])), base+.65, .29, .44, mixed=True)
        frroadmesh.lettering(mesh, 'RAPPEL', base+.156, .128, .68)
        return
    z = base+DIAMETER/2. if kind in ('speed', 'end_speed') else base+TAB_H+TAB_GAP+DIAMETER/2.
    low, high = -.18, z+.42
    mesh.transform(centre, travel)
    post_offset = sign.get('post_offset', 0.)
    mesh.box(sm.METAL, (post_offset, .067, (low+high)/2.), (.042, .044, (high-low)/2.))
    if abs(post_offset) > .025:
        for level in (z-.22, z+.22):
            mesh.box(sm.METAL, (post_offset/2, .058, level), (abs(post_offset)/2+.035, .040, .028))
    if kind == 'end_speed':
        import frregulatorymesh

        frregulatorymesh.draw(mesh, 'B33', size=DIAMETER, centre_z=z, speed=sign['kmh'])
        return
    _disc(mesh, z)
    if kind == 'speed':
        frroadmesh.lettering(mesh, str(int(sign['kmh'])), z, .43, DIAMETER*.66, mixed=True)
        return
    tab_width = {'exit_speed': .49, 'weight': .66, 'exit_weight': 1.10, 'rappel': 1.10}[kind]
    tab_z = base+TAB_H/2.
    frroadmesh.board(mesh, tab_width, TAB_H, tab_z, sm.WHITE, r=.033)
    if kind in ('weight', 'exit_weight'):
        _truck(mesh, z)
        frroadmesh.lettering(mesh, '3,5 t', tab_z, .19, .54, x=-.18 if kind == 'exit_weight' else 0., mixed=True)
        if kind == 'exit_weight':
            _arrow(mesh, tab_z, sign.get('side', 1), x=.30, scale=.74)
    else:
        frroadmesh.lettering(mesh, str(int(sign['kmh'])), z, .43, DIAMETER*.66, mixed=True)
        if kind == 'rappel':
            frroadmesh.lettering(mesh, 'RAPPEL', tab_z, .18, tab_width-.15)
        else:
            _arrow(mesh, tab_z, sign.get('side', 1))


def mesh(placed, origin):
    result = sm.Mesh(origin)
    for sign in placed:
        draw_sign(result, sign)
    return (np.asarray(result.p), np.asarray(result.t), np.asarray(result.uv),
            sm.MATERIALS, np.asarray(result.tm)) if result.t else None

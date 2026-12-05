"""French parking signs and mapped curbside ticket machines."""

from dataclasses import dataclass
import math
import re

import numpy as np

import frroadmesh
import furniture
import geotiles
import mapgeom
import signmesh as sm
import signplacement


METER = 'fr_parking_meter'
PLAIN, DISK, PAID = 'C1A', 'C1B', 'C1C'
DISABLED, RESERVED, VISITORS = 'accessible', 'reserved', 'visitors'
CLASSES = frozenset(('parking', 'parking_entrance', 'parking_space', 'traffic_sign', 'vending_machine',
                     'parking_meter'))
PRIVATE_ACCESS = frozenset(('private', 'no', 'emergency', 'delivery', 'agricultural', 'forestry'))
ROADSIDE_PARKING = frozenset(('street_side', 'lane', 'half_on_kerb', 'on_kerb'))
MAIN_ROADS = frozenset(('unclassified', 'residential', 'living_street', 'tertiary', 'secondary', 'primary',
                        'service'))
PARKING_CODES = frozenset((PLAIN, DISK, PAID))
BOARD_M = .60
HEIGHT_M = 1.45
SEARCH_M = 12.
RENDER_LIMIT = 16


@dataclass(frozen=True)
class Source:
    ident: str
    xy: tuple
    kind: str
    bearing: float | None = None


def _kind(cls, tags):
    if (tags.get('indoor') == 'yes' or tags.get('location') in ('indoor', 'underground', 'roof')
            or tags.get('level', '') not in ('', '0')):
        return None
    if cls in ('vending_machine', 'parking_meter'):
        types = {v.strip() for v in tags.get('vending', '').split(';')}
        return METER if cls == 'parking_meter' or 'parking_tickets' in types else None
    if cls == 'traffic_sign':
        for key in ('traffic_sign', 'traffic_sign:forward', 'traffic_sign:backward'):
            signs = {s.upper().strip().removeprefix('FR:') for s in re.split(r'[,;]', tags.get(key, ''))}
            if PLAIN in signs and 'M6H' in signs:
                return DISABLED
            for sign in (DISK, PAID, PLAIN):
                if sign in signs:
                    return sign
        return None
    access = tags.get('access', '')
    if access in PRIVATE_ACCESS:
        return None
    if tags.get('parking_space') == 'disabled' or (cls == 'parking_space' and tags.get('wheelchair') == 'designated'):
        return DISABLED
    if tags.get('parking_space') in ('visitor', 'visitors') or access == 'visitors':
        return VISITORS
    if tags.get('parking_space') == 'reserved' or access == 'permit':
        return RESERVED
    if access not in ('', 'yes', 'public', 'permissive'):
        return None
    # Use street-side parking areas and garage entrances. An ordinary lot's
    # interior centroid says nothing about where motorists enter it.
    if cls not in ('parking_entrance', 'parking_space') and tags.get('parking') not in ROADSIDE_PARKING:
        return None
    if tags.get('parking:disc') == 'yes' or tags.get('parking_disc') == 'yes' or tags.get('disc') == 'yes':
        return DISK
    if tags.get('fee') == 'yes':
        return PAID
    return PLAIN if cls == 'parking_entrance' else None


def mapped(frame, cells):
    """Extract tagged parking features once per map cell."""
    from shelters import _tags

    found = {}
    for feats in cells:
        if feats is None or not len(feats):
            continue
        classes = feats.attrs.get('class')
        if classes is None or 'tags' not in feats.attrs:
            continue
        cached = feats.__dict__.get('_fr_parking_kit')
        if cached is None:
            cached = []
            source = feats.attrs.get('src_record', feats.ids)
            for i in np.flatnonzero(np.isin(classes, tuple(sorted(CLASSES)))):
                tags = _tags(feats, int(i))
                kind = _kind(str(classes[i]), tags)
                if not kind:
                    continue
                parts = feats.parts(int(i))
                if not parts or not parts[0] or not len(parts[0][0]):
                    continue
                ring = parts[0][0][:, :2]
                # The approach is close to the bays' midpoint on a mapped row.
                lon, lat = (ring[:-1] if len(ring) > 1 and np.array_equal(ring[0], ring[-1]) else ring).mean(0)
                try:
                    bearing = float(tags.get('direction', ''))
                except ValueError:
                    bearing = None
                if bearing is not None and not math.isfinite(bearing):
                    bearing = None
                ident = str(source[i]).split('@', 1)[0] or str(feats.ids[i])
                cached.append((ident, float(lon), float(lat), kind, bearing))
            feats.__dict__['_fr_parking_kit'] = cached
        for ident, lon, lat, kind, bearing in cached:
            found[ident] = (lon, lat, kind, bearing)
    if not found:
        return []
    ordered = sorted(found.items())
    lon, lat = np.array([(v[0], v[1]) for _, v in ordered]).T
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
    return [Source(ident, (float(a), float(b)), kind, bearing)
            for (ident, (_, _, kind, bearing)), a, b in zip(ordered, x, y)]


def _shape(mesh, centre, scale, points, colour=sm.WHITE, layer=0):
    y = frroadmesh.LETTERING_Y - layer * sm.PRINT_GAP_M
    mesh.face(sm.print_ink(colour), [(centre[0] + x * scale, y, centre[1] + z * scale) for x, z in points])


def _icon(mesh, kind, z):
    centre = (.139, z - .120)
    scale = .160

    def poly(points, colour=sm.WHITE, layer=0):
        _shape(mesh, centre, scale, points, colour, layer)

    if kind == DISABLED:
        # Stroke around the chair's wheel and the seated person, readable at 12 m.
        for i in range(12):
            a, b = i*math.tau/12, (i+1)*math.tau/12
            if i in (0, 1, 2):
                continue
            poly([(-.15+r*math.cos(t), -.16+r*math.sin(t)) for t, r in
                  ((a, .33), (b, .33), (b, .23), (a, .23))])
        poly([(.27*math.cos(a), .39+.18*math.sin(a)) for a in np.arange(12)*math.tau/12])
        poly([(-.12, -.02), (.05, -.02), (.01, .26), (-.15, .26)])
        poly([(-.12, -.03), (.25, -.03), (.25, .10), (-.12, .10)])
        poly([(.16, .08), (.32, -.38), (.47, -.38), (.30, .08)])
        return
    if kind == PAID:
        poly([(-.30, -.15), (.30, -.15), (.46, .43), (-.46, .43)])
        poly([(-.19, .16), (.19, .16), (.26, .32), (-.26, .32)], sm.BLUE, 1)
        poly([(-.11, -.43), (.11, -.43), (.11, -.13), (-.11, -.13)])
        return
    poly([(-.48, -.35), (.48, -.35), (.48, .35), (-.48, .35)])
    for x in (-.25, .25):
        poly([(x-.14, -.03), (x+.14, -.03), (x+.14, .11), (x-.14, .11)], sm.BLUE, 1)


def draw(mesh, at, into, kind):
    """Original parking boards composed with the compact shared sign atlas."""
    mesh.transform(at, into)
    mesh.box(sm.METAL, (0., .055, .93), (.030, .030, 1.09))
    z = 1.91
    frroadmesh.board(mesh, BOARD_M, BOARD_M, z, sm.BLUE, r=.053)
    if kind == PLAIN:
        frroadmesh.lettering(mesh, 'P', z, .415, .38, white=True)
    elif kind in (RESERVED, VISITORS):
        frroadmesh.lettering(mesh, 'P', z + .065, .325, .35, white=True)
        frroadmesh.lettering(mesh, 'RÉSERVÉ' if kind == RESERVED else 'VISITEURS', z - .186, .071, .49, white=True)
    else:
        frroadmesh.lettering(mesh, 'P', z + .05, .38, .28, white=True, x=-.099)
        _icon(mesh, kind, z)


def _nearest(point, runs):
    best = None
    for ident, spec, line, lo, hi in runs:
        if np.any(point < lo - SEARCH_M) or np.any(point > hi + SEARCH_M):
            continue
        (at,), (tangent,) = furniture._at(line, furniture._project(line, point[None]))
        distance = float(np.linalg.norm(at[:2] - point))
        gap = distance - spec.width / 2
        if gap > SEARCH_M:
            continue
        # Prefer the nearest carriageway; parking aisles should not displace the curb.
        rank = (distance + (2. if spec.cls == 'service' else 0.), str(ident))
        if best is None or rank < best[0]:
            best = (rank, spec, at, tangent)
    return best


def _placement(matched, at, meter, bearing):
    _, spec, road, tangent = matched
    right = np.array([tangent[1], -tangent[0]])
    across = float(np.dot(at - road[:2], right))
    side = -1. if across < 0. else 1.
    outward = side * right
    into = tangent * (spec.dir if spec.oneway and spec.dir in (-1, 1) else side)
    if bearing is not None:
        angle = math.radians(bearing)
        into = -np.array([math.sin(angle), math.cos(angle)])
    if meter:
        # The payment panel faces the sidewalk, so drivers can stand away from traffic.
        into = -outward
        offsets = (0., .45, .90, 1.40)
        points = (at + outward * offset for offset in offsets)
    else:
        verge = max(abs(across), spec.width / 2 + .70)
        points = (road[:2] + outward * (verge + offset) for offset in (0., .75, 1.50, 2.30, 3.20))
    return points, into, road[2]


def build(frame, box, sources, roads, *, ground, country_at, obstacles=None, paved=(), rings=(), guardrails=(),
          records=(), occupied=()):
    """Render mapped features using the road surface, site and existing sign clearance."""
    from frlocaldirections import barrier_context

    local = [(source, np.asarray(source.xy)) for source in sources
             if box[0] - SEARCH_M <= source.xy[0] <= box[2] + SEARCH_M
             and box[1] - SEARCH_M <= source.xy[1] <= box[3] + SEARCH_M]
    if not local or not roads:
        return [], None, []
    runs = [(ident, spec, np.asarray(line), line[:, :2].min(0), line[:, :2].max(0))
            for ident, spec, line, _ in roads if len(line) >= 2 and spec.cls in MAIN_ROADS and not spec.link
            and spec.kind in ('paved', 'cobble')]
    pavement = signplacement.pavement(
        [(spec.width / 2, line) for _, spec, line, _ in roads if len(line) >= 2] + list(paved), rings)
    obstacles = obstacles or signplacement.Context()
    rails = barrier_context(guardrails)
    used = np.asarray([row[1:3] for row in occupied]
                      + [record['pos'][:2] for record in records if 'pos' in record], np.float64).reshape(-1, 2)
    old_parking = [np.asarray(record['pos'][:2]) for record in records if 'pos' in record
                   and (PARKING_CODES.intersection(str(code).upper() for code in
                                                   record.get('codes', (record.get('code'),)))
                        or str(record.get('kind', '')).lower() in ('parking', 'parking_entrance'))]
    accepted, made, rows = [], [], []
    mesh = sm.Mesh((*box[:2], 0.))
    # Keep details tight on dense parking strips. Mapped accessible bays and
    # meters go ahead of ordinary entrance signs.
    priority = {METER: 0, DISABLED: 1, RESERVED: 1, VISITORS: 1, PAID: 2, DISK: 2, PLAIN: 3}
    for source, at in sorted(local, key=lambda row: (priority[row[0].kind], row[0].ident)):
        if len(made) >= RENDER_LIMIT:
            break
        meter = source.kind == METER
        if (not meter and any(np.linalg.norm(at - p) < 12. for p in old_parking)
                and source.kind in PARKING_CODES):
            continue
        matched = _nearest(at, runs)
        if matched is None:
            continue
        points, into, street_z = _placement(matched, at, meter, source.bearing)
        for q in points:
            if any(kind == source.kind and np.linalg.norm(q - p) < (5. if meter else 8.)
                   for kind, p in accepted):
                break
            pad = .38 if meter else .28
            if (not pavement.clear(q, pad) or not obstacles.clear(q, pad) or not rails.clear(q, pad)
                    or np.any(np.linalg.norm(used - q, axis=1) < .80)):
                continue
            if meter:
                panel_space = q - into * .73
                if (not pavement.clear(panel_space, .27) or not obstacles.clear(panel_space, .30)
                        or not rails.clear(panel_space, .30)):
                    continue
            z = float(ground(q[None])[0])
            if not math.isfinite(z) or abs(z - street_z) > 1.35 or country_at(*q) != 'FR':
                continue
            accepted.append((source.kind, q))
            used = np.vstack((used, q))
            # Choose first, then assign a tile, so an offset crossing a border
            # does not spawn a second object on the source's side of the seam.
            if geotiles.box_owns(box, *q):
                pos = (float(q[0]), float(q[1]), z)
                made.append({'kind': 'fr-parking-meter' if meter else 'fr-parking-sign', 'id': source.ident,
                             'code': source.kind, 'pos': list(pos)})
                if meter:
                    yaw = math.degrees(math.atan2(float(into[1]), float(into[0]))) - 90.
                    rows.append([METER, *pos, yaw, 1., HEIGHT_M, 0.])
                else:
                    draw(mesh, pos, into, source.kind)
            break
    return rows, mesh if mesh.t else None, made

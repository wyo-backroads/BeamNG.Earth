"""French B14/B3 stacks at verified, directional no-overtaking restrictions."""
from dataclasses import dataclass

import numpy as np

import dnp
import exitsigns
import frregulatory
import frroadmesh
import frsignshoulder
import signlayout
import signmesh as sm


VERSION = 'fr-b14-b3-1'
TAGS = ('overtaking', 'overtaking:forward', 'overtaking:backward')
CLASSES = ('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential')
HALO_M = 85.
DIAMETER = frregulatory.DIAMETER
GAP = .065
HEIGHT = 2.*DIAMETER + GAP


def _permission(tags, direction):
    """True means mapped no overtaking, False means expressly permitted, None means unknown."""
    specific = tags.get(TAGS[1 if direction > 0 else 2])
    value = str(specific or tags.get(TAGS[0]) or '').strip().lower()
    if value in ('yes', 'no'):
        return value == 'no'
    if not specific:
        if value == 'both':
            return False
        if value in ('forward', 'backward'):
            return (direction > 0) != (value == 'forward')
    return None


def _source_parts(feats, i):
    """Keep real lane tags, including stretches which differ inside a merged feature."""
    import railtags

    parts = feats.attrs.get(railtags.LANE_PARTS)
    stored = parts[i] if parts is not None else None
    if isinstance(stored, (tuple, list, np.ndarray)) and len(stored):
        return [(float(a), float(b), tags or {}) for a, b, _, tags in stored]
    tags = {tag: column[i] for tag in (*TAGS, 'oneway')
            if (column := feats.attrs.get(railtags.lane_attr(tag))) is not None and column[i]}
    return [(0., 1., tags)]


def _source_direction(spec, tags, direction):
    # For a signed one-way OSM way, the driven direction fixes its original sense,
    # even when Overture's geometry is reversed relative to that way's tag suffixes.
    one = str(tags.get('oneway') or '').strip().lower()
    if spec.oneway and one in ('yes', '1', 'true', '-1', 'reverse'):
        return -1 if one in ('-1', 'reverse') else 1
    return direction


@dataclass
class Source:
    fid: str
    spec: object
    line: np.ndarray
    length: float
    parts: list
    speed: list

    def permission(self, fraction, direction):
        values = {_permission(tags, _source_direction(self.spec, tags, direction))
                  for a, b, tags in self.parts if a <= fraction < b}
        return next(iter(values)) if len(values) == 1 else None

    def speed_at(self, fraction):
        matches = {value for a, b, value in self.speed if a <= fraction < b}
        return next(iter(matches)) if len(matches) == 1 else 0


def _speed_rules(feats, i, parts):
    from math import isfinite

    speed = feats.rules.get('max_speed_kmh')
    rows = [] if speed is None else [(float(speed.start[r]), float(speed.end[r]), float(speed.value[r]))
                                      for r in speed.rows(i)]
    if not rows and len(parts) == 1:
        tagged = feats.attrs.get('osm_maxspeed')
        value = str(tagged[i]).strip().removesuffix(' km/h').strip() if tagged is not None else ''
        if value.isdecimal():
            rows.append((0., 1., float(value)))
    return [(a, b, round(value)) for a, b, value in rows if isfinite(value) and 10. <= value <= 130.
            and abs(value-round(value)) <= .15]


def _sources(frame, box, context, feats, left_hand):
    import signroads

    if feats is None or not len(feats):
        return []
    area = np.asarray(box) + np.array([-1., -1., 1., 1.])*HALO_M
    bounds = feats.boxes(frame)
    nearby = np.flatnonzero(np.all(bounds[:, :2] <= area[2:], axis=1) & np.all(bounds[:, 2:] >= area[:2], axis=1))
    parts = {i: _source_parts(feats, i) for i in nearby}
    if not any(_permission(tags, d) is True for ranges in parts.values() for _, _, tags in ranges for d in (1, -1)):
        return []
    specs = signroads.cell_specs(feats, getattr(context, 'urban', None), getattr(context, 'widths', None), left_hand)
    result = []
    for i, ranges in parts.items():
        spec = specs[i]
        if spec is None or spec.kind != 'paved' or spec.cls not in CLASSES:
            continue
        paths = feats.parts(i)
        if len(paths) != 1 or len(paths[0]) != 1 or len(paths[0][0]) < 2:
            continue
        line = exitsigns._xy(frame, np.asarray(paths[0][0])[:, :2])
        _, _, length = exitsigns._station(line, 1e12)
        if length >= 12.:
            result.append(Source(signroads.feature_id(feats, i), spec, line, length, ranges, _speed_rules(feats, i, ranges)))
    return result


def _same_direction(road, point, travel):
    near = exitsigns._nearest(point, [(road.fid, None, road.line, 0.)])
    if near is None or near[0] > 2.5:
        return None
    alignment = float(dnp.dot(near[7], travel))
    direction = 1 if alignment > 0. else -1
    if abs(alignment) < .9 or road.spec.oneway and road.spec.dir != direction:
        return None
    k, t = near[4:6]
    distances = dnp.norm(np.diff(road.line, axis=0), axis=1)
    fraction = float((distances[:k].sum() + t*distances[k])/road.length)
    return near[0], float(np.clip(fraction, 1e-8, 1.-1e-8)), direction


def _mount(frame, elev, pavements, outlines, decks, road, point, travel, kmh, left_hand, centre=None):
    import euguardrails
    import frmotorway_layout

    near = exitsigns._nearest(point, [pavements[i] for i in exitsigns._near_rows(pavements, point, 6.)
                                     if pavements[i][0] == road.fid])
    if near is None or near[0] > 4.5 or exitsigns._on_deck(near[6], decks, 1.4):
        return None
    at = near[6]
    right = np.array([travel[1], -travel[0]]) * (-1 if left_hand else 1)
    edge = frmotorway_layout.lane_edge(near, near[2].width, right)
    choices = [centre] if centre is not None else [at+right*(edge+verge) for verge in (1.6, 2.3, 3.2, 4.1)]
    for q in choices:
        if (dnp.dot(q-at, right) <= edge+.1 or not exitsigns._clear(q, DIAMETER/2+.18, outlines)
                or exitsigns._on_deck(q, decks, .85) or euguardrails.country_at(frame, q) != 'FR'):
            continue
        support = frsignshoulder.supports(frame, elev, at, q, travel, DIAMETER, (0.,), clearance=1.48, road_clearance=1.53)
        if support is not None:
            base, _, bottom = support
            return dict(kind='overtaking', road_id=road.fid, centre=(*q, base), travel=travel, road_point=at,
                        bottom=bottom, width=DIAMETER, height=HEIGHT, kmh=kmh)
    return None


def _new_sections(road, sources):
    """Sign the beginning of a documented restriction on an unambiguous approach."""
    directions = (road.spec.dir,) if road.spec.oneway and road.spec.dir else (1, -1) if not road.spec.oneway else ()
    for a, b, _ in road.parts:
        if (b-a)*road.length < 35.:
            continue
        for direction in directions:
            start = a if direction > 0 else b
            a_step = 2./road.length
            if road.permission(start+direction*a_step, direction) is not True:
                continue
            if 0. < start < 1.:
                if road.permission(start-direction*a_step, direction) is True:
                    continue
            else:
                at, heading, _ = exitsigns._station(road.line, start*road.length)
                incoming = []
                for other in sources:
                    if other is road or other.spec.cls != road.spec.cls:
                        continue
                    for sense in (1, -1):
                        if other.spec.oneway and other.spec.dir != sense:
                            continue
                        end = other.line[-1 if sense > 0 else 0]
                        if dnp.norm(end-at) > 2.5:
                            continue
                        last = other.length-2. if sense > 0 else 2.
                        _, along, _ = exitsigns._station(other.line, last)
                        if dnp.dot(along*sense, heading*direction) >= .90:
                            incoming.append(other.permission(last/other.length, sense))
                if len(incoming) != 1 or incoming[0] is True:
                    continue
            for metres in (7., 14., 23.):
                fraction = start+direction*metres/road.length
                kmh = road.speed_at(fraction)
                if kmh and road.permission(fraction, direction) is True:
                    point, travel, _ = exitsigns._station(road.line, fraction*road.length)
                    yield point, travel*direction, kmh


def placements(frame, box, context, elev, decks, source_roads, native_signs, left_hand=False):
    sources = _sources(frame, box, context, source_roads, left_hand)
    if not sources:
        return [], set()
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x0, x1, x1]), np.array([y0, y1, y0, y1]), 0.)
    paved = context.pavements(frame, np.column_stack((lon, lat)), left_hand)
    outlines = exitsigns._outlines(paved)
    plans, replaced, seen = [], set(), []
    for i, row in enumerate(native_signs):
        centre, travel, kmh, point = row[:2], row[2:4], row[4], row[6:8]
        matches = sorted(((match, road) for road in sources if (match := _same_direction(road, point, travel)) is not None),
                         key=lambda item: (item[0][0], item[1].fid))
        if not matches or len(matches) > 1 and matches[1][0][0]-matches[0][0][0] < .75:
            continue
        (_, fraction, direction), road = matches[0]
        if road.permission(fraction, direction) is not True or road.speed_at(fraction) != kmh:
            continue
        sign = _mount(frame, elev, paved, outlines, decks, road, point, travel, kmh, left_hand, centre)
        if sign is not None and signlayout.owns(box, sign):
            if not any(other['kmh'] == kmh and dnp.dot(other['travel'], travel) >= .96
                       and dnp.norm(other['road_point']-point) <= 2. for other in plans):
                plans.append(sign)
            replaced.add(i)
    for road in sources:
        for point, travel, kmh in _new_sections(road, sources):
            if any(dnp.dot(other_travel, travel) >= .92 and dnp.norm(other-point) < 42.
                   for other, other_travel in seen) or any(
                    dnp.dot(row[2:4], travel) >= .92 and dnp.norm(row[6:8]-point) < 42. for row in native_signs):
                continue
            sign = _mount(frame, elev, paved, outlines, decks, road, point, travel, kmh, left_hand)
            if sign is not None:
                seen.append((point, travel))
                if signlayout.owns(box, sign):
                    plans.append(sign)
    return plans, replaced


def draw(mesh, sign):
    from frscenery_signs import _paint

    centre = sign['centre']
    lower = sign['bottom'] - centre[2] + DIAMETER/2
    upper, base = lower+DIAMETER+GAP, -.18
    top = upper+DIAMETER/2-.045
    offset = sign.get('post_offset', 0.)
    mesh.transform(centre, sign['travel'])
    mesh.box(sm.METAL, (offset, .067, (base+top)/2), (.038, .041, (top-base)/2))
    if offset:
        for height in (lower, upper):
            mesh.box(sm.METAL, (offset/2, .065, height), (abs(offset)/2+.039, .045, .034))
    frregulatory._disc(mesh, upper)
    frregulatory._disc(mesh, lower)
    frroadmesh.lettering(mesh, str(int(sign['kmh'])), upper, .43, DIAMETER*.66, mixed=True)
    for x, colour in ((-.163, sm.RED), (.163, sm.BLACK)):
        paint = sm.print_ink(colour)
        body = ((-.121,-.071), (-.128,.022), (-.091,.086), (.091,.086), (.128,.022), (.121,-.071))
        _paint(mesh, paint, [(x+dx, lower+dz) for dx, dz in body])
        for offset in (-.080, .080):
            _paint(mesh, paint, [(x+dx, lower+dz) for dx, dz in ((offset-.026,-.103), (offset+.026,-.103),
                                                               (offset+.026,-.067), (offset-.026,-.067))])
        mesh.face(sm.print_ink(sm.WHITE), [(x+dx, frroadmesh.LETTERING_Y-sm.PRINT_GAP_M, lower+dz)
                                          for dx, dz in ((-.072,.021), (.072,.021), (.054,.061), (-.054,.061))])


def combine(frame, box, context, elev, decks, source_roads, native_signs, left_hand=False):
    """Return remaining native rows, the paired mesh, and owned stacks for median copies."""
    plans, replaced = placements(frame, box, context, elev, decks, source_roads, native_signs, left_hand)
    if not plans:
        return native_signs, None, ()
    mesh = sm.Mesh((*box[:2], 0.))
    for sign in plans:
        draw(mesh, sign)
    if not mesh.t:
        return native_signs, None, ()
    result = (np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv), sm.MATERIALS, np.asarray(mesh.tm))
    return native_signs[[i for i in range(len(native_signs)) if i not in replaced]], result, plans

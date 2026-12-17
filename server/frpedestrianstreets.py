"""B54 entry and B55 exit signs at the boundaries of mapped French pedestrian streets."""

from dataclasses import dataclass
import json
import math

import dnp
import furniture
import geotiles
import mapgeom
import numpy as np
import signplacement


APPROACH_CLASSES = frozenset(('primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street', 'service'))
RESTRICTION_SIGNS = frozenset(('B0', 'B7B', 'B54'))
MAPPED_BARRIERS = ('bollard', 'gate', 'lift_gate', 'swing_gate', 'block', 'jersey_barrier')
MOTOR_KEYS = ('motorcar', 'motor_vehicle', 'vehicle', 'access')
EXCEPTION_MODES = ('bus', 'psv', 'taxi', 'emergency', 'hgv', 'goods', 'delivery', 'moped', 'motorcycle', 'mofa',
                   'motorhome', 'agricultural', 'forestry')
CAR_MODES = frozenset(('motor_vehicle', 'motorcar', 'car', 'vehicle', 'motorized'))
MOTOR_MODES = CAR_MODES.union(EXCEPTION_MODES)
OPEN = frozenset(('designated', 'official', 'permissive', 'yes'))
CLOSED = frozenset(('no', 'use_sidepath'))
# Unknown access (legacy cells) places bollards outside the mapped opening only.
ABSENT, PEDESTRIAN, EXCEPTION, PUBLIC = range(4)
JOIN_M = 1.3
MIN_LENGTH_M = 12.
BOLLARD = 'fr_urban_bollard'
BOLLARD_GAP_M = 1.45
SIGN_WIDTH_M = .70


@dataclass(frozen=True)
class Mouth:
    ident: str
    path: np.ndarray
    width: float
    access: int
    length: float


def _json(value, default):
    if isinstance(value, type(default)):
        return value
    try:
        out = json.loads(str(value)) if value else default
    except (TypeError, ValueError):
        return default
    return out if isinstance(out, type(default)) else default


def overture_access(access_type, modes, conditional):
    """Collapse Overture motor-access grants to a byte. A normalized denial can omit conditional OSM exceptions."""
    if access_type not in ('allowed', 'designated'):
        return ABSENT
    modes = set(modes or ())
    if modes and not modes & MOTOR_MODES:
        return ABSENT
    return EXCEPTION if conditional or modes and not modes & CAR_MODES else PUBLIC


def overture_access_json(value):
    access = ABSENT
    for rule in _json(value, []):
        if isinstance(rule, dict):
            when = rule.get('when') or {}
            if isinstance(when, dict):
                conditional = any(v for k, v in when.items() if k != 'mode')
                access = max(access, overture_access(rule.get('access_type'), when.get('mode'), conditional))
    return access


def _mapped_access(feats, i):
    """Interpret actual motor permissions before proposing any physical barrier."""
    tags_column = feats.attrs.get('tags')
    tags = _json(tags_column[i], {}) if tags_column is not None else {}
    for key in (*MOTOR_KEYS, *EXCEPTION_MODES, *(k + ':conditional' for k in (*MOTOR_KEYS, *EXCEPTION_MODES))):
        col = feats.attrs.get('osm_' + key)
        if col is not None and col[i] not in ('', None):
            tags[key] = str(col[i]).lower()
    motor = next((str(tags[key]).lower() for key in MOTOR_KEYS if tags.get(key)), '')
    if motor in OPEN:
        return PUBLIC
    if ((motor and motor not in CLOSED)
            or any(tags.get(mode) and str(tags[mode]).lower() not in CLOSED for mode in EXCEPTION_MODES)
            or any(tags.get(key + ':conditional') for key in (*MOTOR_KEYS, *EXCEPTION_MODES))):
        return EXCEPTION

    if getattr(feats, "_bnge_access_retry", None) is not None:
        # Offline roads.10 files may lack the grant column. Never persist an entry based on
        # unknown access. Other road products can use the original geometry unchanged.
        import revisit
        revisit.fault(here=True)
    rules_column = feats.attrs.get('pedestrian_access')
    granted = rules_column[i] if rules_column is not None else ABSENT
    if granted in (EXCEPTION, PUBLIC):
        return int(granted)
    return PEDESTRIAN if motor in CLOSED else ABSENT


def mouths(frame, box, cells):
    """The actual source endpoints in this tile, retained once despite overlapping Overture copies."""
    import roads

    found = {}
    for feats in cells:
        if feats is None or not len(feats) or 'class' not in feats.attrs:
            continue
        eligible = (feats.attrs['class'] == 'pedestrian') & (feats.kind == mapgeom.LINE)
        if not eligible.any():
            continue
        bounds = feats.boxes(frame)
        eligible &= np.all(bounds[:, :2] <= box[2:], axis=1) & np.all(bounds[:, 2:] >= box[:2], axis=1)
        for i in np.flatnonzero(eligible):
            ident = str(feats.ids[i])
            if ident in found or (feats.clipped is not None and feats.clipped[i]) or roads.unbuilt(feats, i):
                continue
            access = _mapped_access(feats, i)
            raw_width = roads.mapped_osm_width(feats, i) or roads.mapped_rule_width(feats, i)
            width = float(raw_width) if raw_width is not None and .8 <= raw_width <= 14. else 3.5
            levels = roads.tag_level_ranges(feats, i)
            source = []
            for part in feats.parts(i):
                ring = part[0]
                if len(ring) < 2:
                    continue
                line = np.column_stack(mapgeom.enu_xy(feats, frame, ring))
                length = furniture._arclen(line)[-1]
                if np.linalg.norm(line[0] - line[-1]) <= JOIN_M:
                    continue
                for end, path in ((0., line), (1., line[::-1])):
                    if (not geotiles.box_owns(box, *path[0])
                            or any(a <= end <= b for a, b, _ in levels)):
                        continue
                    source.append(Mouth(ident, path, width, access, float(length)))
            found[ident] = source
    return [mouth for ident in sorted(found) for mouth in found[ident] if mouth.access != PUBLIC]


def _closest(point, roads, allowed, *, leaving=False):
    """The exact end has to join a motor road's centreline, not just pass beside its shoulder."""
    import exitsigns

    for index in allowed:
        ident, spec, line, _ = roads[index]
        near = exitsigns._nearest(point, (roads[index],))
        if near is None or near[0] > JOIN_M:
            continue
        dist, _, _, _, seg, ratio, at, axis = near
        arc = furniture._arclen(line)
        station = arc[seg] + float(ratio) * (arc[seg + 1] - arc[seg])
        travel = (spec.dir,) if spec.oneway else (1, -1)
        for sense in travel:
            if sense not in (1, -1):
                continue
            ahead, behind = (arc[-1] - station, station) if sense == 1 else (station, arc[-1] - station)
            if (ahead if leaving else behind) < 1.5:
                continue
            yield dist, str(ident), at, axis * sense


def _entries(plans, roads, country_at):
    if not plans or not roads:
        return []
    roads = [r for r in roads if len(r[2]) >= 2 and r[1].cls in APPROACH_CLASSES and not r[1].link]
    if not roads:
        return []
    low = np.array([r[2][:, :2].min(0) for r in roads])
    high = np.array([r[2][:, :2].max(0) for r in roads])
    found = []
    for plan in plans:
        start = plan.path[0]
        if plan.length < MIN_LENGTH_M or country_at(*start) != 'FR':
            continue
        joins = np.flatnonzero(np.all(low <= start + JOIN_M, axis=1) & np.all(high >= start - JOIN_M, axis=1))
        if not len(joins):
            continue
        (inward,), _ = furniture._at(plan.path, np.array([2.]))
        into = inward - start
        reach = np.linalg.norm(into)
        if reach < 1.:
            continue
        into /= reach
        if _within_zone(plan, into, plans):
            continue
        # The sign faces cars turning in, including a right-angle tee, but never a one-way approach heading out.
        approach = min(_closest(start, roads, joins), key=lambda r: (r[0], -dnp.dot(r[3], into), r[1]), default=None)
        if (approach is not None or next(_closest(start, roads, joins, leaving=True), None) is not None) and not any(
                np.linalg.norm(start - p.path[0]) < JOIN_M and dnp.dot(into, u) > .8 for p, u, _ in found):
            found.append((plan, into, approach))
    return found


def _has_barrier(path, width, barriers):
    near = [p[:2] for p in barriers if abs(p[0] - path[0, 0]) < 17. and abs(p[1] - path[0, 1]) < 17.]
    if not near:
        return False
    xy = np.asarray(near)
    station = furniture._project(path, xy)
    at, _ = furniture._at(path, station)
    return bool(np.any((station <= 13.) & (np.linalg.norm(at - xy, axis=1) <= width / 2 + .50)))


def _bollard_points(plan, at, right):
    if plan.access == PEDESTRIAN:
        intervals = max(1, math.floor((plan.width - .4) / BOLLARD_GAP_M))
        sides = (np.arange(intervals + 1) - intervals / 2) * BOLLARD_GAP_M
    else:
        sides = np.array([-1., 1.]) * (plan.width / 2 + .20)
    return at + sides[:, None] * right


def _posted(record, plan, into, codes):
    if not codes.intersection(record.get('codes') or (record.get('code'),)) or 'pos' not in record:
        return False
    return (np.linalg.norm(np.asarray(record['pos'])[:2] - plan.path[0]) < 11.
            and dnp.dot(np.asarray(record.get('into', into))[:2], into) >= .56)


def _lookback(path, station, length):
    eyes, _ = furniture._at(path, np.minimum(length, station + np.array([1.5, 5.])))
    return eyes


def _within_zone(plan, direction, mouths):
    start = plan.path[0]
    for other in mouths:
        if other is plan or np.linalg.norm(start - other.path[0]) >= JOIN_M:
            continue
        (onward,), _ = furniture._at(other.path, np.array([2.]))
        other_into = onward - other.path[0]
        if dnp.dot(direction, other_into) < .8 * np.linalg.norm(other_into):
            return True
    return False


def build(frame, box, cells, roads, *, ground, country_at, obstacles=None, paved=(), guardrails=(), barriers=None,
          records=(), occupied=()):
    """Place boards on the two faces of a zone boundary, sharing a post where both are visible."""
    boundaries = mouths(frame, box, cells)
    plans = _entries(boundaries, roads, country_at)
    if not plans:
        return [], None, []
    import frlocaldirections
    import frwarningsmesh as warning
    import signmesh as sm

    road_pavement = signplacement.pavement([(sp.width / 2, line) for _, sp, line, _ in roads]
                                           + list(paved() if callable(paved) else paved))
    obstacles = obstacles or signplacement.Context()
    rails = frlocaldirections.barrier_context(guardrails)
    barriers = barriers() if barriers is not None and any(approach is not None for _, _, approach in plans) else ()
    used = np.asarray([r[1:3] for r in occupied] + [r['pos'][:2] for r in records if 'pos' in r]).reshape(-1, 2)
    exit_code = warning.PEDESTRIAN_ZONE_END
    exit_codes = {exit_code}
    rows, accepted, mesh = [], [], sm.Mesh((*box[:2], 0.))

    def safe_panel(q, into, eyes):
        start, _, end = signplacement.span(q, into, SIGN_WIDTH_M)
        return (road_pavement.visible(start, end, .35) and rails.visible(start, end, .35)
                and obstacles.post(q, into, SIGN_WIDTH_M, eyes))

    for plan, direction, approach in plans:
        entry = approach is not None
        signed = not entry or any(_posted(r, plan, direction, RESTRICTION_SIGNS) for r in records)
        exited = any(_posted(r, plan, -direction, exit_codes) for r in records)
        post_pending = entry and plan.access != EXCEPTION and plan.width >= 2.4 and not _has_barrier(
            plan.path, plan.width, barriers)
        entry_eyes = None if not entry else [approach[2][:2] - approach[3] * m for m in (1.5, 5.)]
        length = plan.length
        stations = np.arange(3., min(12.1, length * .49), .75)
        points, tangents = furniture._at(plan.path, stations)

        def place(point, into, eyes, code, exit_eyes=None):
            right = np.array([into[1], -into[0]])
            for side in (1., -1.):
                q = point + side * right * (plan.width / 2 + .69)
                if np.any(np.linalg.norm(used - q, axis=1) < .9) or not safe_panel(q, into, eyes):
                    continue
                z, street_z = ground(np.array([q, point]))
                if not math.isfinite(z) or not math.isfinite(street_z) or abs(z - street_z) > 1.15:
                    continue
                pos = (*map(float, q), z)
                sign = sm.Mesh(mesh.origin)
                sign.transform(pos, into)
                warning.draw(sign, code, size=SIGN_WIDTH_M, centre_z=2.20)
                paired = exit_eyes is not None and safe_panel(q, -into, exit_eyes)
                sign.box(sm.METAL, (0., 0., 1.243), (.031, .021, 1.293))
                if paired:
                    sign.transform(pos, -into)
                    warning.draw(sign, exit_code, size=SIGN_WIDTH_M, centre_z=2.20, body=False)
                if not mesh.append_mesh(sign):
                    return False, False
                for shown_code, axis in ((code, into), (exit_code, -into)) if paired else ((code, into),):
                    kind = 'fr-pedestrian-zone-exit' if shown_code == exit_code else 'fr-pedestrian-zone'
                    accepted.append({'kind': kind, 'id': plan.ident, 'code': shown_code, 'pos': list(pos),
                                     'into': axis.tolist(), 'entrance': plan.path[0].tolist(), 'access': plan.access})
                return True, paired
            return False, False

        for station, point, into in zip(stations, points, tangents):
            if not road_pavement.clear(point, .45) or not rails.clear(point, .7):
                continue
            exit_eyes = None if exited else _lookback(plan.path, station, length)
            if not signed:
                signed, paired = place(point, into, entry_eyes, warning.PEDESTRIAN_ZONE, exit_eyes)
                exited |= paired
                if signed:
                    used = np.vstack((used, accepted[-1]['pos'][:2]))
            if not exited:
                exited, _ = place(point, -into, exit_eyes, exit_code)
                if exited:
                    used = np.vstack((used, accepted[-1]['pos'][:2]))
            if post_pending and signed:
                posts = _bollard_points(plan, point, np.array([into[1], -into[0]]))
                if all(road_pavement.clear(p, .28) and rails.clear(p, .31) and obstacles.clear(p, .18)
                       and not np.any(np.linalg.norm(used - p, axis=1) < .35) for p in posts):
                    z = np.asarray(ground(posts))
                    if np.isfinite(z).all() and np.ptp(z) <= .62:
                        rows.extend([BOLLARD, round(float(x), 2), round(float(y), 2), round(float(h), 2), 0., 1., .94, .0]
                                    for (x, y), h in zip(posts, z))
                        post_pending = False
            if signed and exited and not post_pending:
                break
    return rows, mesh if accepted else None, accepted

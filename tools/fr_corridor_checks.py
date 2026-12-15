"""Offline checks against emitted road paint, guardrail transforms and grade-separated structures.

Stations are road metres, not map-grid cells. Each direction is inspected independently
(a single two-way ribbon has one median). Never credit a candidate before it is emitted.
"""

from collections import defaultdict
import math

import numpy as np

import franceroads
import frmedians
import furniture
import geotiles
import guardrails
import medians
import roads
import roadmesh

STEP = 2.5


def ll(frame, xy):
    la, lo, _ = frame.enu_to_geodetic(*xy[:, :2].T, 0.0)
    return np.round(np.column_stack((lo, la)), 7).tolist()


def rectangle(line):
    return np.r_[line[:, :2].min(0), line[:, :2].max(0)]


def near(box, other, pad):
    return (
        box[0] - pad <= other[2] and box[1] - pad <= other[3] and box[2] + pad >= other[0] and box[3] + pad >= other[1]
    )


class Inventory:
    """Bounded spatial buckets for emitted 3-D segments, including deck height."""

    def __init__(self):
        self.grid = defaultdict(list)

    def add(self, points, origin, model, width=0.1, basis=True):
        for a, b in zip(points, points[1:]):
            d = b - a
            length = math.hypot(*d[:2])
            if length < 0.001:
                continue
            item = (a, d, length, origin, model, width, basis)
            for i in range(math.floor(min(a[0], b[0]) / 8), math.floor(max(a[0], b[0]) / 8) + 1):
                for j in range(math.floor(min(a[1], b[1]) / 8), math.floor(max(a[1], b[1]) / 8) + 1):
                    self.grid[i, j].append(item)

    def hits(self, p, tangent, radius, vertical=1.45):
        x, y, z = p
        found = {}
        for i in range(math.floor((x - radius) / 8), math.floor((x + radius) / 8) + 1):
            for j in range(math.floor((y - radius) / 8), math.floor((y + radius) / 8) + 1):
                for item in self.grid.get((i, j), ()):
                    a, d, length, source, model, width, basis = item
                    if id(item) in found:
                        continue
                    t = min(1.0, max(0.0, ((x - a[0]) * d[0] + (y - a[1]) * d[1]) / (length * length)))
                    if abs(z - a[2] - t * d[2]) > vertical:
                        continue
                    gap = math.hypot(x - a[0] - t * d[0], y - a[1] - t * d[1])
                    if gap > radius:
                        continue
                    aligned = abs(d[0] * tangent[0] + d[1] * tangent[1]) / length
                    found[id(item)] = (gap, source, model, aligned, width, basis, a + d * 0.5, a + d * t)
        return sorted(found.values(), key=lambda h: h[0])


def parapet_axis(run):
    """Centre of the actual solid. On a widened nose, line includes extra slab."""
    if 'edge' in run and 'out' in run:
        return run['edge'] - run['out'] * (roadmesh.JERSEY_HALF_W / 2)
    return run['line']


def infrastructure(mapped, outer, median, custom, parapets, chunks):
    barriers, paint = Inventory(), Inventory()
    for rows, source in [(mapped, 'mapped'), (median, 'inferred'), (outer, 'verge')]:
        for row in rows:
            k = int(row[0])
            name = guardrails.ALL_GROUPS[k]
            if not (
                name.startswith('guardrail') or name in ('cable', 'jersey', 'jersey_end', *guardrails.FR_PROFILES)
            ):
                continue
            r = np.asarray(row)
            axis = r[11:14] if k in guardrails.ALONG_Y else r[8:11]
            ok = len(r) == 17 and np.isfinite(r).all() and abs(np.linalg.det(r[8:].reshape(3, 3)) - 1.0) < 0.04
            barriers.add(
                [r[1:4] - 1.5 * axis, r[1:4] + 1.5 * axis],
                source,
                name,
                0.30 if k in guardrails.ALONG_Y else 0.18,
                bool(ok),
            )
    for r in custom:
        barriers.add(np.asarray(r['n']), 'mapped', r['m'], r['w'] / 2)
    for p in parapets:
        barriers.add(np.c_[parapet_axis(p), p['z']], 'structure', 'parapet', roadmesh.JERSEY_HALF_W / 2)
    for r in chunks:
        if r.get('m', '').startswith('line_') and 'n' in r:
            paint.add(np.asarray(r['n']), 'paint', r['m'], float(r.get('w', 0.15)) / 2)
    return barriers, paint


def running_shift(sp):
    """Outward from the permitted direction of travel, never from vertex order."""
    if sp.lanes == 1 and franceroads.freeway_link(sp):
        return getattr(sp, 'outward', 0.)
    return franceroads.expressway_shift(sp)


def _partner(data, fid, sp, centre, travel, level):
    """Nearest opposite on the driver's median side, independently of the module planner."""
    best = np.full(len(centre), np.inf)
    partner = np.full(len(centre), -1)
    dz = np.zeros(len(centre))
    normal = np.c_[-travel[:, 1], travel[:, 0]]
    bounds = rectangle(centre)
    for j, (key, other, line, surface, bbox) in enumerate(data):
        if (
            level != surface
            or key == fid
            or not other.oneway
            or not other.dir
            or frmedians.category(other) == 'C'
            or not near(bounds, bbox, 70.0)
        ):
            continue
        pts, uv = furniture._at(line, furniture._project(line, centre[:, :2]))
        delta = pts - centre
        lateral = (delta[:, :2] * normal).sum(1)
        ok = (
            (lateral > 0.0)
            & (lateral < best)
            & (lateral < (sp.width + other.width) / 2.0 + 50.0)
            & (np.abs((delta[:, :2] * travel).sum(1)) < 0.6 + 0.15 * lateral)
            & ((travel * uv).sum(1) * other.dir < -0.90)
        )
        if level != 'ground':
            ok &= np.abs(delta[:, 2]) <= 2.0
        best[ok], partner[ok] = lateral[ok], j
        dz[ok] = np.abs(delta[ok, 2])
    return best, partner, dz


def _intervening_mainline(data, level, ctr, travel, normal, hit, other):
    """Do not charge a through-road median to an adjacent parallel exit.

    Require an actual same-level carriageway *between* the ramp and the
    detected restraint, in the ramp direction, paired to the opposite road.
    A wrong-way or unrelated line near the ramp remains a review finding.
    """
    if other.link:
        return False
    distance = (hit[7][:2] - ctr[:2]) @ normal
    for _, sp, line, surface, bounds in data:
        if (surface != level or not sp.oneway or not sp.dir or sp.link or frmedians.category(sp) != 'A'
                or not frmedians.compatible(sp, other)
                or not near(bounds, np.r_[ctr[:2], ctr[:2]], distance)):
            continue
        at, uv = furniture._at(line, furniture._project(line, ctr[None, :2]))
        delta = at[0] - ctr
        offset = delta[:2] @ normal
        if (abs(delta[2]) < 1.45 and abs(delta[:2] @ travel) < 2. and (uv[0] @ travel)*sp.dir > .9
                and 0. < offset <= distance - franceroads.paint_layout(sp)[0]/2. + running_shift(sp) + .08):
            return True
    return False


def _guides(frame, signs):
    points, posts = [], []
    for row in signs:
        for obj in [row, *row.get('signs', ())]:
            lon, lat = obj['point']
            points.append((*frame.geodetic_to_enu(lat, lon, 0.0)[:2], row))
            for lon, lat, z in (obj.get('support') or {}).get('locations', ()):
                seated = (
                    obj.get('deck')
                    and obj['support'].get('clear')
                    and (obj['support'].get('clearance_m') or 0.0) >= 5.0
                )
                posts.append(((*frame.geodetic_to_enu(lat, lon, 0.0)[:2], z), seated))
    return points, posts


def _clash(assets, point, seated):
    """Allow the existing short shoe only at the centre of a deck parapet.

    A 280 mm column on a 380 mm concrete base leaves 50 mm each side. A seated
    column still cannot overlap a second concrete or metal restraint.
    """
    hits = assets.hits(point, (1.0, 0.0), 0.60, 1.0)
    mounted = seated and any(h[2] == 'parapet' and h[0] + 0.14 <= h[4] for h in hits)
    return any(h[0] < h[4] + 0.18 and not (mounted and h[2] == 'parapet') for h in hits)


def _group(rows, row):
    if (
        rows
        and rows[-1]['end'] == row['start']
        and all(rows[-1][k] == v for k, v in row.items() if k not in ('start', 'end', 'length_m', 'profile_m'))
    ):
        for key, (lo, hi) in row['profile_m'].items():
            limits = rows[-1]['profile_m'][key]
            limits[:] = min(limits[0], lo), max(limits[1], hi)
        rows[-1]['end'] = row['end']
        rows[-1]['length_m'] = round(rows[-1]['length_m'] + row['length_m'], 3)
    else:
        rows.append(row)


def inspect_tile(
    frame,
    box,
    roads_near,
    deck_parts,
    mapped,
    outer,
    median,
    chunks,
    marks,
    signs,
    tunnel_parts=(),
    custom=(),
    parapets=(),
    markers=(),
):
    assets, paint = infrastructure(mapped, outer, median, custom, parapets, chunks)
    # Only count intervals bracketed by two actual J11 posts. No extrapolation
    # at the ends, and no credit towards metres of physical protection.
    visual = Inventory()
    for k, point in enumerate(markers):
        a = np.asarray(point)
        for other in markers[k+1:]:
            b = np.asarray(other)
            if 5. < np.linalg.norm(a[:2]-b[:2]) < 7. and abs(a[2]-b[2]) < 1.:
                visual.add([a, b], 'marker_only', 'fr_j11')
    choices, posts = _guides(frame, signs)
    # Test each footing directly against emitted segments, not just the
    # theoretical centre of the median or a station several metres away.
    clashes = [np.asarray(q) for q, seated in posts if _clash(assets, q, seated)]
    import frtollsource

    x0, y0, x1, y1 = box
    booths = [
        np.array([x, y])
        for x, y, _, tags, _ in frtollsource.nodes(frame, (x0 - 50.0, y0 - 50.0, x1 + 50.0, y1 + 50.0))
        if tags.get('osm_toll_mainline') and frtollsource.public(tags)
    ]
    shared = {fid: sp for fid, sp, *_ in roads_near if frmedians.protected_link(sp)}
    paired = {fid: sp for fid, sp, *_ in roads_near if getattr(sp, 'running_width', None) or getattr(sp, 'outside_lane', False)
              or getattr(sp, 'compact_three', False)}
    if franceroads.ON and deck_parts:
        deck_paths = [(fid, sp, np.c_[xy, z], lon) for fid, sp, xy, z, lon in deck_parts]
        paired = {**frmedians.deck_auxiliary(deck_paths), **paired}
    data = [(fid, sp, p, 'ground', rectangle(p)) for fid, sp, p, _ in roads_near if len(p) > 1]
    for name, parts in [('deck', deck_parts), ('tunnel', tunnel_parts)]:
        for fid, sp, xy, z, _ in parts:
            if len(xy) > 1 and np.isfinite(z).all():
                # _bridge_chunks regionalises the paint spec but leaves the structural spec unchanged.
                if name == 'deck' and franceroads.ON and sp.oneway and sp.cls in ('motorway', 'trunk'):
                    sp = sp._replace(france=True)
                    if fid in paired and sp.lanes == paired[fid].lanes:
                        sp = type(paired[fid])(*sp)
                data.append((fid, shared.get(fid, sp), np.c_[xy, z], name, rectangle(xy)))
    shells = [np.asarray(c['n']) for c in chunks if c.get('tunnel') and not c.get('no_tube') and 'n' in c]
    mouths = roads._Segs({j: (p, 2.0) for j, p in enumerate(shells)})
    result = []
    for fid, sp, line, level, bounds in data:
        if (
            sp.cls not in ('motorway', 'trunk', 'primary', 'secondary')
            or sp.kind != 'paved'
            or not near(box, bounds, 1.0)
            or not np.isfinite(line).all()
        ):
            continue
        group = frmedians.category(sp)
        if group == 'C' and sp.cls not in ('motorway', 'trunk'):
            continue
        total = furniture._arclen(line)[-1]
        if total < 0.1:
            continue
        ends = np.linspace(0.0, total, 1 + int(math.ceil(total / STEP)))
        points, tangent = furniture._at(line, (ends[1:] + ends[:-1]) * 0.5)
        owned = np.flatnonzero(geotiles.box_owns(box, *points[:, :2].T))
        if not len(owned):
            continue
        p = points[owned]
        direction = tangent[owned] * (sp.dir or 1)
        normal = np.c_[-direction[:, 1], direction[:, 0]]
        coords = ll(frame, furniture._at(line, ends)[0])
        width = sp.width / 2.0
        drive, lanes = franceroads.paint_layout(sp)
        outward = running_shift(sp)
        if sp.oneway:
            distances, partners, dz = _partner(data, fid, sp, p, direction, level)
        else:
            distances, partners = np.zeros(len(p)), np.full(len(p), -1)
        crossings = {
            j: (q, s.width / 2.0)
            for j, (other, s, q, layer, bb) in enumerate(data)
            if layer == level
            and other != fid
            and s.kind in roads.BUILT
            and near(bounds, bb, 12.0)
            and (s.link != sp.link or not s.oneway or frmedians.category(s) == 'C')
        }
        access = roads._Segs(crossings)
        tube = mouths.near(p[:, :2], width) if level == 'tunnel' else None
        for i, k in enumerate(owned):
            issues = set()
            ctr, t, n = p[i], direction[i], normal[i]
            other = data[partners[i]][1] if partners[i] >= 0 else None
            shared_link = frmedians.protected_link(sp)
            gap = distances[i] - width - other.width / 2 if other is not None else 0.0
            profile = {}
            if other is not None:
                measures = dict(axis=distances[i], paving_gap=gap, height_difference=dz[i],
                                running_gap=distances[i] + outward + running_shift(other)
                                - (drive + franceroads.paint_layout(other)[0]) / 2)
                profile = {key: [round(float(value), 3)]*2 for key, value in measures.items()}
            d = frmedians.divider_offset(sp) if shared_link else width + (gap / 2 if other else 0.0)
            if other and any(getattr(s, 'balance_inner', False) or getattr(s, 'outside_lane', False)
                             for s in (sp, other)):
                d = drive / 2 - outward + measures['running_gap'] / 2
            if other and gap >= medians.FR_DUAL_M:
                d = width + medians.FR_SHOULDER_M
            at = ctr + np.r_[n * d, 0.0]
            look = min(4.0, max(1.0, abs(gap) / 2 + 0.6)) if other and gap < medians.FR_DUAL_M else 1.25
            all_hits = assets.hits(at, t, look)
            hits = [h for h in all_hits if h[3] > 0.86 and h[5] and (h[1] != 'verge' or other)]
            hit = next((h for h in hits if h[1] == 'mapped'), hits[0] if hits else None)
            status, reason, model = 'unresolved', 'no_emitted_protection', None
            if group == 'C':
                status, reason = 'exception', 'no_protected_layout'
            elif level == 'tunnel' and tube[i]:
                status, reason, model = 'structure', 'tunnel_lining', 'tunnel'
            elif other and not frmedians.compatible(sp, other):
                # An incompatible nearby ramp is not an exemption for a required mainline.
                status, reason = ('unresolved' if group == 'A' else 'exception'), 'independent_corridors'
                if (hit and hit[1] == 'inferred' and sp.link
                        and _intervening_mainline(data, level, ctr, t, n, hit, other)):
                    reason = 'separate_mainline_median'
                elif hit and hit[1] == 'inferred':
                    issues.add('incompatible_pair')
                    status, reason, model = 'unresolved', 'incompatible_pair', hit[2]
            elif (
                not hit
                and booths
                and not sp.link
                and level == 'ground'
                and any(abs((q - ctr[:2]) @ t) < 32.0 and abs((q - ctr[:2]) @ n) < width for q in booths)
            ):
                status, reason = 'exception', 'mapped_toll_lanes'
            elif not shared_link and other is None and not hit:
                if sp.link:
                    status, reason = 'exception', 'no_opposing_link'
                else:
                    reason = 'no_confirmed_partner'
            elif hit:
                status, model = hit[1:3]
                if status == 'verge':
                    status = 'inferred'
                reason = 'emitted_' + model
                if any(
                    h[2] == model and np.linalg.norm(h[6] - hit[6]) < 0.15 and h[3] > 0.96
                    for h in hits
                    if h is not hit and h[1] != 'structure'
                ):
                    issues.add('duplicate')
                if any(h[3] < 0.65 and h[0] < 0.4 for h in all_hits):
                    issues.add('intersection')
                if sp.oneway and (hit[7][:2] - ctr[:2]) @ n < drive / 2.0 - outward + hit[4] - 0.08:
                    issues.add('lane_intrusion')
                if any(np.linalg.norm(q - hit[7]) < 1.65 for q in clashes):
                    issues.add('support_clearance')
                if issues:
                    status, reason = 'unresolved', 'check_' + min(issues)
            elif (
                shared_link
                and (min(ends[k], total - ends[k + 1]) < 6.0)
                and level == 'ground'
                and (
                    not any(
                        key == fid
                        and surface == 'deck'
                        and np.min(np.linalg.norm(q[[0, -1], :2] - ctr[:2], axis=1)) < 7.0
                        for key, _, q, surface, bb in data
                    )
                )
            ):
                status, reason = 'exception', 'junction_setback'
            elif other and measures['running_gap'] < 0.9:
                reason = 'insufficient_lane_clearance'
            elif access.near(at[None, :2], 4.3)[0]:
                status, reason = 'exception', 'access_or_gore_clearance'
            if (markers and other and level == 'ground' and status == 'unresolved' and not hit
                    and reason in ('insufficient_lane_clearance', 'no_emitted_protection')):
                reserve = ctr + np.r_[n * (drive/2 - outward + measures['running_gap']/2), 0.]
                if any(h[3] > .93 for h in visual.hits(reserve, t, .65, .55)):
                    status, reason, model = 'marker_only', 'visual_delineation', 'fr_j11'
            if any(not h[5] for h in all_hits):
                issues.add('invalid_basis')
            if status == 'unresolved':
                issues.add('median_gap')
            roadside = assets.hits(ctr - np.r_[n * (width + 0.55), 0.0], t, 1.6)
            verge = next((h[1] for h in roadside if h[3] > 0.8 and h[5]), 'none')
            if verge == 'verge':
                verge = 'inferred'
            if (
                sp.cls == 'motorway'
                and not sp.link
                and sp.oneway
                and lanes >= 3
                and verge == 'none'
                and level == 'ground'
            ):
                issues.add('check_outer_shoulder')
            # Search half a French long gap either way. An edge is not a lane
            # separator, and one centre stripe is not a double-sided reserve.
            ink = paint.hits(ctr, t, math.hypot(width + 0.7, 7.0), 2.0)
            visible = [h for h in ink if h[3] > 0.8 and abs((h[7][:2] - ctr[:2]) @ n) <= width + 0.7]
            if any('yellow' in h[2] for h in visible):
                issues.add('yellow_paint')
            marking = 'present' if visible else 'no_local_line'
            if group == 'A' or shared_link or (sp.link and other and group == 'B'):
                offsets = [float((h[7][:2] - ctr[:2]) @ n) for h in visible]

                def missing(offset, tolerance=0.5):
                    return not any(abs(x - offset) <= tolerance for x in offsets)

                if not visible:
                    issues.add('check_paint')
                elif shared_link:
                    if any(missing(d + side * 0.65, 0.3) for side in (-1, 1)):
                        issues.add('check_reserve_stripes')
                elif sp.oneway:
                    if missing(drive / 2.0 - outward):
                        issues.add('check_inside_edge')
                    if missing(-drive / 2.0 - outward):
                        issues.add('check_shoulder_paint')
                    expected = ([0., -4.][:lanes-1] if getattr(sp, 'outside_lane', False) else
                               [drive * (j / lanes - 0.5) - outward for j in range(1, lanes)])
                    if any(missing(offset, 0.6) for offset in expected):
                        issues.add('check_lane_divider')
            decision = next((r for x, y, r in choices if math.hypot(x - ctr[0], y - ctr[1]) < width + 6.0), None)
            if decision:
                issues.update(decision.get('issues', ()))
                if decision['status'] != 'signed':
                    issues.add('sign_' + decision['status'])
            _group(
                result,
                dict(
                    fid=str(fid),
                    ref=list(getattr(sp, 'refs', ())) or (decision or {}).get('ref'),
                    road_class=sp.cls + ('_link' if sp.link else ''),
                    level=level,
                    lanes=int(lanes),
                    width_m=round(float(sp.width), 2),
                    travel_width_m=round(float(drive), 2),
                    outward_m=round(float(outward), 3),
                    oneway=bool(sp.oneway),
                    direction=int(sp.dir or 0),
                    category=group,
                    opposing=str(data[partners[i]][0]) if other else None,
                    profile_m=profile,
                    start=coords[k],
                    end=coords[k + 1],
                    length_m=round(float(ends[k + 1] - ends[k]), 3),
                    status=status,
                    reason=reason,
                    # A geometric clearance screen cannot prove a legal opening.
                    review_exception=status == 'exception' and reason != 'no_protected_layout',
                    barrier=model,
                    mesh=bool(model),
                    collision='none' if status == 'marker_only' else 'structure' if status == 'structure' else 'near_forest' if model else 'unverified',
                    roadside=verge,
                    marking=marking,
                    signage=decision['status'] if decision else 'unassessed',
                    issues=sorted(issues),
                ),
            )
    return result

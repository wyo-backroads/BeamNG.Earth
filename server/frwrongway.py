"""French no-entry signs and inferred guardrail starts at verified exit terminals."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import takewhile
import math

import numpy as np

import dmath
import dnp
import frgore
import geotiles


SIGNATURE = 'fr-ramp-no-entry-1'
LOWER_REACH_M = 28.
ROUTE_M = 1000.
UPHILL_M = (8., 11., 15., 19.)
SETBACK_M = 3.
MODULE_HALF_M = 1.55
DIAMETER = .76
_POINT = np.zeros((1, 6))
_LOCAL = frozenset(('trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street'))


@dataclass(frozen=True)
class Exit:
    terminal: tuple
    path: tuple       # whole source link rows, starting at the downstream end


@dataclass(frozen=True)
class Sign:
    id: str
    centre: tuple
    travel: tuple
    station: float
    bottom: float
    rails: tuple


def _local(spec):
    return (spec is not None and spec.kind == 'paved' and not spec.link
            and spec.cls in _LOCAL and not frgore._mainline(spec))


def _connected(grid, point, roads=()):
    """Exact rendered vertex or a split endpoint snapped within the shared road tolerance."""
    return [*frgore._near_ends(grid, point), *frgore._interior_arms(roads, point)]


def _end_grid(rows):
    grid = defaultdict(list)
    for i, spec, line, _ in rows:
        for first, a, b in ((True, line[0], line[1]), (False, line[-1], line[-2])):
            delta = b[:2]-a[:2]
            length = dnp.norm(delta)
            if length > .02:
                grid[tuple(map(round, a[:2]))].append((i, spec, delta/length, a, first, float(length)))
    return grid


def _uphill_route(lower, rows, grid, mainlines, context_start=None):
    """Trace the legal direction back to a divergence from a continuing motorway."""
    import furniture

    used = set()
    result = []
    current = lower
    distance = 0.
    for _ in range(9):
        used.add(current)
        _, spec, line, _ = rows[current]
        result.append(current)
        path = line[::spec.dir]
        length = float(furniture._arclen(path)[-1])
        distance += length
        if distance > ROUTE_M or length < .5:
            break
        start = path[0]
        heading = path[1, :2]-start[:2]
        heading /= max(dnp.norm(heading), .01)
        nearby = frgore._near_ends(grid, start)
        main = [a for a in nearby if frgore._mainline(a[1])]
        if not any(furniture._outbound(a) for a in main) or all(furniture._outbound(a) for a in main):
            main.extend(frgore._interior_arms(mainlines, start))
        incoming = [a for a in main if not furniture._outbound(a) and dnp.dot(-a[2], heading) > .34]
        used_context = context_start is not None and any(i >= context_start for i in result)
        if any(dnp.dot(a[2], -b[2]) >= .76
               and (context_start is None or used_context or max(a[0], b[0]) >= context_start)
               for a in main if furniture._outbound(a) for b in incoming):
            return tuple(result)
        predecessors = {a[0] for a in nearby if a[0] not in used and frgore._link(a[1])
                        and not furniture._outbound(a) and dnp.dot(-a[2], heading) >= .55}
        if len(predecessors) != 1:
            break
        current, = predecessors
    return ()


def prepare(roads, box, country_at, topology=None):
    """Verify local ends, using already loaded ground-road topology to follow long links."""
    import furniture

    x0, y0, x1, y1 = box
    lower = []
    for i, (_, spec, line, _) in enumerate(roads):
        if not frgore._link(spec) or len(line) < 2:
            continue
        end = line[-1 if spec.dir > 0 else 0]
        if (x0-LOWER_REACH_M <= end[0] < x1+LOWER_REACH_M and y0-LOWER_REACH_M <= end[1] < y1+LOWER_REACH_M
                and country_at(*end) == 'FR'):
            lower.append((i, end))
    if not lower:
        return []
    relevant = [(i, spec, line, lon) for i, (_, spec, line, lon) in enumerate(roads) if len(line) >= 2
                and (frgore._link(spec) or frgore._mainline(spec) or _local(spec))]
    main = [r for r in relevant if frgore._mainline(r[1])]
    local = [r for r in relevant if _local(r[1])]
    grid = _end_grid(relevant)
    result, unresolved = [], []
    for i, end in lower:
        near = _connected(grid, end, local)
        if any(a[0] != i and frgore._link(a[1]) and furniture._outbound(a) for a in near):
            continue
        outlets = [a for a in near if _local(a[1])]
        if not (any(not a[1].oneway or furniture._outbound(a) for a in outlets)
                and any(not a[1].oneway or not furniture._outbound(a) for a in outlets)):
            continue
        if path := _uphill_route(i, roads, grid, main):
            result.append((i, Exit(tuple(end), tuple(roads[j][:3] for j in path))))
        else:
            unresolved.append((i, end))
    if unresolved and topology is not None:
        # These ground-only source roads extend connectivity, and never supply mount elevations or rail geometry.
        extra = topology([end for _, end in unresolved])
        if extra:
            flat = [(fid, sp, np.c_[line[:, :2], np.zeros(len(line))], lon) for fid, sp, line, lon in roads]
            flat.extend(extra)
            members = [(i, sp, line, lon) for i, (_, sp, line, lon) in enumerate(flat)
                       if len(line) >= 2 and (frgore._link(sp) or frgore._mainline(sp))]
            grid = _end_grid(members)
            main = [r for r in members if frgore._mainline(r[1])]
            for i, end in unresolved:
                if path := _uphill_route(i, flat, grid, main, context_start=len(roads)):
                    path = takewhile(lambda j: j < len(roads), path)
                    result.append((i, Exit(tuple(end), tuple(roads[j][:3] for j in path))))
    return [record for _, record in sorted(result, key=lambda item: (str(roads[item[0]][0]), *item[1].terminal[:2]))]


def _stations(path):
    """Sections measured from the lower end into the ramp, opposite legal travel."""
    import furniture

    start, parts, before = 0., [], None
    for fid, spec, line in path:
        directed = line[::-spec.dir]
        if before is not None:
            start += float(dnp.norm(directed[0, :2]-before))
        length = float(furniture._arclen(directed)[-1])
        parts.append((start, start+length, fid, spec, line, directed))
        start += length
        if start > max(UPHILL_M)+SETBACK_M+MODULE_HALF_M:
            break
        before = directed[-1, :2]
    return parts


def _reserve(parts, station, side):
    import euguardrails

    cutoff = station+SETBACK_M+MODULE_HALF_M
    out = []
    for start, end, fid, spec, line, _ in parts:
        distance = min(cutoff, end)-start
        if distance <= 0.:
            break
        length = end-start
        forward = spec.dir < 0
        low, high = (0., distance) if forward else (length-distance, length)
        out.append(frgore.RailStart(euguardrails.road_key(fid, line), side if forward else -side,
                                   low, high, forward, cutoff < end))
    return tuple(out)


def plan(roads, box, country_at, ground=None, decks=(), mapped=(), obstacles=None,
         *, prepared=None, widened=(), candidate_clear=None):
    """Fit visible faces first. A rejected mount leaves every guardrail in place."""
    import euguardrails
    import furniture

    exits = prepare(roads, box, country_at) if prepared is None else prepared
    if not exits:
        return []
    pavement = furniture.RoadClearance([(sp.width/2, line) for _, sp, line, _ in roads]+list(widened), bounds=box)._fast
    barriers = euguardrails._rail_segments(mapped)
    accepted = []
    x0, y0, x1, y1 = box
    reach = frgore.MAPPED_CONTEXT_M-1.75
    for exit in exits:
        parts = _stations(exit.path)
        mouth = np.asarray(exit.terminal)
        ramp_id = exit.path[0][0]
        for side in (-1, 1):
            selected = None
            for station in UPHILL_M:
                piece = next((p for p in parts if p[0] <= station < p[1]), None)
                if piece is None or parts[-1][1]-station < SETBACK_M+2.:
                    continue
                start, _, _, spec, _, line = piece
                (at,), (travel,) = furniture._at(line, np.array([station-start]))
                axis = np.array([-travel[1], travel[0]])
                eye = mouth[:2]-(travel*5.)
                yaw = dmath.atan2(travel[1], travel[0])
                for edge in (1.05, 1.65, 2.45, 3.15):
                    q = at[:2]+side*axis*(spec.width/2+edge)
                    if (not (x0-reach <= q[0] <= x1+reach and y0-reach <= q[1] <= y1+reach)
                            or not pavement.clear(q[0], q[1], at[2], yaw, _POINT, .49, 0.)
                            or any(furniture._seg_dist_min(q, np.asarray(p)[:, :2]) < half+.68 for p, half in decks)
                            or euguardrails._near_barrier(q, barriers, .52)
                            or obstacles is not None and not obstacles.post(q, travel, DIAMETER, [eye])
                            or candidate_clear is not None and not candidate_clear(q)
                            or any(dnp.norm(q-np.asarray(other.centre[:2])) < 1.6 for other in accepted)):
                        continue
                    z = at[2] if ground is None else float(np.asarray(ground(q[:1], q[1:])).ravel()[0])
                    if not math.isfinite(z) or abs(z-at[2]) > 1.35 or country_at(*q, z) != 'FR':
                        continue
                    selected = Sign(f'{ramp_id}/B1/{side}', (*map(float, q), float(z)), tuple(map(float, travel)),
                                    station, max(float(z), float(at[2]))+1.45, _reserve(parts, station, side))
                    break
                if selected is not None:
                    accepted.append(selected)
                    break
    return accepted


def draw(mesh, signs, box):
    """Render owned B1 discs and return standard regional sign records."""
    from frroadmesh import BOARD_FACE_Y
    import signmesh as sm

    records = []
    for sign in signs:
        if not geotiles.box_owns(box, *sign.centre[:2]):
            continue
        mesh.transform(sign.centre, sign.travel)
        centre = sign.bottom-sign.centre[2]+DIAMETER/2.
        radius = DIAMETER/2.
        front, back = [], []
        for i in range(32):
            angle = i*math.tau/32.
            x, z = radius*dmath.cos(angle), centre+radius*dmath.sin(angle)
            front.append((x, BOARD_FACE_Y, z))
            back.append((x, .025, z))
        mesh.face(sm.RED, front)
        mesh.face(sm.METAL, back[::-1])
        for i, a in enumerate(front):
            j = (i+1) % len(front)
            mesh.face(sm.METAL, [a, back[i], back[j], front[j]])
        mesh.rect(sm.print_ink(sm.WHITE), DIAMETER*.74, DIAMETER*.23, centre, BOARD_FACE_Y-sm.PRINT_GAP_M, .01)
        high, low = centre+radius-.04, -.16
        mesh.box(sm.METAL, (0., .063, (high+low)/2.), (.037, .042, (high-low)/2.))
        records.append(dict(id=sign.id, kind='fr_no_entry', pos=list(sign.centre), into=list(sign.travel),
                            station_m=sign.station))
    return records

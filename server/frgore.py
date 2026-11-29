"""French J14a beacons from connected motorway diverges, independent of labels.

The fork tile owns the beacon. Connected pieces of the slip road and main
carriageway can extend the search to the first usable gap downstream. Nearby
tiles use the same geometry to leave room for the beacon in estimated rails.
"""

from dataclasses import dataclass
import math
import numpy as np
import dmath
import dnp
import geotiles

MODELS = (("fr_j14a", 1.0, 1.70), ("fr_j14a_small", 0.5, 1.20))  # group, radius, height (m)
SEARCH_M = 150.0
EDGE_PAD_M = 1.35
RAIL_SETBACK_M = 3.0
CONTEXT_M = SEARCH_M + 12.0  # the marker search, rail setback and first module beyond a tile seam


@dataclass(frozen=True)
class GorePlan:
    junction: tuple
    row: tuple
    rail_keys: frozenset
    rail_line: np.ndarray
    rail_start_m: float


def _mainline(spec):
    return (
        spec.oneway
        and spec.dir
        and not spec.link
        and (
            spec.cls == "motorway"
            or (spec.cls == "trunk" and not spec.urban and (spec.kmh or 0) >= 90)
        )
    )


def _link(spec):
    return spec.link and spec.cls in {"motorway", "trunk"} and spec.oneway and spec.dir


def _interior_arms(mainlines, junction):
    """The exit connector may be a vertex inside an unsplit through road."""
    for key, spec, line, _ in mainlines:
        if len(line) < 3:
            continue
        offsets = line[1:-1] - junction
        close = (dnp.norm(offsets[:, :2], axis=1) <= 1.0) & (abs(offsets[:, 2]) <= 1.2)
        for index in np.flatnonzero(close) + 1:
            for neighbor, start in ((index - 1, False), (index + 1, True)):
                direction = line[neighbor, :2] - line[index, :2]
                length = float(dnp.norm(direction))
                if length > 1e-3:
                    yield (key, spec, direction / length, line[index], start, length)


def _near_ends(ends, point):
    x, y = map(round, point[:2])
    return [arm for xx in range(x - 2, x + 3) for yy in range(y - 2, y + 3)
            for arm in ends.get((xx, yy), ())
            if dnp.norm(arm[3][:2] - point[:2]) <= 1.45 and abs(arm[3][2] - point[2]) <= 1.2]


def _follow(arm, lines, ends, eligible):
    import furniture as f

    parts = []
    ids = []
    length = 0.
    for _ in range(12):
        key, _, _, start, forward, _ = arm
        line = lines[key] if forward else lines[key][::-1]
        # A motorway connector can be an interior vertex of its through road.
        index = int(np.argmin(dnp.norm(line - start, axis=1)))
        line = line[index:]
        if len(line) < 2:
            break
        ids.append(key)
        if parts and dnp.norm(parts[-1][-1] - line[0]) < .01:
            parts.append(line[1:])
        else:
            parts.append(line)
        length += f._arclen(line)[-1]
        if length >= SEARCH_M + 25.:
            break
        delta = line[-1, :2] - line[-2, :2]
        delta /= max(dnp.norm(delta), .001)
        next_arms = [a for a in _near_ends(ends, line[-1]) if a[0] not in ids
                     and eligible(a[1]) and f._outbound(a) and float(dnp.matmul(a[2], delta)) > .72]
        if len(next_arms) != 1:
            break
        arm = next_arms[0]
    return ids, np.concatenate(parts)


def _forks(ends, mainlines, box, country_at):
    import furniture as f

    x0, y0, x1, y1 = box
    for _, arms in sorted(ends.items()):
        for branch in arms:
            is_link = _link(branch[1])
            if not (is_link or _mainline(branch[1])) or not f._outbound(branch):
                continue
            c = branch[3]
            if not (x0 - CONTEXT_M <= c[0] <= x1 + CONTEXT_M and y0 - CONTEXT_M <= c[1] <= y1 + CONTEXT_M):
                continue
            close = _near_ends(ends, c)
            if any(not (_mainline(a[1]) or _link(a[1])) for a in close):
                continue              # no gore at a surface junction with a crossing approach
            mains = [a for a in close if _mainline(a[1])]
            if not any(f._outbound(a) for a in mains) or all(f._outbound(a) for a in mains):
                mains.extend(_interior_arms(mainlines, c))
            incoming = [a for a in mains if not f._outbound(a)]
            outgoing = [a for a in mains if f._outbound(a)]
            if not incoming or not outgoing:
                continue
            main = max(outgoing, key=lambda a: (max(dnp.matmul(a[2], -b[2]) for b in incoming), -a[0]))
            if main[0] == branch[0] or dnp.matmul(main[2], branch[2]) <= .4:
                continue
            if not any(dnp.matmul(main[2], -b[2]) > .7 for b in incoming) or country_at(*c) != "FR":
                continue
            if not is_link and (len(incoming) != 1 or main[1].cls != "motorway" or branch[1].cls != "motorway"):
                continue              # both paths must be motorway for an unsigned mainline fork
            yield branch, main, is_link


def prepare(roads, box, country_at):
    """Find the directed junctions before asking for distant mapped guardrails."""
    if not any(_link(sp) for _, sp, _, _ in roads) and sum(_mainline(sp) for _, sp, _, _ in roads) < 2:
        return None
    import furniture as f

    # Give each part its own key: a feature can have several disconnected lines.
    ordered = sorted(
        (r for r in roads if len(r[2]) >= 2 and r[1].kind == "paved"),
        key=lambda r: (str(r[0]), tuple(np.round(r[2][0][:2], 3))),
    )
    indexed = [(i, sp, np.asarray(line, dtype=float), lon) for i, (_, sp, line, lon) in enumerate(ordered, 1)]
    ends = f._arms(indexed)
    mainlines = [row for row in indexed if _mainline(row[1])]
    forks = list(_forks(ends, mainlines, box, country_at))
    return (ordered, indexed, ends, forks) if forks else None


def plan(frame, roads, box, country_at, ground=None, decks=(), guardrails=(), obstacles=None,
         *, candidate_clear=None, pavement_rings=(), prepared=None):
    """Resolve marker and inner estimated-rail start before any guessed rail is added."""
    if frame is None:
        return []
    if prepared is None:
        prepared = prepare(roads, box, country_at)
    if prepared is None:
        return []
    import furniture as f
    import exitsigns
    import euguardrails
    import signplacement
    import signroads

    ordered, indexed, ends, forks = prepared
    lines = {i: line for i, _, line, _ in indexed}
    barriers = euguardrails._rail_segments(guardrails)
    polygons = exitsigns._outlines([(str(i), sp, p, sp.width) for i, sp, p, _ in indexed])
    drawn_pavement = signplacement.Context(pavement_rings)
    result = []
    used = []
    for branch, main, is_link in forks:
        c = branch[3]
        branch_ids, line = _follow(branch, lines, ends, lambda sp: (_link(sp) if is_link else _mainline(sp))
                                   and sp.cls == branch[1].cls)
        main_ids, through = _follow(main, lines, ends, lambda sp: _mainline(sp) and sp.cls == main[1].cls)
        if set(main_ids).intersection(branch_ids):
            continue              # the same route was rediscovered after a connector rejoined
        travel = main[2]
        ahead, _ = f._at(line, np.array([25., 45., 70., 95., 125.]))
        stations = f._project(through, ahead[:, :2])
        reference, vectors = f._at(through, stations)
        offsets = (ahead[:, :2] - reference[:, :2]) * np.c_[vectors[:, 1], -vectors[:, 0]]
        displacements = offsets.sum(1)
        departures = displacements[abs(displacements) > 1.2]
        if not len(departures):
            continue
        side = 1 if departures[0] > 0 else -1
        extra = {"ramp_id": branch[0], "ramp_ids": branch_ids, "main_ids": main_ids, "side": side}
        # _compute_gore expects a link opposite the through arm. The label here is local to this geometry search.
        branch_set = set(branch_ids)
        fork_ids = branch_set.union(main_ids)
        fork_pavement = [(f"osm:w{i}:0", signroads.spec(sp, link=i in branch_set), p, sp.width)
                         for i, sp, p, _ in indexed if i in fork_ids]
        approach = np.array([c[:2] - travel * 30.0, c[:2]])
        best = None
        for group, radius, height in MODELS:
            def clear(q):
                if not exitsigns._clear(q, radius + EDGE_PAD_M, polygons):
                    return False
                if not drawn_pavement.clear(q, radius + EDGE_PAD_M):
                    return False
                if any(f._seg_dist_min(q, np.asarray(p)[:, :2]) < half + radius + .55 for p, half in decks):
                    return False
                if euguardrails._near_barrier(q, barriers, radius + .55):
                    return False
                if obstacles is not None and not obstacles.clear(q, radius + .30):
                    return False
                return (country_at(float(q[0]), float(q[1]), float(c[2])) == "FR"
                        and all(dnp.norm(q - p) >= 8. for p in used)
                        and (candidate_clear is None or candidate_clear(q)))

            hit = exitsigns._compute_gore(
                extra, approach, line[:, :2], fork_pavement, {}, 2 * radius, max_distance=SEARCH_M,
                clearance=EDGE_PAD_M, candidate_clear=clear,
            )
            if hit is None:
                continue
            _, at, direction, q = hit
            best = group, radius, height, at, direction, q
            break
        if best is None:
            continue
        group, radius, height, at, direction, q = best
        z = at[2] if ground is None else float(np.asarray(ground(q[:1], q[1:])).ravel()[0])
        if not math.isfinite(z):
            continue
        yaw = math.degrees(dmath.atan2(-direction[0], direction[1]))
        # France drives on the right. Only the right verge facing into this gore may be an estimated rail.
        rail_ids, rail_line = (main_ids, through) if side > 0 else (branch_ids, line)
        rail_keys = frozenset(euguardrails.road_key(ordered[i - 1][0], lines[i]) for i in rail_ids)
        rail_start = float(f._project(rail_line, q[None, :])[0]) + radius + RAIL_SETBACK_M
        row = group, float(q[0]), float(q[1]), float(z), yaw, 1.0, height, 0.0
        result.append(GorePlan(tuple(c[:2]), row, rail_keys, rail_line, rail_start))
        used.append(q)
    return result


def owned_rows(plans, box):
    return [list(item.row) for item in plans if geotiles.box_owns(box, *item.junction)]


def place(frame, roads, box, country_at, ground=None, decks=(), guardrails=(), obstacles=None):
    return owned_rows(plan(frame, roads, box, country_at, ground, decks, guardrails, obstacles), box)

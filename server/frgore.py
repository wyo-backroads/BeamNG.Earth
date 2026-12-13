"""Static French J14a markers at realized, directed motorway diverges."""

from dataclasses import dataclass
import math

import numpy as np

import dmath
import dnp
import geotiles

MODELS = (("fr_j14a", 1.0, 1.70), ("fr_j14a_small", 0.5, 1.20))  # group, radius and height (m)
# IISR 1, art. 9-2 I/J. One low-detail prop per station, no rigid collision.
J11 = ("fr_j11", .08, .75)
J12 = ("fr_j12", .08, .75)
COMPANION = J12
SEARCH_M = 150.0
EDGE_PAD_M = 1.35
RAIL_SETBACK_M = 3.0
MAPPED_CONTEXT_M = 46.0  # marker overhang plus its clearance and the ends of mapped rail modules
_CLASSES = {"motorway", "trunk", "primary", "secondary"}
_POINT = np.zeros((1, 6), np.float64)


@dataclass(frozen=True)
class ArmPiece:
    key: int
    line: np.ndarray         # the bounded part of a source line, oriented with traffic
    first: float             # start measured along the whole source line, in the travel direction
    whole: float             # full source line length
    offset: float            # start measured along the bounded assembled path
    forward: bool


@dataclass(frozen=True)
class RailStart:
    key: tuple               # same identity as euguardrails.road_key
    side: int                # side relative to source geometry (+1 left)
    low: float
    high: float
    forward: bool
    terminal: bool


@dataclass(frozen=True)
class GorePlan:
    junction: tuple
    row: tuple
    main_ids: tuple
    branch_ids: tuple
    through: np.ndarray
    branch: np.ndarray
    rails: tuple
    posts: tuple = ()


def _mainline(spec):
    if not (spec is not None and spec.kind == "paved" and spec.oneway and spec.dir and not spec.link):
        return False
    if spec.cls == "motorway":
        return True
    import roads
    kmh = spec.kmh or 0.
    if roads.has_sidewalks(spec):
        return False
    if spec.cls == "trunk":
        return kmh >= 80. or (not spec.urban and bool(spec.median))
    return spec.cls in {"primary", "secondary"} and bool(spec.median) and kmh >= (80. if spec.urban else 70.)


def _link(spec):
    return (spec is not None and spec.kind == "paved" and spec.link and spec.oneway and spec.dir
            and spec.cls in _CLASSES)


def _near_ends(ends, point):
    x, y = map(round, point[:2])
    return [arm for xx in range(x - 2, x + 3) for yy in range(y - 2, y + 3)
            for arm in ends.get((xx, yy), ())
            if dnp.norm(arm[3][:2] - point[:2]) <= 1.45 and abs(arm[3][2] - point[2]) <= 1.2]


def _interior_arms(mainlines, junction):
    """An exit may attach to an internal vertex of its unsplit main carriageway."""
    for key, spec, line, _ in mainlines:
        if len(line) < 3:
            continue
        offsets = line[1:-1] - junction
        close = (dnp.norm(offsets[:, :2], axis=1) <= 1.) & (abs(offsets[:, 2]) <= 1.2)
        for index in np.flatnonzero(close) + 1:
            for neighbor, start in ((index - 1, False), (index + 1, True)):
                d = line[neighbor, :2] - line[index, :2]
                length = float(dnp.norm(d))
                if length > .001:
                    yield key, spec, d / length, line[index], start, length


def prepare(roads, box, country_at):
    """Index just related highway arms, independent of route labels or external data."""
    import furniture as f
    from roads import NEAR_M

    candidates = [r for r in roads if len(r[2]) >= 2 and (_mainline(r[1]) or _link(r[1]))]
    if len(candidates) < 2 or (len(candidates) == 2 and not any(_link(r[1]) for r in candidates)):
        return None
    ordered = sorted(candidates, key=lambda r: (str(r[0]), tuple(r[2][0, :2])))
    indexed = [(i, sp, np.asarray(line, float), lon) for i, (_, sp, line, lon) in enumerate(ordered, 1)]
    mainlines = [r for r in indexed if _mainline(r[1])]
    if not mainlines:
        return None
    ends = f._arms(indexed)
    x0, y0, x1, y1 = box
    forks = []
    for _, arms in sorted(ends.items()):
        for branch in arms:
            if not f._outbound(branch):
                continue
            is_link = _link(branch[1])
            c = branch[3]
            if not (x0 - NEAR_M <= c[0] <= x1 + NEAR_M and y0 - NEAR_M <= c[1] <= y1 + NEAR_M):
                continue
            nearby = _near_ends(ends, c)
            mains = [a for a in nearby if _mainline(a[1])]
            if is_link and (not any(f._outbound(a) for a in mains) or all(f._outbound(a) for a in mains)):
                mains.extend(_interior_arms(mainlines, c))
            incoming = [a for a in mains if not f._outbound(a)]
            outgoing = [a for a in mains if f._outbound(a)]
            if not incoming or not outgoing or (not is_link and len(incoming) != 1):
                continue
            main = max(outgoing, key=lambda a: (max(dnp.matmul(a[2], -b[2]) for b in incoming), -a[0]))
            if branch[0] == main[0] or dnp.matmul(main[2], branch[2]) <= .4:
                continue
            if not any(dnp.matmul(main[2], -b[2]) > .7 for b in incoming) or country_at(*c) != "FR":
                continue
            forks.append((branch, main, is_link))
    return (ordered, indexed, ends, forks) if forks else None


def _follow(arm, lines, ends, eligible):
    """Collect a bounded, unambiguous chain and retain its original road stations."""
    import furniture as f

    pieces, parts, used = [], [], set()
    length = 0.
    for _ in range(12):
        key, _, _, start, forward, _ = arm
        line = lines[key] if forward else lines[key][::-1]
        index = 0 if np.array_equal(line[0], start) else int(np.argmin(dnp.norm(line - start, axis=1)))
        arc = f._arclen(line)
        tail = line[index:]
        if len(tail) < 2:
            break
        gap = float(dnp.norm(parts[-1][-1, :2] - tail[0, :2])) if parts else 0.
        length += gap
        limit = SEARCH_M + 12. - length
        if limit <= .01:
            break
        span = arc[-1] - arc[index]
        if span > limit:
            end, _ = f._at(line, np.array([arc[index] + limit]))
            stop = int(np.searchsorted(arc, arc[index] + limit, side="left"))
            tail = np.vstack((line[index:stop], end))
        pieces.append(ArmPiece(key, tail, float(arc[index]), float(arc[-1]), length, forward))
        parts.append(tail[1:] if parts and gap == 0. else tail)
        used.add(key)
        if span >= limit:
            break
        length += span
        delta = line[-1, :2] - line[-2, :2]
        delta /= max(dnp.norm(delta), .001)
        next_arms = [a for a in _near_ends(ends, line[-1]) if a[0] not in used and eligible(a[1])
                     and f._outbound(a) and dnp.matmul(a[2], delta) > .72]
        if len(next_arms) != 1:
            break
        arm = next_arms[0]
    return (pieces, np.concatenate(parts)) if parts else ((), np.empty((0, 3)))


def _rail_starts(pieces, path, marker, radius, side, ordered, lines):
    import euguardrails
    import furniture as f

    cutoff = float(f._project(path, marker[None, :])[0]) + radius + RAIL_SETBACK_M + 1.5
    result = []
    for piece in pieces:
        length = f._arclen(piece.line)[-1]
        stop = cutoff - piece.offset
        if stop <= 0.:
            break
        first = piece.first
        last = first + min(stop, length)
        if not piece.forward:
            first, last = piece.whole - last, piece.whole - first
        fid = ordered[piece.key - 1][0]
        key = euguardrails.road_key(fid, lines[piece.key])
        result.append(RailStart(key, -side if piece.forward else side, first, last, piece.forward, stop < length))
    return result


def _companion_posts(frame, point, direction, radius, through, branch, clear, cover_fn, ground, z, yaw):
    if cover_fn is None:
        return ()
    import furniture as f

    group, post_r, height = COMPANION
    offsets = radius + np.array([.60, 1.38, 2.16])
    points = point + offsets[:, None] * direction
    for path in (through, branch):
        progress = f._project(path, np.vstack((point, points)))
        delta = progress[1:] - progress[0]
        points = points[(delta > post_r) & (delta + post_r < radius + RAIL_SETBACK_M)]
    points = np.asarray([p for p in points if clear(p, post_r)], np.float64)
    if len(points) < 2:
        return ()
    samples = points[:, None, :] + post_r * np.array([[0., 0.], [0., 1.], [0., -1.], [1., 0.], [-1., 0.]])
    lat, lon, _ = frame.enu_to_geodetic(*samples.reshape(-1, 2).T, 0.)
    md = getattr(getattr(cover_fn, "__self__", None), "md", None)
    if md is not None:
        import mapcells
        from surface import warp

        if not all(md.has(key, "landcover") for key in mapcells.cells_for_points(*warp(lat, lon))):
            return ()
    try:
        cls, complete = cover_fn(lat, lon, fetch=False)
    except (TypeError, ValueError):
        return ()
    if not complete:
        return ()
    points = points[~np.isin(cls, (0, 80, 90, 95)).reshape(-1, 5).any(axis=1)]
    if len(points) < 2:
        return ()
    heights = np.full(len(points), z) if ground is None else np.asarray(ground(*points.T)).ravel()
    rows = [(group, float(x), float(y), float(h), yaw, 1., height, 0.)
            for (x, y), h in zip(points, heights) if math.isfinite(h)]
    return tuple(rows) if len(rows) >= 2 else ()


def plan(frame, roads, box, country_at, ground=None, decks=(), guardrails=(), obstacles=None,
         *, prepared=None, candidate_clear=None, widened=(), cover_fn=None):
    """Resolve markers against mapped scenery, before reserving estimated-rail starts."""
    if frame is None:
        return []
    prepared = prepare(roads, box, country_at) if prepared is None else prepared
    if prepared is None:
        return []
    import euguardrails
    import exitsigns
    import furniture as f
    import signroads

    ordered, indexed, ends, forks = prepared
    lines = {i: line for i, _, line, _ in indexed}
    result, used = [], []
    barriers = euguardrails._rail_segments(guardrails)
    ground_roads = [(sp.width / 2., line[:, :2]) for _, sp, line, _ in roads if sp is not None and len(line) >= 2]
    pavement = f.RoadClearance(ground_roads + list(widened), bounds=box)._fast
    x0, y0, x1, y1 = box
    for branch, main, linked in forks:
        c = branch[3]
        branch_pieces, branch_line = _follow(branch, lines, ends, _link if linked else _mainline)
        main_pieces, through = _follow(main, lines, ends, _mainline)
        if len(branch_line) < 2 or len(through) < 2:
            continue
        branch_ids = tuple(p.key for p in branch_pieces)
        main_ids = tuple(p.key for p in main_pieces)
        if set(main_ids).intersection(branch_ids):
            continue
        ahead, _ = f._at(branch_line, np.array([25., 45., 70., 95., 125.]))
        reference, vectors = f._at(through, f._project(through, ahead[:, :2]))
        offset = ((ahead[:, :2] - reference[:, :2]) * np.c_[vectors[:, 1], -vectors[:, 0]]).sum(1)
        departed = offset[abs(offset) > 1.2]
        if not len(departed):
            continue
        side = 1 if departed[0] > 0 else -1
        pavements = []
        for piece in (*branch_pieces, *main_pieces):
            sp = indexed[piece.key - 1][1]._replace(dir=1)
            pavements.append((f"osm:w{piece.key}:0", signroads.spec(sp, link=piece.key in branch_ids), piece.line, sp.width))
        extra = {"ramp_id": branch[0], "ramp_ids": branch_ids, "main_ids": main_ids, "side": side,
                 "main_tags": {"highway": main[1].cls, "expressway": "yes", "oneway": "yes"}}
        approach = np.array([c[:2] - main[2] * 30., c[:2]])
        for group, radius, height in MODELS:
            reach = MAPPED_CONTEXT_M - radius - EDGE_PAD_M - 1.5

            def clear(q, radius=radius):
                # The full beacon and the mapped modules it can touch must be in the tile's checked neighbourhood.
                if not (x0 - reach <= q[0] <= x1 + reach and y0 - reach <= q[1] <= y1 + reach):
                    return False
                if not pavement.clear(q[0], q[1], c[2], 0., _POINT, radius + EDGE_PAD_M, 0.):
                    return False
                if any(f._seg_dist_min(q, np.asarray(p)[:, :2]) < half + radius + .55 for p, half in decks):
                    return False
                if euguardrails._near_barrier(q, barriers, radius + .55):
                    return False
                if obstacles is not None and not obstacles.clear(q, radius + .30):
                    return False
                return (all(dnp.norm(q - p) >= 8. for p in used) and country_at(q[0], q[1], c[2]) == "FR"
                        and (candidate_clear is None or candidate_clear(q)))

            hit = exitsigns._compute_gore(extra, approach, branch_line[:, :2], pavements, {}, 2 * radius,
                                           max_distance=SEARCH_M, clearance=EDGE_PAD_M, candidate_clear=clear)
            if hit is None:
                continue
            _, at, direction, q = hit
            z = at[2] if ground is None else float(np.asarray(ground(q[:1], q[1:])).ravel()[0])
            if not math.isfinite(z):
                continue
            rails = _rail_starts(main_pieces, through, q, radius, side, ordered, lines)
            rails.extend(_rail_starts(branch_pieces, branch_line, q, radius, -side, ordered, lines))
            yaw = math.degrees(dmath.atan2(-direction[0], direction[1]))
            row = (group, float(q[0]), float(q[1]), float(z), yaw, 1., height, 0.)
            posts = (_companion_posts(frame, q, direction, radius, through, branch_line, clear, cover_fn, ground, z, yaw)
                     if cover_fn is not None and geotiles.box_owns(box, *c[:2]) else ())
            result.append(GorePlan(tuple(c[:2]), row, tuple(ordered[i-1][0] for i in main_ids),
                                   tuple(ordered[i-1][0] for i in branch_ids), through, branch_line, tuple(rails), posts))
            used.append(q)
            break
    return result


def owned_rows(plans, box):
    return [list(row) for p in plans if geotiles.box_owns(box, *p.junction) for row in (p.row, *p.posts)]


def place(frame, roads, box, country_at, ground=None, decks=(), guardrails=(), obstacles=None):
    return owned_rows(plan(frame, roads, box, country_at, ground, decks, guardrails, obstacles), box)


def flexible_sites(ids, support, widths, hatch, outward, out):
    '''Use only complete ground chevrons accepted by the pavement sampler.
    The two painted edges meet at the narrow end. A link travelling away
    from that end is a divergence. A merge gets white guides only.
    '''
    import franceroads as fr
    import rampmerges

    # Do not guess a source section on either side of a partial deck.
    if len(support) != 2:
        return
    (_, main, axis, _), (_, ramp, arm, _) = support
    if not (main.oneway and main.dir and fr.freeway_link(ramp) and ramp.dir):
        return
    # French chevrons stop 2u before a 3u solid channel. Stand 50 cm
    # beyond that channel, inside the painted hatched zone.
    a, _, b = hatch
    width = dnp.norm(a[:2]-b[:2])
    if width < .90:
        return
    point = b + (a-b) * ((.50 - 3.5*fr.unit(main)) / width)
    tangents = []
    for line, sp in ((axis, main), (arm, ramp)):
        at, near, tangent, _, dist = rampmerges.project(line, point)
        w = widths[id(line)]
        if np.ndim(w):
            w = dnp.interp(at, fr.stations(line), w)[0]
        if dist[0] < w/2. - fr.edge_inset(sp) + .35 or abs(near[0, 2]-point[2]) > .45:
            return
        tangents.append(tangent[0] * sp.dir)
    if dnp.dot(*tangents) < .76:
        return
    diverges = dnp.dot(tangents[1], outward) > 0.
    out.append((ids, J12 if diverges else J11, point))


def flexible_rows(sites, roads, box, country_at, ground, decks=(), guardrails=(), obstacles=None,
                  candidate_clear=None, plans=()):
    '''Per-tile ownership at the actual post. Reuse the J14 clearance pass
    and final terrain. Flexible visual guides never displace restraints.
    '''
    if not sites:
        return []
    import euguardrails
    import furniture

    barriers = euguardrails._rail_segments(guardrails)
    rows, used = [], [np.asarray(p.row[1:3]) for p in plans]
    nearby = [(fid, sp.width/2., line[:, :2]) for fid, sp, line, _ in roads if sp and len(line) >= 2]
    for ids, (group, radius, height), point in sites:
        x, y, h = point
        q = point[:2]
        if not geotiles.box_owns(box, x, y) or country_at(x, y, h) != 'FR':
            continue
        if any(dnp.norm(q-p) < 2. for p in used):
            continue
        if any(fid not in ids and furniture._seg_dist_min(q, line) < edge+.5 for fid, edge, line in nearby):
            continue
        if any(furniture._seg_dist_min(q, np.asarray(line)[:, :2]) < np.max(half)+.5 for line, half in decks):
            continue
        if (euguardrails._near_barrier(q, barriers, radius+.65) or
                (obstacles is not None and not obstacles.clear(q, radius+.30)) or
                (candidate_clear is not None and not candidate_clear(q))):
            continue
        used.append(q)
        rows.append([group, float(x), float(y), float(h), 0., 1., height, 0.])
    if rows and ground is not None:
        xy = np.asarray([r[1:3] for r in rows])
        for r, z in zip(rows, np.asarray(ground(*xy.T)).ravel()):
            r[3] = float(z)
    return [r for r in rows if math.isfinite(r[3])]

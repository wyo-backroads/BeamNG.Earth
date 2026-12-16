"""Guard rails along a rural road's edge where the ground falls away beside it (GitHub #1063: Trollstigen's hairpins and
Ørnevegen above Geiranger had no barrier on the drop side; a car could be driven off the edge). OpenStreetMap maps
few roadside rails outside some countries (guardrails.py draws the mapped ones), so where none is mapped a rule puts
the stock steel rail along a paved rural road wherever the ground DROP_REACH_M beyond the rail lies DROP_M or more
below the road: a high fill, a cliff, a hillside road's valley side. Roadside practice warrants one about there
(AASHTO's Roadside Design Guide and EN 1317's national guides: an embankment of about 3 m steeper than 1:3).

Runs: a station every MODULE_STEP_M of arc length from the road part's start (the same stations in every tile), a
station warranted where the drop is; gaps of GAP_STATIONS or fewer closed, runs shorter than MIN_STATIONS left out,
each run carried LEAD_STATIONS further at both ends (as a rail starts before the hazard), a cap at each end. No module
on another road's carriageway (a junction opens the rail), near a mapped barrier (it stands for this one), on a deck
(its parapet) or in town (spec.urban). The smooth face is toward the road. Only stations within WINDOW_M of the tile
are looked at, the tile keeps the modules it owns (geotiles.box_owns).

In France the final sampled terrain enables an edge-length lattice with physical end planes. A second drop
test beyond a graded shelf, level-aware access and support checks, and shared steel/stone stations live in
earthfast/droprails.rs. Legacy stations and caps below still apply elsewhere.

BNE_DROP_RAILS=on enables steel rails globally. The French road details also enable them on ordinary rural main
roads with drops. European road details can build low masonry parapets where a supported ledge remains between the
pavement and the drop."""
import hashlib
import math
import os

import numpy as np
import dmath
import dnp

import geotiles

VERSION = "drop-rails-4-french-edge-profiles"
STONE_VERSION = "drop-parapets-1"
CLASSES = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified"}
STONE_CLASSES = {"primary", "secondary", "tertiary", "unclassified"}
OUT_M = 0.75                # m from the carriageway's edge to the rail's line
DROP_M = 3.0                # m the ground falls below the road ...
DROP_REACH_M = (2.0, 4.0, 6.0, 8.0)     # ... at one of these distances beyond the rail
MODULE_STEP_M = 2.8         # guardrails' module step and length
MODULE_LENGTH_M = 3.0
MODULE_HEIGHT_M = 0.9
GAP_STATIONS = 2            # a gap this short (~6 m) in a run is closed
MIN_STATIONS = 4            # a run shorter (~11 m) is left out
LEAD_STATIONS = 2           # stations a run is carried on past its last warranted one, both ends
WINDOW_M = 60.0             # m round the tile whose stations are looked at (more than a run's closing and lead)
CLEAR_M = 0.55              # m a module keeps from another carriageway (euguardrails._clear's margin)
MAPPED_M = 2.5              # m: a mapped barrier this near stands for the rail
G_RAIL, G_START, G_END = 0, 1, 2     # guardrails.GROUPS: Italy's rail and its caps
STONE_OFF_M = 0.85          # m from the carriageway edge to the face
STONE_WIDTH_M = 0.44
STONE_HEIGHT_M = 0.84
STONE_SEGMENT_MAX_M = 4.0


def enabled():
    return os.environ.get("BNE_DROP_RAILS", "off").lower() in {"1", "on", "true"}


def stone_enabled(country):
    if country is None:
        return False
    import euguardrails
    import fences
    return country in euguardrails.PROFILES and euguardrails.enabled() and fences.STONE_ON


def key(country=None):
    """Versions of enabled drop-side treatments in road tiles' revisit keys."""
    import euguardrails

    steel = (VERSION,) if enabled() or (country == 'FR' and euguardrails.enabled()) else ()
    return steel + ((STONE_VERSION,) if stone_enabled(country) else ())


def wanted(spec):
    return (spec is not None and spec.kind == "paved" and spec.cls in CLASSES and not spec.urban
            and float(spec.width) > 0)


def runs(flags, gap=GAP_STATIONS, min_len=MIN_STATIONS, lead=LEAD_STATIONS):
    """Bool array (n,): the stations a rail covers, from flags (n,) bool, the warranted ones. Pure."""
    f = np.asarray(flags, bool).copy()
    n = len(f)
    idx = np.flatnonzero(f)
    for a, b in zip(idx[:-1], idx[1:]):     # close short gaps
        if 1 < b - a <= gap + 1:
            f[a:b] = True
    out = np.zeros(n, bool)
    i = 0
    while i < n:
        if not f[i]:
            i += 1
            continue
        j = i
        while j < n and f[j]:
            j += 1
        if j - i >= min_len:
            out[max(0, i - lead):min(n, j + lead)] = True
        i = j
    return out


def _clear(q, segs, margin):
    """Whether points q (m, 2) are each clear of every carriageway segment of segs (guardrails._road_segments)."""
    if segs is None:
        return np.ones(len(q), bool)
    v = q[:, None, :] - segs["a"][None]
    s = np.clip((v * segs["unit"][None]).sum(2), 0, segs["len"][None])
    d = dnp.norm(v - s[..., None] * segs["unit"][None], axis=2)
    return ~(d < segs["half"][None] + margin).any(1)


def _near(q, a, b, reach):
    """Whether points q (m, 2) are each within reach of one of segments a-b (k, 2)."""
    if not len(a):
        return np.zeros(len(q), bool)
    d = b - a
    t = np.clip(((q[:, None, :] - a[None]) * d[None]).sum(2) / np.maximum((d * d).sum(1), 1e-9)[None], 0, 1)
    return (dnp.norm(q[:, None, :] - (a[None] + t[..., None] * d[None]), axis=2) < reach).any(1)


def _ground(frame, elev, xy):
    """The ground's z (frame metres) at points xy (m, 2)."""
    la, lo, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
    h = np.asarray(elev(la, lo), np.float64).reshape(-1)
    return np.asarray(frame.geodetic_to_enu(la, lo, h)[2], np.float64).reshape(-1)


def _existing_walls(walls):
    """Segments and widths of the solid mapped and inferred walls already planned for the road mesh."""
    samples = []
    for wall in walls:
        if wall.get("rock") or len(wall["base"]) < 2:
            continue
        depth = np.broadcast_to(np.asarray(wall["thick"]), (len(wall["base"]),))
        center = wall["base"] - wall["toward"] * depth[:, None] * 0.5
        samples.append((center[:-1], center[1:], np.maximum(depth[:-1], depth[1:]) * 0.5))
    if not samples:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    return tuple(np.concatenate(columns) for columns in zip(*samples))


def prefer_mapped_parapets(inferred, mapped):
    """Prefer a mapped solid where it physically overlaps an estimated parapet on the same level."""
    if not mapped or not any(wall.get("parapet") for wall in inferred):
        return inferred
    a, b, half = _existing_walls(mapped)
    if not len(a):
        return inferred
    foot_a = np.concatenate([wall["foot"][:-1] for wall in mapped])
    foot_b = np.concatenate([wall["foot"][1:] for wall in mapped])
    axes = b - a
    lengths = dnp.hypot(*axes.T)
    unit = axes / np.maximum(lengths, 1e-9)[:, None]
    out = []
    for wall in inferred:
        if not wall.get("parapet"):
            out.append(wall)
            continue
        p, q, thickness = _existing_walls([wall])
        if not len(p):
            out.append(wall)
            continue
        d = q - p
        tangent = d / np.maximum(dnp.hypot(*d.T), 1e-9)[:, None]
        parallel = np.abs(dnp.matmul(tangent, unit.T)) > 0.87
        keep = np.ones(len(p), bool)
        for fraction in (0.15, 0.5, 0.85):
            v = (p + d * fraction)[:, None, :] - a[None]
            along = np.clip((v * unit[None]).sum(2) / np.maximum(lengths, 1e-9)[None], 0, 1)
            delta = v - along[..., None] * axes[None]
            distance = dnp.hypot(delta[..., 0], delta[..., 1])
            feet = wall["foot"][:-1] * (1 - fraction) + wall["foot"][1:] * fraction
            other_feet = foot_a + along * (foot_b - foot_a)
            overlap = parallel & (np.abs(feet[:, None] - other_feet) < 1.5)
            keep &= ~(overlap & (distance < thickness[:, None] + half[None] + 0.15)).any(1)
        if keep.all():
            out.append(wall)
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, keep, False]))
        for first, last in edges.reshape(-1, 2):
            count = len(wall["base"])
            part = {key: value[first:last + 1] if isinstance(value, np.ndarray) and value.shape[:1] == (count,)
                    else value for key, value in wall.items()}
            if "at" in wall:
                part["at"] = (wall["at"][0] + first, wall["at"][0] + last + 1)
            out.append(part)
    return out


def _section_points(line, arc, s):
    return np.column_stack([dnp.interp(s, arc, col) for col in line[:, :3].T])


def _stone_sections(frame, elev, box, line, arc, s, side, half, cover, pavement, steel, out):
    """Emit covered, grounded wall sections. Return all replaced slots, including the cross-tile context."""
    bounds = np.r_[s - MODULE_STEP_M / 2, min(arc[-1], s[-1] + MODULE_STEP_M / 2)]
    ids = np.flatnonzero(cover)
    boundary_ids = np.unique(np.r_[ids, ids + 1])
    stations = bounds[boundary_ids]
    center = _section_points(line, arc, stations)
    tangent = _section_points(line, arc, stations + 0.5)[:, :2] - _section_points(line, arc, stations - 0.5)[:, :2]
    toward = np.c_[tangent[:, 1], -tangent[:, 0]] * side
    toward /= np.maximum(dnp.hypot(*toward.T), 1e-9)[:, None]
    front = center[:, :2] - toward * (half + STONE_OFF_M)
    back = front - toward * STONE_WIDTH_M
    starts = np.searchsorted(boundary_ids, ids)
    ends = np.searchsorted(boundary_ids, ids + 1)
    middle = (front + back) / 2
    # The swept centreline and radius enclose the complete footprint, wider at angled joins.
    span = dnp.hypot(*(middle[ends] - middle[starts]).T)
    tilt = (toward[starts] * toward[ends]).sum(1)
    valid = (tilt > 0.94) & (span > 0.4) & (span <= STONE_SEGMENT_MAX_M)
    fraction = np.linspace(0.0, 1.0, 7)[None, :, None]
    p = middle[starts, None] * (1 - fraction) + middle[ends, None] * fraction
    margin = STONE_WIDTH_M / 2 + STONE_SEGMENT_MAX_M / 12 + 0.16
    valid &= ~pavement.near(p.reshape(-1, 2), margin).reshape(len(ids), -1).any(1)
    # Both faces and the middle of each foot must be supported and kept close to the driving surface.
    probes = np.concatenate([front, back, (front[starts] + front[ends]) / 2, (back[starts] + back[ends]) / 2])
    front_z, back_z, mid_front_z, mid_back_z = np.split(_ground(frame, elev, probes),
                                                        [len(front), 2 * len(front), 2 * len(front) + len(ids)])
    z = center[:, 2]
    foot_ground = np.minimum(front_z, back_z)
    supported = (foot_ground >= z - 1.2) & (np.maximum(front_z, back_z) <= z + 0.42)
    mid_z = (z[starts] + z[ends]) / 2
    valid &= supported[starts] & supported[ends]
    valid &= ((np.minimum(mid_front_z, mid_back_z) >= mid_z - 1.2)
              & (np.maximum(mid_front_z, mid_back_z) <= mid_z + 0.42))

    selected = np.zeros_like(cover)
    selected[ids[valid]] = True
    selected &= runs(selected, gap=0, min_len=MIN_STATIONS, lead=0)
    owner = (middle[starts] + middle[ends]) / 2
    owned = geotiles.box_owns(box, owner[:, 0], owner[:, 1])
    chosen = np.flatnonzero(owned & selected[ids])
    cuts = np.flatnonzero(np.diff(ids[chosen]) > 1) + 1
    for run in np.split(chosen, cuts):
        if not len(run):
            continue
        a, b = starts[run[0]], ends[run[-1]]
        base, top, foot, face = (values[a:b + 1].copy() for values in (front, z + STONE_HEIGHT_M,
                                                                      foot_ground - 0.25, toward))
        if steel:
            # Legacy steel modules overlap their lattice slot by 10 cm. Leave space at material transitions.
            before, after = ids[run[0]] - 1, ids[run[-1]] + 1
            for at, neighbor, slot in ((0, 1, before), (-1, -2, after)):
                if 0 <= slot < len(cover) and cover[slot] and not selected[slot]:
                    for values in (base, top, foot, face):
                        values[at] = values[at] * 0.94 + values[neighbor] * 0.06
        out.append({"base": base, "top": top, "foot": foot, "toward": face,
                    "thick": np.full(len(base), STONE_WIDTH_M), "concrete": False,
                    "rock": False, "parapet": True, "masonry": "fieldstone"})
    return selected


def _row(group, p, a, b, za, zb, z, rank):
    forward = np.array([b[0] - a[0], b[1] - a[1], zb - za], np.float64)
    forward /= max(float(dnp.norm(forward)), 1e-9)
    up = np.array([0.0, 0.0, 1.0]) - forward[2] * forward
    up /= max(float(dnp.norm(up)), 1e-9)
    back = np.cross(up, forward)
    back /= max(float(dnp.norm(back)), 1e-9)
    yaw = math.degrees(dmath.atan2(float(forward[1]), float(forward[0])))
    return [group, float(p[0]), float(p[1]), float(z), yaw, 0.0, MODULE_HEIGHT_M, rank,
            *map(float, forward), *map(float, back), *map(float, up)]


def _obstacles(near_roads, decks, drives, mapped, walls, box):
    """Pack occupied intervals, including both ends' elevation and thickness."""
    import guardrails

    groups = []

    def add(a, b, half, za, zb, ta, tb, kind):
        if len(a):
            groups.append(np.column_stack([a, b, *(np.broadcast_to(v, len(a)) for v in
                                                      (half, za, zb, ta, tb, kind))]))

    for segments, kind in ((guardrails._road_segments(near_roads), 1), (guardrails._deck_segments(decks), 2)):
        if segments is None:
            continue
        a = segments["a"]
        b = a + segments["unit"] * segments["len"][:, None]
        # Missing levels are conservatively treated as an access, never ignored.
        z0, z1 = segments["z0"], segments["z1"]
        known = np.isfinite(z0) & np.isfinite(z1)
        add(a, b, segments["half"], np.where(known, z0, 0.), np.where(known, z1, 0.),
            0., 0., np.where(known, kind, 5))
    for line, half in drives:
        p = np.asarray(line, float)[:, :2]
        add(p[:-1], p[1:], half, 0., 0., 0., 0., 5)
    rows = np.asarray([r[:17] for r in mapped if len(r) >= 17], float)
    if len(rows):
        axis = np.where(np.isin(rows[:, 0], guardrails.ALONG_Y)[:, None], rows[:, 11:14], rows[:, 8:11])
        a = rows[:, 1:4] - 1.5 * axis
        b = rows[:, 1:4] + 1.5 * axis
        add(a[:, :2], b[:, :2], .12, a[:, 2], b[:, 2], a[:, 2] + rows[:, 6], b[:, 2] + rows[:, 6], 3)
    for wall in walls:
        if wall.get("rock") or len(wall["base"]) < 2:
            continue
        half = np.broadcast_to(np.asarray(wall["thick"]), len(wall["base"])) * .5
        c = wall["base"] - wall["toward"] * half[:, None]
        foot, top = wall["foot"], wall["top"]
        add(c[:-1], c[1:], np.maximum(half[:-1], half[1:]), foot[:-1], foot[1:], top[:-1], top[1:], 4)
    if not groups:
        return np.empty((0, 10), float)
    o = np.concatenate(groups)
    # Restrict even the obstacle list to the station halo. Long river roads
    # can run for kilometres outside this tile.
    low = np.minimum(o[:, :2], o[:, 2:4]) - o[:, 4:5]
    high = np.maximum(o[:, :2], o[:, 2:4]) + o[:, 4:5]
    return o[((high >= np.asarray(box[:2]) - 48.) & (low <= np.asarray(box[2:4]) + 48.)).all(axis=1)]


def _stone_runs(s, h, profiles, own, out):
    """Adjacent owners use the same joint normals, top and foot. The usual
    road-mesh writer gives these sections their solid wall and collision."""
    stone = profiles[:, 0] == 2
    chosen = np.flatnonzero(stone & own)
    if not len(chosen):
        return
    prev, nxt = profiles[:, 6:8].astype(int).T
    # Symmetric averaging across a bend, including the unowned neighbour.
    face = -s[:, 10:12]
    # Existing wall ends can fall inside a station. Only build the
    # unprotected fraction. Never connect through a clipped interval.
    fraction = profiles[:, 8:10]
    endpoint = (s[:, None, 2:4] * (1. - fraction[..., None]) +
                s[:, None, 4:6] * fraction[..., None] - face[:, None] * profiles[:, 10:12, None])
    normals = np.repeat(face[:, None, :], 2, axis=1)
    # Seat both faces below the interpolated terrain, including the rear
    # midpoint where the graded shoulder can round into a steep slope.
    foot = np.minimum(h[:, 3:5], h[:, 9:11]) - .35
    foot -= np.maximum(foot.mean(axis=1, keepdims=True) - h[:, 11:12] + .15, 0.)
    foot = np.minimum(foot, foot[:, :1] * (1. - fraction) + foot[:, 1:] * fraction)
    top = h[:, 3:4] * (1. - fraction) + h[:, 4:5] * fraction + STONE_HEIGHT_M
    joined = stone & (nxt >= 0) & stone[nxt] & (fraction[:, 1] > .999) & (fraction[nxt, 0] < .001)
    a = np.flatnonzero(joined)
    b = nxt[a]
    if len(a):
        toward = face[a] + face[b]
        toward /= np.maximum(dnp.hypot(*toward.T), 1e-6)[:, None]
        normals[a, 1] = normals[b, 0] = toward
        endpoint[a, 1] = endpoint[b, 0] = .5 * (endpoint[a, 1] + endpoint[b, 0])
        foot[a, 1] = foot[b, 0] = np.minimum(foot[a, 1], foot[b, 0])
        top[a, 1] = top[b, 0] = .5 * (top[a, 1] + top[b, 0])
    cuts = np.flatnonzero((prev[chosen[1:]] != chosen[:-1]) | ~joined[chosen[:-1]]) + 1
    for run in np.split(chosen, cuts):
        indices = (np.r_[run, run[-1]], np.r_[np.zeros(len(run), int), 1])
        out.append(dict(base=endpoint[indices], top=top[indices], foot=foot[indices], toward=normals[indices],
                        thick=np.full(len(run) + 1, STONE_WIDTH_M), concrete=False, rock=False,
                        parapet=True, masonry="fieldstone"))


def _french_edges(frame, near_roads, paths, box, ground, decks, drives, mapped, walls, stone_out):
    """Marshal the road evidence once for both directions and the tile halo."""
    import euguardrails
    import fast
    import guardrails

    packed = []
    for i, (_, spec, line) in enumerate(paths):
        stone = (stone_out is not None and spec.cls in STONE_CLASSES and not spec.link and not spec.median
                 and (not spec.kmh or spec.kmh <= 90))
        packed.append(np.column_stack((np.full(len(line), i), line[:, :3], np.full(len(line), spec.width / 2),
                                       np.full(len(line), stone))))
    s = fast._ef.fr_drop_stations(np.concatenate(packed), tuple(box[:4]))
    if not len(s):
        return [], set()
    a, b, c, q, n = (s[:, k:k + 2] for k in (2, 4, 6, 8, 10))
    t = np.column_stack((n[:, 1], -n[:, 0]))
    # All points on the final triangulated ground, including the actual
    # stock post and both feet of each possible low French terminal.
    samples = np.stack((c, q - n * .63, q + n * .08, a, b,
                        *(q + n * d for d in (*DROP_REACH_M, 12.)),
                        *(p + n * STONE_WIDTH_M for p in (a, b, q)),
                        *(q + n * .077 + t * d for d in (.94, -.43, -.94, .43))), axis=1)
    z = ground(samples.reshape(-1, 2)).reshape(len(s), -1)
    france = euguardrails._french_stations(frame, np.c_[q, z[:, 2]])
    border = set(s[~france, 0].astype(int))
    # Preserve the 6 m trough of a narrow ravine even if the opposite
    # bank rises at 8 m. Only the lower of the two interior heights is
    # needed in the native drop maximum. Keep the shelf toe separate.
    heights = np.column_stack((z[:, :6], np.minimum(z[:, 6], z[:, 7]), z[:, 8:], france))
    obstacles = _obstacles(near_roads, decks, drives, mapped, walls, box)
    profiles = fast._ef.fr_drop_profiles(s, heights, obstacles)
    owned = geotiles.box_owns(box, *q.T)
    if stone_out is not None:
        _stone_runs(s, heights, profiles, owned, stone_out)
    groups = (None, G_RAIL, None, guardrails.G_FR_START, guardrails.G_FR_END)
    out = []
    for k in np.flatnonzero(owned & np.isin(profiles[:, 0], (1, 3, 4))):
        part, height, grade = profiles[k, :3]
        fid = paths[int(s[k, 0])][0]
        rank = hashlib.blake2b(f"{fid}:{int(s[k, 13])}:{int(s[k, 1])}".encode(), digest_size=4).digest()
        out.append(_row(groups[int(part)], q[k], q[k] - t[k], q[k] + t[k], -grade, grade,
                        height, int.from_bytes(rank, "big") / 4294967296.0))
    return out, border


def tile_rows(frame, near_roads, box, elev, mapped=(), decks=(), *, stone_out=None, walls=(), drives=(),
              french_verges=False, french_ground=None):
    """Forest rows (guardrails.forest_rows' layout and GROUPS) of road tile box: near_roads build_tile's roads_out
    (fid, spec, centreline (k, 3), ...), elev(lat, lon) the ground, mapped the tile's barrier rows so far, decks
    guardrails' deck dicts. A stone_out list opts in to low masonry on eligible roads and receives wall mesh runs."""
    global_steel = enabled()
    if not global_steel and not french_verges and stone_out is None:
        return []
    import euguardrails
    import guardrails
    import franceroads
    x0, y0, x1, y1 = box[:4]
    # Modern French roads supply the final ground sampler. Keep the older
    # global option and the border's non-French stations on their own path.
    modern = french_verges and french_ground is not None and franceroads.ON
    out, paths, legacy, seen = [], [], [], set()
    for fid, spec, line, *_ in near_roads:
        if not wanted(spec) and not (modern and spec is not None and franceroads.narrow(spec)):
            continue
        line = np.asarray(line, np.float64)
        if line.ndim != 2 or len(line) < 2 or line.shape[1] < 3:
            continue
        bands = getattr(elev, "content_bands", None)
        if bands and bands.intersects(line, spec.width / 2 + 6.):
            continue
        ident = (str(fid), tuple(np.round(line[0, :2], 2)), tuple(np.round(line[-1, :2], 2)))
        if ident in seen:
            continue
        seen.add(ident)
        seg = dnp.hypot(*np.diff(line[:, :2], axis=0).T)
        line = line[np.r_[True, seg > 1e-6]]
        if len(line) < 2:
            continue
        if (modern and not spec.link and not spec.median
                and not euguardrails.verge_candidate(spec, french=True)):
            paths.append((fid, spec, line))
        else:
            legacy.append((fid, spec, line, False))
    if paths:
        out, border = _french_edges(frame, near_roads, paths, box, french_ground, decks, drives,
                                    mapped, walls, stone_out)
        legacy.extend((*paths[i], True) for i in sorted(border) if wanted(paths[i][1]))
    if not legacy:
        return out
    rsegs = guardrails._road_segments(near_roads)
    shoulder_clearance = None
    ra, rb = euguardrails._rail_segments(mapped)
    deck_segs = guardrails._deck_segments(decks)
    wa, wb, depth = _existing_walls(walls) if stone_out is not None else ((), (), 0.0)
    pavement = None
    if stone_out is not None:
        from roads import _Segs
        lanes = [(line, float(spec.width) / 2) for _, spec, line, *_ in near_roads if spec is not None]
        edges = [(deck["n"], float(deck["w"]) / 2) for deck in decks]
        pavement = _Segs(dict(enumerate([*lanes, *edges, *drives])))
    for fid, spec, line, border_part in legacy:
        french_steel = not global_steel and french_verges and euguardrails.french_drop_candidate(spec)
        steel = global_steel or french_steel
        stone = (stone_out is not None and spec.cls in STONE_CLASSES and not spec.link and not spec.median
                 and (not spec.kmh or spec.kmh <= 90))
        if not steel and not stone:
            continue
        arc = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(line[:, :2], axis=0).T))]
        s = np.arange(0.5 * MODULE_STEP_M, arc[-1], MODULE_STEP_M)
        if len(s) < MIN_STATIONS:
            continue
        p = np.c_[dnp.interp(s, arc, line[:, 0]), dnp.interp(s, arc, line[:, 1]), dnp.interp(s, arc, line[:, 2])]
        near = ((p[:, 0] > x0 - WINDOW_M) & (p[:, 0] < x1 + WINDOW_M)
                & (p[:, 1] > y0 - WINDOW_M) & (p[:, 1] < y1 + WINDOW_M))
        if not near.any():
            continue
        k0, k1 = int(np.flatnonzero(near)[0]), int(np.flatnonzero(near)[-1]) + 1
        s, p = s[k0:k1], p[k0:k1]
        sa, sb = s - 0.5 * MODULE_LENGTH_M, s + 0.5 * MODULE_LENGTH_M
        ca = np.c_[dnp.interp(sa, arc, line[:, 0]), dnp.interp(sa, arc, line[:, 1])]
        cb = np.c_[dnp.interp(sb, arc, line[:, 0]), dnp.interp(sb, arc, line[:, 1])]
        t = cb - ca
        t /= np.maximum(dnp.hypot(*t.T), 1e-9)[:, None]
        left = np.c_[-t[:, 1], t[:, 0]]
        off = float(spec.width) / 2.0 + OUT_M
        for side in (1.0, -1.0):        # (+1: the left of the line's direction)
            n = left * side
            q, a, b = p[:, :2] + n * off, ca + n * off, cb + n * off
            probes = q[:, None, :] + n[:, None, :] * np.asarray(DROP_REACH_M)[None, :, None]
            ground = _ground(frame, elev, probes.reshape(-1, 2)).reshape(len(q), -1)
            drop = (p[:, 2:3] - ground).max(1)
            danger = drop >= DROP_M
            if not danger.any():
                continue
            ok = _clear(q, rsegs, CLEAR_M) & ~_near(q, ra, rb, MAPPED_M)
            ok &= ~_near(q, wa, wb, MAPPED_M + depth)
            if deck_segs is not None:
                ok &= np.array([guardrails._relate(qq, deck_segs, tt) is None for qq, tt in zip(q, t)], bool)
            if border_part:
                ok &= ~euguardrails._french_stations(frame, np.c_[q, p[:, 2]])
            cover = runs(danger & ok) & ok
            if not cover.any():
                continue
            # A France-only rail decision is per station, including the context
            # across tile seams. Adjacent countries retain their own settings.
            steel_cover = cover.copy()
            if french_steel:
                active = np.flatnonzero(steel_cover)
                steel_cover[active] = euguardrails._french_stations(frame, np.c_[q[active], p[active, 2]])
            if stone:
                stone_sections = _stone_sections(frame, elev, box, line, arc, s, side, float(spec.width) / 2,
                                                cover, pavement, steel, stone_out)
                steel_cover &= ~stone_sections
            if not steel or not steel_cover.any():
                continue
            cover = steel_cover
            za, zb, zq = _ground(frame, elev, a), _ground(frame, elev, b), _ground(frame, elev, q)
            if french_verges:
                indices = np.flatnonzero(cover)
                if not french_steel:
                    indices = indices[euguardrails._french_stations(frame, np.c_[q[indices], zq[indices]])]
                if len(indices):
                    if shoulder_clearance is None and rsegs is not None:
                        shoulder_clearance = euguardrails._verge_clearance(rsegs)
                    points = np.stack((q[indices], a[indices], b[indices]), axis=1)
                    z = np.column_stack((zq[indices], za[indices], zb[indices]))
                    if french_ground is not None:
                        z = french_ground(points.reshape(-1, 2)).reshape(-1, 3)
                    samples = np.concatenate((points, z[..., None]), axis=2)
                    def sample(xyz):
                        return french_ground(xyz[:, :2]) if french_ground is not None else _ground(frame, elev, xyz[:, :2])
                    samples, heights, supported = euguardrails.fit_french_verge(
                        samples, z, np.c_[n[indices], np.zeros(len(indices))], sample, OUT_M, shoulder_clearance)
                    q[indices], a[indices], b[indices] = samples[:, :, :2].transpose(1, 0, 2)
                    zq[indices], za[indices], zb[indices] = heights.T
                    cover[indices] &= supported
            # the smooth face (-back, the right of forward) toward the road: forward along the line on its left side
            idx = list(range(len(q))) if side > 0 else list(range(len(q)))[::-1]
            if side < 0:
                a, b, za, zb = b, a, zb, za
            prev = False
            for m, k in enumerate(idx):
                if not cover[k]:
                    prev = False
                    continue
                rank = int.from_bytes(hashlib.blake2b(f"{fid}:{side}:{round(float(s[k]), 1)}".encode(),
                                                      digest_size=4).digest(), "big") / 4294967296.0
                if geotiles.box_owns(box, q[k, 0], q[k, 1]):
                    out.append(_row(G_RAIL, q[k], a[k], b[k], za[k], zb[k], zq[k], rank))
                if not prev and geotiles.box_owns(box, a[k, 0], a[k, 1]):       # the run's first module: its cap
                    out.append(_row(G_START, a[k], a[k], b[k], za[k], zb[k], za[k], rank))
                nxt = idx[m + 1] if m + 1 < len(idx) else None
                if (nxt is None or not cover[nxt]) and geotiles.box_owns(box, b[k, 0], b[k, 1]):
                    out.append(_row(G_END, b[k], a[k], b[k], za[k], zb[k], zb[k], rank))
                prev = True
    return out

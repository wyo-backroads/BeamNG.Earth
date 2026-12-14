"""Level crossings as one place (the user, 2026-11-05: on a four-track crossing in Kalynivka, Ukraine, "the signals
stand between the tracks, several together, and a big crossing has no gates"; GitHub #667).

railways.crossing_props used to take every track's crossing with a road alone: a kit before each track measured from
that track's axis, so N tracks gave N kits per approach and the inner ones stood between the tracks. Here the crossings
of one road with tracks lying within CLUSTER_M of each other along it are one crossing: a kit at each approach, before
the outermost track, at the distance the country's rules give, and the gate where the crossing is a big one.

France uses grouped equipment and advance signs. BNE_RAIL_XING=1 builds grouped equipment elsewhere too."""
import math
import os
from dataclasses import dataclass

import numpy as np
import dmath
import dnp

ENABLED = os.environ.get("BNE_RAIL_XING", "") not in ("", "0", "off", "false")

CLUSTER_M = 30.0        # m along a road between crossings of tracks that are one crossing (a four-track line: ~25 m)
MAX_SPAN_M = 50.0       # m a crossing spans at most (a yard's chain of tracks is cut here: every tile must agree)
MIN_SIN = 0.35          # a skew crossing's distance grows by 1 / sin, at most 1 / MIN_SIN
OSM_NODE_M = 15.0       # m between a crossing and OSM's level crossing node it takes the devices of

# ex-USSR (DSTU 4092 / Pravyla ulashtuvannia pereizdiv: a signal 6-8 m from the nearest rail), the EU (~6 m), the US and
# Canada (MUTCD: gates ~15 ft from the nearest rail); keyed by ISO alpha-2
SU = frozenset("AM AZ BY EE GE KG KZ LT LV MD RU TJ TM UA UZ".split())
AMERICAS = frozenset("US CA MX BR AR CL CO PE VE UY PY BO EC".split())
AMERICAS_LON = -30.0    # no country known: west of this the crossbuck

# m from the outermost track's axis to the kit's post, per style and kit (the nearest rail is ~0.75 m nearer)
BEFORE_M = {
    "su": {"gate": 9.0, "flash": 7.0, "cross": 4.5},
    "eu": {"gate": 7.0, "flash": 6.0, "cross": 4.5},
    "us": {"gate": 5.5, "flash": 5.5, "cross": 4.5},
}
# m from the carriageway's edge to the post
LATERAL_M = {"su": 1.5, "eu": 1.2, "us": 2.4}
# the group's suffix per style (the stock models of trees.lua: rrcross / rrflash / rrgate, "_eu" the St Andrew's cross).
# "su": the ex-USSR models of tools/blender/build_rail_xing.py once they are in the mod: "_su"
SUFFIX = {"us": "", "eu": "_eu", "su": "_eu"}
KIT_GROUP = {"cross": "rrcross", "flash": "rrflash", "gate": "rrgate"}
KIT_HEIGHT = {"cross": 3.263, "flash": 4.7, "gate": 8.25}
FRENCH_KIT = {
    "cross": ("rrcross_fr", 3.0), "flash": ("rrflash_fr", 2.9),
    "gate": ("rrgate_fr", 5.8), "manual": ("rrgate_manual_fr", 5.8),
}
FRENCH_SIGN_REACH_M = 180.0       # m: advance warning and the first countdown marker
ROAD_END_EPS_M = .5               # a road split at the tracks only serves the approach on its own side
FENCE_WIDTH_M, FENCE_HEIGHT_M = 2.0, 1.15

CLASS_KIT = {"motorway": "gate", "trunk": "gate", "primary": "gate", "secondary": "gate", "tertiary": "flash"}
CLASS_KIT_DEFAULT = "cross"
BIG_ROADS = frozenset(("motorway", "trunk", "primary", "secondary", "tertiary"))
NO_KIT = frozenset(("footway", "cycleway", "path", "pedestrian", "steps", "track", "bridleway", "corridor"))
BIG_TRACKS = 2          # a crossing of this many tracks or more has gates


@dataclass(frozen=True)
class FrenchCrossing:
    road_id: str
    spec: object
    line: np.ndarray
    first: float
    last: float
    gated: bool
    automatic: bool
    explicit_ungated: bool
    gate_count: int = 0
    inventory_id: int | None = None
    disused_passive: bool = False


def _french_devices(tags):
    """Mapped gates, R24 warning light, automatic light and explicitly ungated status."""
    gates = {str(t.get("crossing:barrier") or "").lower() for t in tags}
    lights = {str(t.get("crossing:light") or "").lower() for t in tags}
    activation = {str(t.get("crossing:activation") or "").lower() for t in tags}
    gated = bool(gates & {"yes", "half", "double_half", "full", "gate", "lift_gate", "automatic"})
    manual = "manual" in activation and "automatic" not in activation
    light = bool(lights & {"yes", "blinking", "flashing", "signal"}) or (
        "no" not in lights and not manual and gated and
        ("automatic" in activation or bool(gates & {"half", "double_half", "automatic"})))
    return gated, light, light and not manual, not gated and "no" in gates


def _resolved_french_devices(tags, inventory):
    gated, light, automatic, ungated = _french_devices(tags)
    barriers = {str(t.get("crossing:barrier") or "").lower() for t in tags} - {"", "unknown"}
    lights = {str(t.get("crossing:light") or "").lower() for t in tags} - {"", "unknown"}
    manual = any(str(t.get("crossing:activation") or "").lower() == "manual" for t in tags)
    gates = (4 if "double_half" in barriers else 2) if gated else 0
    if inventory is not None and not manual:
        mode = inventory.protection
        recorded_gates = mode in {"sal2", "sal4"}
        recorded_light = mode != "ungated"
        compatible = (not barriers or (recorded_gates and barriers <= {"yes", "half", "double_half", "automatic"})
                      or (not recorded_gates and barriers == {"no"}))
        if compatible and (not lights or recorded_light == light):
            if not barriers:
                gated, ungated = recorded_gates, not recorded_gates
                gates = 2 if gated else 0
            if not lights:
                light = recorded_light
            automatic = light
            if mode == "sal4" and barriers <= {"yes", "automatic"}:
                gates = 4
    return gated, light, automatic, ungated, gates


def _inventory_matches(points, roads, clustered, rails, worn, country, country_at, osm_nodes):
    import frsncfcrossings

    sites = {}
    for road_index, ((fid, spec, line), groups) in enumerate(zip(roads, clustered)):
        if fid == "node-way" or spec.cls == "motorway":
            continue
        for i, group in enumerate(groups):
            # A disused track can still have a documented public crossing.
            # Use that record as location evidence only. Abandoned lines stay out.
            if not any(rails[ri][2] != "light_rail" and worn.get(rails[ri][0], 0) < 2 for _, ri, _ in group):
                continue
            first, last = group[0][2], group[-1][2]
            mid = (first+last)/2
            local = country_at(*mid) if country_at is not None else country
            node = osm_nodes is not None and any(osm_nodes(pt) is not None for _, _, pt in group)
            sites[road_index, i] = frsncfcrossings.Site(first, last, _unit_at(line, mid),
                                                       str(local or "").upper() == "FR", node)
    return frsncfcrossings.match(points, sites)


def style_of(country, lon=0.0):
    """"su" / "eu" / "us" for an ISO alpha-2 country (None: by the longitude)."""
    c = str(country or "").upper()
    if c in SU:
        return "su"
    if c in AMERICAS:
        return "us"
    if not c:
        return "us" if float(lon) < AMERICAS_LON else "eu"
    return "eu"


def osm_devices(t):
    """(kit, barrier_known) of a level crossing node's OSM tags: kit "gate" / "flash" / "cross" / None (no word on its
    devices), barrier_known whether crossing:barrier says anything (yes or no)."""
    barrier, light = str(t.get("crossing:barrier") or ""), str(t.get("crossing:light") or "")
    known = bool(barrier)
    if barrier and barrier != "no":
        return "gate", True
    if light and light != "no":
        return "flash", known
    if barrier == "no" and light == "no":
        return "cross", True
    return None, known


def decide(road_cls, n_tracks, main, osm=None, fra=None):
    """The kit of one crossing: "gate" / "flash" / "cross". osm: (kit, barrier_known) of its OSM node, fra: the US
    inventory's kit (stronger than OSM), else the road class's. Mapped lights without a word on a barrier become gates
    where the crossing is a big one (BIG_TRACKS tracks, or a main line over a road of tertiary or more): the mapped
    barrier tag is missing on most of Ukraine's and the US's crossings (26 of 725 in the Vinnytsia shard)."""
    kit, known = fra, False
    if kit is None and osm is not None:
        kit, known = osm
    if kit is None:
        kit = CLASS_KIT.get(road_cls, CLASS_KIT_DEFAULT)
    if kit == "flash" and not known and (n_tracks >= BIG_TRACKS or (main and road_cls in BIG_ROADS)):
        kit = "gate"
    return kit


STRENGTH = {"cross": 0, "flash": 1, "gate": 2}


def _strongest(devs):
    """The (kit, barrier_known) of the strongest of a crossing's OSM nodes' devices (none: None). A node with no word
    (kit None) counts only for its barrier_known."""
    got = [d for d in devs if d[0] is not None]
    if not devs:
        return None
    known = any(d[1] for d in devs)
    if not got:
        return None
    return max(got, key=lambda d: STRENGTH[d[0]])[0], known


def _unit_at(line, pt):
    """The unit direction of polyline line at its segment nearest pt."""
    a, b = line[:-1], line[1:]
    d = b - a
    t = np.clip(((pt - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
    j = int(np.argmin(dnp.hypot(*(a + t[:, None] * d - pt).T)))
    return d[j] / max(float(dnp.hypot(*d[j])), 1e-9)


def _arc_of(line, pt):
    """Arc length along polyline line to the point nearest pt."""
    a, b = line[:-1], line[1:]
    d = b - a
    seg = dnp.hypot(d[:, 0], d[:, 1])
    t = np.clip(((pt - a) * d).sum(1) / np.maximum(seg * seg, 1e-12), 0.0, 1.0)
    j = int(np.argmin(dnp.hypot(*(a + t[:, None] * d - pt).T)))
    return float(np.r_[0.0, np.cumsum(seg)][j] + t[j] * seg[j])


def clusters(line, hits):
    """Group hits (rail index, point xy) of one road's crossings with tracks into crossings: [[(arc, rail index, pt)]]
    sorted along the road, a new one where the gap passes CLUSTER_M or the span MAX_SPAN_M. Pure.
    Sorted by (arc, rail index) only: a track met twice at one arc (a rail vertex on the road) tied there and the
    tuples' third items, point arrays, were compared (ValueError, the tile's roads lost: XQ16XARW, tq287); tied hits
    keep their order in hits. Every untied input sorts as before (the points were never reached)."""
    arcs = sorted(((_arc_of(line, np.asarray(p, np.float64)), ri, np.asarray(p, np.float64)) for ri, p in hits),
                  key=lambda h: (h[0], h[1]))
    out = []
    for h in arcs:
        if out and h[0] - out[-1][-1][0] <= CLUSTER_M and h[0] - out[-1][0][0] <= MAX_SPAN_M:
            out[-1].append(h)
        else:
            out.append([h])
    return out


def _approach(line, rxy, pt, sgn, spec, kit, style, left_hand):
    """The post of the approach on the sgn side (+1: beyond pt along the road's geometry) of a crossing's end point."""
    r = _unit_at(line, pt)
    t = _unit_at(rxy, pt)
    sin = max(abs(float(r[0] * t[1] - r[1] * t[0])), MIN_SIN)
    a = -r * sgn                                        # the travel direction towards the crossing
    side = np.array([a[1], -a[0]])                      # its right
    kerb = -side if left_hand else side
    q = pt - a * (BEFORE_M[style][kit] / sin) + kerb * (spec.width / 2 + LATERAL_M[style])
    return q, side


def _fence_position(q, side, sgn, spec, carriageways, tracks):
    """A short fence on the outside of a mapped sidewalk, clear of any carriageway and the ballast."""
    import roads as roadsmod

    if sgn not in (getattr(spec, "sides", None) or ()):  # (the driver's right: left of the geometry beyond the crossing)
        return None
    walk = float(getattr(spec, "walk", None) or roadsmod.SIDEWALK["w"])
    start = q + side * max(0.7, walk + 0.15 - LATERAL_M["eu"])
    along = np.array((0.0, FENCE_WIDTH_M / 2, FENCE_WIDTH_M))
    points = start + along[:, None] * side
    if roadsmod._on_carriageways(points, carriageways, .5).any() or roadsmod._on_carriageways(points, tracks, 0.).any():
        return None
    return points


def crossing_rows(box, rails, roads, ground, *, worn=None, usage=None, nodes=None, fra=None, country=None,
                  lon=0.0, left_hand=False, owns=None, french_out=None, country_at=None, hits=None,
                  french_claims=None, sncf_points=(), sncf_nodes=None):
    """Prop rows ([group, x, y, z, yaw, scale, height, 0]) of the crossings of the roads with the tracks in a tile.
    rails: [(fid, xy, class)], roads: [(fid, spec, xy)] (both ground parts, in the tile's frame; spec: roads.Spec),
    ground(xy (n, 2)) -> z, worn: {fid: 1 disused / 2 abandoned}, usage: {fid: OSM's usage}, nodes: fn(pt) -> a level
    crossing node's OSM tags or None, fra: fn(pt, road class) -> kit or None, owns(x, y) whether the tile holds the
    point (the crossing's middle). french_out optionally collects the French crossings within approach signing reach;
    country_at(x, y) overrides the supplied country near a border. Light rail has devices where mapped.
    sncf_points and sncf_nodes enrich existing intersections with the local SNCF inventory.
    With french_claims this plans only French equipment and records the intersections it handles, so the caller
    can use the same intersections (hits) for the legacy planner outside France."""
    import roads as roadsmod
    worn, usage = worn or {}, usage or {}
    fid_of = [f for f, _x, _c in rails]
    lines = [xy for _f, xy, _c in rails]
    rows, pending, fences, exit_gates = [], [], [], []
    if hits is None:
        hits = roadsmod._crossings_by(lines, [ln for _f, _s, ln in roads])
    clustered = [clusters(np.asarray(line, np.float64), [(ri, pt) for ri, _arc, pt in crs])
                 if crs and spec.cls not in NO_KIT else [] for (_fid, spec, line), crs in zip(roads, hits)]
    indexed = _inventory_matches(sncf_points, roads, clustered, rails, worn, country, country_at, sncf_nodes) \
        if sncf_points else {}
    for road_index, ((rfid, spec, line), groups) in enumerate(zip(roads, clustered)):
        if not groups:
            continue
        line = np.asarray(line, np.float64)
        for i, cl in enumerate(groups):
            ris = {ri for _a, ri, _p in cl}
            ws = [worn.get(fid_of[ri], 0) for ri in ris]
            if min(ws) >= 2:
                continue                                # (abandoned: none)
            first, last = cl[0], cl[-1]
            mid = (first[2] + last[2]) / 2
            x, y = map(float, mid)
            owned = owns is None or owns(x, y)
            nearby = french_out is not None and (
                    box[0] - FRENCH_SIGN_REACH_M <= x <= box[2] + FRENCH_SIGN_REACH_M
                    and box[1] - FRENCH_SIGN_REACH_M <= y <= box[3] + FRENCH_SIGN_REACH_M)
            if not owned and not nearby and not (
                    french_claims is not None and any(owns(float(pt[0]), float(pt[1])) for _, _, pt in cl)):
                continue
            local_country = (country_at(x, y) if country_at is not None else None) or country
            french = str(local_country or "").upper() == "FR"
            if not french and (not owned or french_claims is not None):
                continue
            if french_claims is not None:
                french_claims.update((road_index, ri, float(pt[0]), float(pt[1])) for _, ri, pt in cl)
            main = any(usage.get(fid_of[ri]) == "main" for ri in ris)
            tags = [t for _a, _r, p in cl if (t := nodes(p)) is not None] if nodes is not None else []
            style = style_of(local_country, lon)
            gate_count = 0
            if french:
                inventory = indexed.get((road_index, i))
                inactive = min(ws) == 1
                gated, light, automatic, ungated, gate_count = _resolved_french_devices(
                    tags, None if inactive else inventory)
                if not (gated or light or ungated) and (
                        spec.cls == "motorway" or all(rails[ri][2] == "light_rail" for ri in ris)):
                    continue
                # Keep the existing passive G1a on disused rails. Do not
                # resurrect a historical SAL gate or claim operational lights.
                passive = inactive and not (gated or light) and (ungated or inventory is not None)
                if nearby and (not inactive or passive) and rfid != "node-way":
                    french_out.append(FrenchCrossing(rfid, spec, line, first[0], last[0], gated, automatic, ungated,
                                                     gate_count, inventory.ident if inventory else None, passive))
                if not owned:
                    continue
                kit = "gate" if gated else "flash" if light else "cross"
            else:
                osm = _strongest([osm_devices(t) for t in tags])
                kit = fra(mid, spec.cls) if fra is not None else None
                if kit is None and osm is None and all(rails[ri][2] == "light_rail" for ri in ris):
                    continue
                kit = decide(spec.cls, len(ris), main, osm, kit)
            if min(ws) >= 1:
                kit = "cross"                           # (a disused line keeps its crosses)
            if french:
                group, height = FRENCH_KIT["manual" if kit == "gate" and not light else kit]
            else:
                group, height = KIT_GROUP[kit] + SUFFIX[style], KIT_HEIGHT[kit]
            if kit == "gate" and left_hand and not french:
                group += "_l"
            ends = [(first, -1.0), (last, 1.0)]
            if spec.oneway:                             # (one kit: the approach the traffic comes from)
                ends = [e for e in ends if e[1] == -float(spec.dir or 1)]
            if french:
                length = float(dnp.hypot(*np.diff(line, axis=0).T).sum())
                ends = [(hit, sgn) for hit, sgn in ends
                        if (hit[0] if sgn < 0 else length - hit[0]) > ROAD_END_EPS_M]
            for (arc, ri, pt), sgn in ends:
                q, side = _approach(line, rails[ri][1], pt, sgn, spec, kit, style, left_hand)
                pending.append((group, q, side, height))
                if gate_count == 4 and kit == "gate":
                    kerb = -side if left_hand else side
                    exit_gates.append((q - kerb * (spec.width + 2*LATERAL_M[style]), -side))
                if french and kit == "gate" and not left_hand and getattr(spec, "sides", None):
                    fences.append((q, side, sgn, spec))
    if not pending:
        return rows
    if fences or exit_gates:
        carriageways = roadsmod._Segs({i: (np.asarray(road, np.float64), sp.width / 2)
                                      for i, (_, sp, road) in enumerate(roads)})
        tracks = roadsmod._Segs({i: (np.asarray(track, np.float64), BED_KEEP_M) for i, track in enumerate(lines)})
    if exit_gates:
        posts = np.array([p for p, _ in exit_gates])
        clear = ~(roadsmod._on_carriageways(posts, carriageways, .45) | roadsmod._on_carriageways(posts, tracks, .3))
        pending.extend(("rrgate_exit_fr", q, side, FRENCH_KIT["gate"][1])
                       for (q, side), keep in zip(exit_gates, clear) if keep)
    z = np.asarray(ground(np.array([p[1] for p in pending])), np.float64).ravel()
    for (group, q, side, h), zz in zip(pending, z):
        rows.append(_row(group, q, side, zz, h))
    if fences:
        spots = [(p, side) for q, side, sgn, spec in fences
                 if (p := _fence_position(q, side, sgn, spec, carriageways, tracks)) is not None]
        if spots:
            levels = np.asarray(ground(np.concatenate([p for p, _ in spots])), np.float64).reshape(-1, 3)
            for (pts, side), zs in zip(spots, levels):
                if np.ptp(zs) <= .25:                    # (the fence is level: keep its posts buried on a gentle verge)
                    rows.append(_row("rrfence_fr", pts[0], side, np.max(zs), FENCE_HEIGHT_M))
    return rows


def _row(group, q, side, z, height):
    return [group, round(float(q[0]), 2), round(float(q[1]), 2), round(float(z), 2),
            round(math.degrees(dmath.atan2(side[1], side[0])) % 360.0, 1), 1.0, height, 0.0]


def node_lookup(frame, cells, reach=OSM_NODE_M):
    """fn(pt (2,)) -> the tags of OSM's nearest level crossing node within OSM_NODE_M (railtags' nodes of the cells), or
    None."""
    pts = [(lo, la, t) for f in cells if f is not None for lo, la, t in f.__dict__.get("_rail_nodes", ())
           if t.get("railway") == "level_crossing"]
    if not pts:
        return lambda p: None
    a = np.array([[la, lo] for lo, la, _t in pts], np.float64)
    e, n, _ = frame.geodetic_to_enu(a[:, 0], a[:, 1], np.zeros(len(a)))
    xy = np.stack([np.asarray(e), np.asarray(n)], -1)

    def look(p):
        d = dnp.hypot(*(xy - np.asarray(p)[:2]).T)
        j = int(np.argmin(d))
        return pts[j][2] if d[j] <= reach else None
    return look


BED_KEEP_M = 2.6        # m from a track's axis the street poles and lamps keep out of (the ballast's foot ~2.3 m)
BED_REACH_M = 12.0      # m round the tile its tracks are taken from


def rail_obstacles(frame, cells, box):
    """[(id, half width, polyline (k, 3))] the railway tracks on the ground round a road tile box, for furniture.place:
    a utility pole stood on the ballast and between two tracks (Kalynivka, 2026-11-05), poles, signs and street trees in
    the tracks beside Oregon's roads (the player's reports RHSE7A23, 6ECWWD96, 2026-11-18). Every level-crossing kit or
    none: furniture.place keeps off them always. Not a tram's (in the street: its curb's lamps and trees stand by it)."""
    import railways
    out = []
    for fid, cls, kind, xy in railways.parts(frame, cells, box, reach=BED_REACH_M):
        if kind == "ground" and cls != "tram" and len(xy) >= 2:
            out.append(("rail:" + str(fid), BED_KEEP_M, np.c_[xy, np.zeros(len(xy))]))
    return out


PARALLEL_M = 14.0       # m: tracks this close and running the same way are one corridor (a double track, a yard's throat)
PARALLEL_COS = 0.9      # |cos| of the angle between their directions at least
CORRIDOR_MIN_STEP = 1e-6


def corridor_ground(lines, zs):
    """The ground heights zs (per line (k,)) of ground track lines (k, 2) with the parallel neighbours' mixed in: each
    point takes the mean of its own height and of the nearest point of every other line within PARALLEL_M that runs the
    same way, so the beds of a double track are smoothed from one profile, not each from its own bumps (the user,
    2026-11-05, Kalynivka: parallel tracks at different heights, one in a trench). Pure; the same lines in the same
    order give every tile and the grader the same answer. earthfast.corridor_ground (a grid over the points: numpy's
    distance matrix per pair of lines never finished a rail yard's cell, Fells Point 2026-11-17)."""
    import fast
    fast.require(372, "corridor_ground")
    pts = [np.asarray(l, np.float64)[:, :2] for l in lines]
    z = [np.asarray(v, np.float64).ravel() for v in zs]
    if len(pts) != len(z) or any(len(p) != len(v) for p, v in zip(pts, z)):
        raise ValueError("corridor_ground: one height per point of each line")
    if not pts:
        return []
    off = np.r_[0, np.cumsum([len(p) for p in pts])].astype(np.int64)
    got = fast._ef.corridor_ground(np.ascontiguousarray(np.concatenate(pts)), off,
                                   np.ascontiguousarray(np.concatenate(z)), PARALLEL_M, PARALLEL_COS, CORRIDOR_MIN_STEP)
    return [got[off[n]:off[n + 1]].copy() for n in range(len(pts))]

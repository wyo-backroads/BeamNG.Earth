"""Parking spots for BeamNG's own parked cars (gameplay_parking, the player's traffic settings): curbside
spots along town and city streets, from the sidewalk runs of a road tile (roads.build_tile), and rows of
spots in the mapped parking lots (Overture infrastructure polygons of class "parking").

Stall markings (lot_markings, aisle_markings): the same rows, drawn as white lines on the ground the way
lane lines are (a line_white ribbon in the road mesh). A mapped lot (class "parking", unless its surface
is grass or gravel) gets a divider and a line across the head of each stall. A lot that the map gives
only as its aisles (road subclass parking_aisle) gets the same lines along both sides of each aisle.
Mapped lots use asphalt painted into the ground (surface.paint_lots, surface.photo_lots).
Generated aisle bays have a separate paved surface, with paint drawn above it.

The stock system spawns its parked cars onto the spots of a sites object and moves them to spots near the
player as the player drives (the mod's parking.lua feeds it these). Each spot is a row [x, y, z, heading]:
the anchor frame's position of the spot's centre on the road surface, and the direction the parked car
faces (degrees, counter-clockwise from +x); lot spots carry a fifth value, 1 (the mod tags them as lot
spots: either way in, no "street" tracking). Cars park along the curb facing the traffic on their side
(right-hand traffic). Deterministic: the stations are arc lengths along the road, as furniture.py's.
"""
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import dmath
import dnp
from polygon import Path

import furniture

PARK_CLASSES = {"residential", "tertiary", "secondary", "unclassified", "living_street"}
SPOT_LEN_M = 6.5            # a spot's length along the curb (US parallel parking: 6-7 m)
SPOT_W_M = 2.5              # the stock spot size (city.sites.json: 2.5 x 6 x 3)
CURB_OFF_M = 1.25           # the spot's centre this far from the curb into the road
MIN_WIDTH_M = 7.0           # narrower streets: no parking lane
BOTH_SIDES_M = 9.0          # wider streets park on both sides, narrower ones on one (hashed per street)
STREET_SHARE = 0.85         # the share of eligible streets with curbside parking (hashed per street)
CORNER_CLEAR_M = 9.0        # m kept clear of a run's ends (corners, crosswalks; US: 20 ft from a crosswalk)
HYDRANT_CLEAR_M = 4.6       # m kept clear of a hydrant (US: 15 ft)
DRIVE_CLEAR_M = 4.2         # m from a driveway's mouth to a spot's centre
MAX_STALL_GRADE = .12        # allow ordinary grades, skip parking on steep ground or a terrace face
HEIGHT_NOISE_M = .035        # allowance per sample interval for terrain height quantization
_SAMPLE_STEPS = 4
_STALL_SAMPLE_BATCH = 4096


def _owns(box, x, y):
    """Is (x, y) the tile's own point (geotiles.box_owns: a geotile's exactly, an anchor tile's half-open box)?"""
    import geotiles
    return geotiles.box_owns(box, x, y)

def curb_spots(roads, walks, box, left_hand=False, directions=None, *, ground=None):
    """Rows [x, y, z, heading] of the curbside spots of a tile box (x0, y0, x1, y1). roads: build_tile's
    (fid, spec, centreline (k, 3), lon); walks: its sidewalk runs (dicts with fid, pts, side, w). left_hand:
    traffic drives on the left (the car's left side to the curb). directions: fid -> +1 / -1, a one-way street's
    traffic along / against its geometry (Overture's one-way rule; +1 when unknown)."""
    x0, y0, x1, y1 = box
    by_fid = {fid: (spec, pts) for fid, spec, pts, _ in roads}
    out = []
    footprints = []
    for wk in walks:
        fid = wk.get("fid")
        if fid is None or "pts" not in wk or fid not in by_fid:
            continue
        spec, line = by_fid[fid]
        if not spec.urban or spec.width < MIN_WIDTH_M:
            continue
        if spec.cls not in PARK_CLASSES:
            import roads
            if roads.laned_parking(spec) <= 0.0:     # (a two-lane primary between its walls: its parking lanes)
                continue
        street = getattr(spec, "street", None)
        if street is not None and (street.parking < SPOT_W_M or wk.get("detached") or wk.get("median")):
            continue
        if furniture._h01(fid, "park") >= STREET_SHARE:
            continue
        side = wk["side"]
        if spec.width < BOTH_SIDES_M and side != (1 if furniture._h01(fid, "parkside") < 0.5 else -1):
            continue
        run = np.asarray(wk["pts"], np.float64)
        if len(run) < 2:
            continue
        w = wk.get("w", 2.5)
        phase = furniture._h01(fid, side, "parkph") * SPOT_LEN_M
        for p, away, _ in furniture._stations(run, line, SPOT_LEN_M, phase, CORNER_CLEAR_M, side):
            q = p[:2] - away * (w / 2 + CURB_OFF_M)          # from the sidewalk's middle past the curb
            if not (_owns(box, q[0], q[1])):
                continue
            # the car's right side to the curb: heading h with right(h) = (h_y, -h_x) = away
            if spec.oneway:
                _, d = furniture._at(line, furniture._project(line, q[None]))
                h = d[0] * (-1.0 if (directions or {}).get(fid, 1) < 0 else 1.0)
            elif left_hand:             # left(h) = (-h_y, h_x) = away
                h = np.array([away[1], -away[0]])
            else:
                h = np.array([-away[1], away[0]])
            out.append([round(float(q[0]), 2), round(float(q[1]), 2), round(float(p[2]), 2),
                        round(math.degrees(dmath.atan2(h[1], h[0])) % 360.0, 1)])
            if ground is not None:
                tail, nose = q - h * (SPOT_LEN_M / 2), q + h * (SPOT_LEN_M / 2)
                side_offset = np.array([-h[1], h[0]]) * (SPOT_W_M / 2)
                footprints.append([tail - side_offset, nose - side_offset, nose + side_offset, tail + side_offset])
    if footprints:
        usable, _ = stall_ground(np.asarray(footprints), ground)
        out = [spot for spot, ok in zip(out, usable) if ok]
    return out


def clear_of(spots, props, drives):
    """The spots not in front of a hydrant (props rows of group furniture.G_HYDRANT) or a driveway's mouth
    (drives: buildings.doors' driveway chunks, "n" points from the house to the road's edge)."""
    if not spots:
        return spots
    block = [(r[1], r[2], HYDRANT_CLEAR_M) for r in (props or ()) if r[0] == furniture.G_HYDRANT]
    block += [(d["n"][-1][0], d["n"][-1][1], DRIVE_CLEAR_M) for d in (drives or ()) if d.get("n")]
    if not block:
        return spots
    b = np.array(block, np.float64)
    s = np.array([r[:2] for r in spots], np.float64)
    dist = dnp.hypot(s[:, None, 0] - b[None, :, 0], s[:, None, 1] - b[None, :, 1])
    keep = (dist >= b[None, :, 2]).all(1)
    return [r for r, k in zip(spots, keep) if k]


LOT_SPOT_W_M = 2.6          # a lot's stall: width along its row ...
LOT_SPOT_D_M = 5.5          # ... and depth (US: 8.5-9 ft x 18 ft)
LOT_AISLE_M = 7.0           # the driving aisle between rows (two-way, 90-degree stalls: ~24 ft)
LOT_MARGIN_M = 0.8          # kept in from the lot's edge
LOT_MAX_PER_TILE = 500
LOT_CLASSES = {"parking"}   # (surface.PARKING_CLASSES: the lots painted asphalt)
# a mapped surface that is not a paved lot (OSM surface= on amenity=parking): no asphalt, no paint
LOT_UNPAVED = {"unpaved", "ground", "dirt", "earth", "mud", "grass", "sand", "soil", "gravel",
               "fine_gravel", "compacted", "woodchips", "grass_paver", "pebblestone"}
# stall paint, the road mesh's line layer (roads.EDGE_LINE's material: solid white, over the asphalt)
STALL_LINE = {"m": "line_white", "tl": 6.4, "p": 2, "w": 0.10}
MIN_MARK_M = 0.4            # a clipped stall line shorter than this is dropped
MARK_EDGE_M = 1e-3          # the tile box is half-open: a line on the far edge belongs to the next tile


def _lot_rows(hw):
    """Offsets across a lot (from its -v edge, which is at -hw) of its stall rows' centres and the side their
    noses point (-1: toward -v), for a lot 2 * hw wide: a single row along the -v edge, then double rows
    back to back, an aisle before each."""
    out = []
    o = LOT_MARGIN_M + LOT_SPOT_D_M / 2
    width = 2 * hw - LOT_MARGIN_M
    if o + LOT_SPOT_D_M / 2 > width:
        return out
    out.append((o, -1))
    o += LOT_SPOT_D_M / 2 + LOT_AISLE_M + LOT_SPOT_D_M / 2
    while o + LOT_SPOT_D_M / 2 <= width:
        out.append((o, 1))
        if o + LOT_SPOT_D_M * 1.5 <= width:
            out.append((o + LOT_SPOT_D_M, -1))
        o += 2 * LOT_SPOT_D_M + LOT_AISLE_M
    return out


LOT_ROAD_CLEAR_M = 5.0      # fallback road half-width when a standalone caller has only a centreline


@dataclass
class _StallRow:
    entry: np.ndarray            # n + 1 divider endpoints, in order along the driving aisle
    head: np.ndarray
    keep: np.ndarray
    head_line: bool = True
    paint: bool = True
    pave: bool = False
    lots: np.ndarray | None = None

    def footprints(self):
        return np.stack((self.entry[:-1], self.entry[1:], self.head[1:], self.head[:-1]), axis=1)


def stall_ground(rectangles, ground):
    """Usable grade and centre elevation for each cyclic parking rectangle on the drawn surface."""
    rectangles = np.asarray(rectangles, np.float64)
    usable = np.empty(len(rectangles), bool)
    heights = np.empty(len(rectangles))
    for start in range(0, len(rectangles), _STALL_SAMPLE_BATCH):
        span = slice(start, start + _STALL_SAMPLE_BATCH)
        usable[span], heights[span] = _sample_stalls(rectangles[span], ground)
    return usable, heights


def _sample_stalls(rectangles, ground):
    along = rectangles[:, 1] - rectangles[:, 0]
    across = rectangles[:, 3] - rectangles[:, 0]
    t = np.linspace(0., 1., _SAMPLE_STEPS + 1)
    xy = (rectangles[:, :1, None, :] + along[:, None, None, :] * t[None, None, :, None]
          + across[:, None, None, :] * t[None, :, None, None])
    h = np.broadcast_to(ground(*xy.reshape(-1, 2).T), (xy.size // 2,)).reshape(xy.shape[:-1])
    # Compare adjacent interior samples as well as the corners. A stall can
    # straddle a terrace step with similar corner heights on every side.
    dx = dnp.hypot(*along.T)[:, None, None] / _SAMPLE_STEPS
    dy = dnp.hypot(*across.T)[:, None, None] / _SAMPLE_STEPS
    valid = (dx[:, 0, 0] > 1e-6) & (dy[:, 0, 0] > 1e-6)
    grade_x = np.maximum(0., np.abs(np.diff(h, axis=2)) - HEIGHT_NOISE_M) / np.maximum(dx, 1e-6)
    grade_y = np.maximum(0., np.abs(np.diff(h, axis=1)) - HEIGHT_NOISE_M) / np.maximum(dy, 1e-6)
    grade = dnp.hypot(np.maximum(grade_x[:, :-1], grade_x[:, 1:]),
                      np.maximum(grade_y[:, :, :-1], grade_y[:, :, 1:]))
    return valid & np.isfinite(h).all(axis=(1, 2)) & (grade <= MAX_STALL_GRADE).all(axis=(1, 2)), h[:, 2, 2]


def _within(box, footprints):
    # Retain stalls that straddle a tile edge. The paint is clipped and the centre is owned once.
    xy = footprints[:, :, :2]
    return ((xy.max(axis=1) >= box[:2]) & (xy.min(axis=1) <= box[2:4])).all(axis=1)


def _inside(ring, footprints):
    """A stall fits a concave lot only when its whole rectangle is inside the boundary."""
    from signplacement import cross

    xy = footprints[:, :, :2]
    ok = Path(ring).contains_points(xy.reshape(-1, 2)).reshape(-1, 4).all(axis=1)
    if not ok.any():
        return ok
    a, b = xy[ok, :, None, :], np.roll(xy[ok], -1, axis=1)[:, :, None, :]
    c, d = ring[None, None], np.roll(ring, -1, axis=0)[None, None]
    # Strict segment crossings. Boundary contact is already caught by the point test where it matters.
    crosses = ((cross(b - a, c - a) * cross(b - a, d - a) < 0.)
               & (cross(d - c, a - c) * cross(d - c, b - c) < 0.))
    ok[ok] = ~crosses.any(axis=(1, 2))
    return ok


def _lot_bands(ring, box):
    """Regular bays where a mapped lot gives an outline but no internal aisle geometry."""
    import buildings
    ring = np.asarray(ring, np.float64)
    if len(ring) < 3 or np.any(ring.max(0) < box[:2]) or np.any(ring.min(0) > box[2:4]):
        return
    c, u, hl, hw = buildings.oriented_box(ring)
    n = int((2 * hl - 2 * LOT_MARGIN_M) // LOT_SPOT_W_M)
    if n < 1 or hw < LOT_SPOT_D_M / 2:
        return
    v = np.array([-u[1], u[0]])
    edges = c + (np.arange(n + 1) - n / 2)[:, None] * LOT_SPOT_W_M * u
    rows = _lot_rows(hw)
    paired = {round(off + LOT_SPOT_D_M, 3) for off, nose in rows if nose > 0}
    for off, nose in rows:
        centres = edges + (off - hw) * v
        delta = (LOT_SPOT_D_M / 2) * nose * v
        row = _StallRow(np.column_stack((centres - delta, np.zeros(n + 1))),
                        np.column_stack((centres + delta, np.zeros(n + 1))), np.ones(n, bool), round(off, 3) not in paired)
        footprints = row.footprints()
        row.keep &= _within(box, footprints)
        row.keep[row.keep] = _inside(ring, footprints[row.keep])
        if row.keep.any():
            yield row


def lot_unpaved(feats, i):
    """A parking polygon whose mapped surface is not a hard lot (grass, gravel, dirt): no asphalt, no stall
    lines. No surface mapped: a paved lot, as the ones the map leaves blank."""
    surf = feats.attrs.get("surface")
    if surf is None:
        return False
    return str(surf[i] or "").strip().lower() in LOT_UNPAVED


def lot_rings(frame, feats_list, paved_only=False, bay_rings=None, *, unpaved=None, holes=None):
    """The parking lot polygons (outer rings) of Overture infrastructure Features, in the anchor frame.
    paved_only: grass and gravel lots left out (the stall lines)."""
    out, seen = [], set()
    for f in feats_list:
        if f is None or len(f) == 0:
            continue
        cls = f.attrs.get("class")
        if cls is None:
            continue
        for i in np.flatnonzero(np.isin(cls.astype(str), list(LOT_CLASSES)) & (f.kind == 3)):
            soft = lot_unpaved(f, i)
            if paved_only and soft:
                continue
            destination = unpaved if soft and unpaved is not None else out
            if bay_rings is not None:
                import streetfront
                import streetparking
                if streetparking.bay_kind(f, i, streetfront.tags_of(f, i)) is not None:
                    destination = bay_rings
            fid = f.ids[i]
            if fid in seen:
                continue
            seen.add(fid)
            for part in f.parts(i):
                if part and len(part[0]) >= 3:
                    ll = np.asarray(part[0], np.float64)
                    e, n, _ = frame.geodetic_to_enu(ll[:, 1], ll[:, 0], 0.0)
                    destination.append(np.stack([e, n], 1))
                    if holes is not None:
                        for ring in part[1:]:
                            ll = np.asarray(ring, np.float64)
                            e, n, _ = frame.geodetic_to_enu(ll[:, 1], ll[:, 0], 0.0)
                            holes.append(np.stack([e, n], 1))
    return out


AISLE_END_M = 6.0           # stalls kept this far from an aisle's ends (its junctions)
AISLE_STRAIGHT_M = .65     # approximate a shallow bend with a straight painted row
AISLE_BRANCH_M = 4.5       # a perpendicular aisle end this close reaches the approach lane
AISLE_BRANCH_END_M = 4.0   # omit crossings at the ends of a row when inferring a collector
AISLE_MIN_BAND = 2         # isolated fragments near turns are unsuitable for an inferred row
AISLE_LAYOUT_HALO_M = LOT_SPOT_D_M + 2 * LOT_SPOT_W_M  # evaluate consecutive stalls on both sides of tile boundaries


def _aisle_runs(roads, aisles):
    from roads import simplify

    runs = []
    for owner, (fid, spec, line, _) in enumerate(roads):
        if fid not in aisles or len(line) < 2:
            continue
        line = simplify(np.asarray(line, np.float64), tol=AISLE_STRAIGHT_M)
        for a, b in zip(line[:-1], line[1:]):
            # Canonical bank and slot phase independent of a way's direction or an anchor translation.
            if tuple(a[:2]) > tuple(b[:2]):
                a, b = b, a
            length = math.hypot(*(b[:2] - a[:2]))
            if length >= LOT_SPOT_W_M:
                runs.append((owner, fid, spec.width / 2, a, b, (b[:2] - a[:2]) / length, length))
    return runs


def _is_collector(run, starts, ends, directions):
    """Perpendicular branches ending along the middle identify a lane supplying several parking rows."""
    _, _, _, a, _, u, length = run
    crosswise = np.abs(directions @ u) < .40
    tips = np.vstack((starts[crosswise], ends[crosswise])) - a[:2]
    if len(tips) < 2:
        return False
    along = tips @ u
    access = along[(np.abs(tips @ [-u[1], u[0]]) <= AISLE_BRANCH_M)
                   & (along > AISLE_BRANCH_END_M) & (along < length - AISLE_BRANCH_END_M)]
    return len(access) >= 2 and float(np.ptp(access)) >= AISLE_END_M


def _aisle_bands(roads, aisles, box):
    runs = _aisle_runs(roads, aisles)
    if not runs:
        return
    halo = np.asarray(box) + AISLE_LAYOUT_HALO_M * np.array([-1., -1., 1., 1.])
    starts, ends, directions = (np.array([r[i][:2] for r in runs]) for i in (3, 4, 5))
    for run in sorted(runs, key=lambda r: (-r[-1], str(r[1]), tuple(r[3][:2]))):
        owner, _, half, a, b, u, length = run
        n = int((length - 2 * AISLE_END_M) // LOT_SPOT_W_M)
        if n < AISLE_MIN_BAND or _is_collector(run, starts, ends, directions):
            continue
        # Place the row along the straight span with one continuous turning aisle at its open ends.
        stations = AISLE_END_M + np.arange(n + 1) * LOT_SPOT_W_M
        centre = a + ((b - a) / length) * stations[:, None]
        for side in (1.0, -1.0):
            normal = np.array([-u[1], u[0], 0.]) * side
            row = _StallRow(centre + half * normal, centre + (half + LOT_SPOT_D_M) * normal, np.ones(n, bool), pave=True)
            row.keep = _within(halo, row.footprints())
            if row.keep.any():
                yield owner, row


def _hits(paths, pts):
    """Per point of pts (k, 2): does it lie in any of the polygons (Path.contains_points)? One
    contains_points call per polygon whose bounding box meets the points' (not one per point and polygon:
    aisle_spots and lot_markings tested every stall against every building of the tile, 480k calls and
    ~3 s of a Las Vegas road tile's build, 2026-11-01)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    out = np.zeros(len(pts), bool)
    if not paths or not len(pts):
        return out
    lo, hi = pts.min(0), pts.max(0)
    for pa in paths:
        v = pa.vertices
        if not len(v):
            continue
        vlo, vhi = v.min(0), v.max(0)
        if vlo[0] > hi[0] or vlo[1] > hi[1] or vhi[0] < lo[0] or vhi[1] < lo[1]:
            continue                        # (contains_points is False for a point outside the polygon's box)
        out |= np.asarray(pa.contains_points(pts), bool).reshape(-1)
    return out


def _groups(ok):
    """Inclusive index ranges of consecutive True values in ok."""
    idx = np.flatnonzero(ok)
    if not len(idx):
        return []
    groups, start, prev = [], int(idx[0]), int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i == prev + 1:
            prev = i
        else:
            groups.append((start, prev))
            start = prev = i
    groups.append((start, prev))
    return groups


def _clip_seg(a, b, box):
    """The part of segment a..b inside box (x0, y0, x1, y1), or None. a and b are (x, y) or (x, y, z);
    z is lerped. Cohen-Sutherland."""
    x0, y0, x1, y1 = box
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    za = float(a[2]) if len(a) > 2 else 0.0
    zb = float(b[2]) if len(b) > 2 else 0.0
    oax, oay, obx, oby, oza, ozb = ax, ay, bx, by, za, zb

    def code(x, y):
        c = 0
        if x < x0:
            c |= 1
        elif x > x1:
            c |= 2
        if y < y0:
            c |= 4
        elif y > y1:
            c |= 8
        return c

    ca, cb = code(ax, ay), code(bx, by)
    for _ in range(8):
        if not (ca | cb):
            dx, dy = obx - oax, oby - oay
            den = dx * dx + dy * dy

            def at(x, y, z0):
                if den < 1e-12:
                    return z0
                t = float(np.clip(((x - oax) * dx + (y - oay) * dy) / den, 0.0, 1.0))
                return oza + t * (ozb - oza)

            return (ax, ay, at(ax, ay, oza)), (bx, by, at(bx, by, ozb))
        if ca & cb:
            return None
        c = ca or cb
        if c & 8:
            x = ax + (bx - ax) * (y1 - ay) / (by - ay or 1e-12)
            y = y1
        elif c & 4:
            x = ax + (bx - ax) * (y0 - ay) / (by - ay or 1e-12)
            y = y0
        elif c & 2:
            y = ay + (by - ay) * (x1 - ax) / (bx - ax or 1e-12)
            x = x1
        else:
            y = ay + (by - ay) * (x0 - ax) / (bx - ax or 1e-12)
            x = x0
        if c == ca:
            ax, ay, ca = x, y, code(x, y)
        else:
            bx, by, cb = x, y, code(x, y)
    return None


def _line_chunk(a, b):
    return {"m": STALL_LINE["m"], "w": round(STALL_LINE["w"], 2), "tl": STALL_LINE["tl"], "p": STALL_LINE["p"],
            "n": [[round(float(a[0]), 3), round(float(a[1]), 3), round(float(a[2]), 3)],
                  [round(float(b[0]), 3), round(float(b[1]), 3), round(float(b[2]), 3)]]}


def _boxed_chunks(segs, box, *, parking_surface=None):
    """2-point line chunks of segs [((x, y, z), (x, y, z))] clipped to the half-open tile box."""
    x0, y0, x1, y1 = box
    if x1 - x0 <= MARK_EDGE_M or y1 - y0 <= MARK_EDGE_M:
        return []
    closed = (x0, y0, x1 - MARK_EDGE_M, y1 - MARK_EDGE_M)
    out = []
    for a, b in segs:
        got = _clip_seg(a, b, closed)
        if got is None:
            continue
        p, q = got
        if math.hypot(q[0] - p[0], q[1] - p[1]) < MIN_MARK_M:
            continue
        chunk = _line_chunk(p, q)
        if parking_surface is not None:
            chunk["parking_surface"] = parking_surface
        out.append(chunk)
    return out


def drop_covered(chunks, rings):
    """The line chunks whose midpoint lies in none of the rings (a mapped lot or a building: that ground
    is marked by lot_markings, or is indoors)."""
    paths = [Path(np.asarray(r, np.float64)) for r in rings if len(np.asarray(r)) >= 3]
    if not paths:
        return list(chunks or [])
    cand, mids = [], []
    for ch in chunks or ():
        n = ch.get("n") or []
        if len(n) < 2:
            continue
        cand.append(ch)
        mids.append(((n[0][0] + n[1][0]) / 2.0, (n[0][1] + n[1][1]) / 2.0))
    if not cand:
        return []
    hit = _hits(paths, mids)            # (every midpoint at once: one at a time ~0.37 s of a Manhattan tile set)
    return [ch for ch, h in zip(cand, hit) if not h]


def _stall_overlap(a, b):
    """Separating-axis test for two rectangular stalls. Their shared paint edges may touch."""
    axes = np.stack((a[1] - a[0], a[3] - a[0], b[1] - b[0], b[3] - b[0]))
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    p, q = a @ axes.T, b @ axes.T
    return bool(np.all(np.minimum(p.max(0), q.max(0)) - np.maximum(p.min(0), q.min(0)) > .001))


def _clear_rows(candidates, blockers, corridors, *, min_band=1, occupied=None, z_at=None):
    """Accept coherent, nonintersecting rows in priority order with one use of each space."""
    from itertools import chain
    from signplacement import Context
    from signroads import Outlines

    if z_at is not None:
        candidates = list(candidates)
        if not candidates:
            return
        rectangles = [row.footprints()[row.keep, :, :2] for _, row in candidates]
        usable, _ = stall_ground(np.concatenate(rectangles), z_at)
        for (_, row), mask in zip(candidates, np.split(usable, np.cumsum([len(r) for r in rectangles[:-1]]))):
            row.keep[row.keep] = mask
    candidates = iter(candidates)
    first = next(candidates, None)
    if first is None:
        return
    occupied = defaultdict(list) if occupied is None else occupied
    rings = [r[:, :2] for b in blockers if (r := np.asarray(b, np.float64)).ndim == 2 and r.shape[1] >= 2 and len(r) >= 3]
    ground = Context(Outlines(rings))
    lanes = Context(Outlines([ring for _, ring in corridors]))
    own_outline = {owner: i for i, (owner, _) in enumerate(corridors) if owner >= 0}
    for owner, row in chain((first,), candidates):
        omit = own_outline.get(owner)
        footprints = row.footprints()[:, :, :2]
        keys = {}
        for i in np.flatnonzero(row.keep):
            r = footprints[i]
            if not lanes.clear_polygon(r, .05, omit=omit) or not ground.clear_polygon(r, .07):
                row.keep[i] = False
                continue
            x0, y0 = np.floor(r.min(0) / LOT_SPOT_D_M).astype(int)
            x1, y1 = np.floor(r.max(0) / LOT_SPOT_D_M).astype(int)
            key = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
            if any(_stall_overlap(r, other) for k in key for other in occupied.get(k, ())):
                row.keep[i] = False
            else:
                keys[i] = key
        for a, b in _groups(row.keep):
            if b - a + 1 < min_band:
                row.keep[a:b+1] = False
        if row.keep.any():
            for i in np.flatnonzero(row.keep):
                for k in keys[i]:
                    occupied[k].append(footprints[i])
            yield row


def _road_corridors(roads, drives=()):
    from signroads import polygon

    corridors = [(i, polygon(np.asarray(points), spec.width)) for i, (_, spec, points, _) in enumerate(roads)
                 if len(points) >= 2 and spec.width > 0.]
    corridors.extend((-1, polygon(np.asarray(ch['n']), ch['w'])) for ch in drives if len(ch.get('n', ())) >= 2)
    return corridors


def _row_spots(rows, box, z_at=None):
    result = []
    for row in rows:
        points = row.footprints()[row.keep].mean(1)
        nose = (row.head - row.entry)[0, :2]
        h = round(math.degrees(dmath.atan2(nose[1], nose[0])) % 360., 1)
        result.extend([float(x), float(y), float(z), h, 1] for x, y, z in points if _owns(box, x, y))
    result = result[:LOT_MAX_PER_TILE]
    if z_at is not None and result:
        points = np.asarray(result)[:, :2]
        for spot, z in zip(result, z_at(*points.T)):
            spot[2] = float(z)
    return [[round(x, 2), round(y, 2), round(z, 2), h, kind] for x, y, z, h, kind in result]


def _row_paint(rows, box, z_at=None, *, with_paving=False):
    ground_segments, paved_segments = [], []
    for row in rows:
        if not row.paint:
            continue
        segments = paved_segments if with_paving and row.pave else ground_segments
        for a, b in _groups(row.keep):
            segments.extend(zip(row.entry[a:b+2], row.head[a:b+2]))
            if row.head_line:
                segments.append((row.head[a], row.head[b+1]))
    chunks = _boxed_chunks(ground_segments, box, parking_surface="ground")
    chunks.extend(_boxed_chunks(paved_segments, box, parking_surface="frontage"))
    if z_at is not None and chunks:
        points = np.array([n[:2] for c in chunks for n in c['n']])
        z = np.asarray(z_at(*points.T)).reshape(-1, 2)
        for c, (za, zb) in zip(chunks, z):
            c['n'][0][2], c['n'][1][2] = round(float(za), 3), round(float(zb), 3)
    return chunks


def _pave_rows(rows):
    from streetfront import _paving

    for row in rows:
        if row.pave and row.paint:
            for a, b in _groups(row.keep):
                nose = row.head[a, :2] - row.entry[a, :2]
                near = row.entry[[a, b+1], :2] - .15 * nose / LOT_SPOT_D_M
                yield _paving(np.vstack((near, row.head[[b+1, a], :2])), 'road_asphalt')


def _plain_lot_rows(rings, box, blockers, roads_xy, z_at):
    from signroads import polygon

    outlines = [(-1, polygon(np.asarray(line), LOT_ROAD_CLEAR_M * 2)) for line in roads_xy if len(line) >= 2]
    bands = ((None, row) for ring in rings for row in _lot_bands(ring, box))
    return list(_clear_rows(bands, blockers, outlines, z_at=z_at))


def lot_spots(rings, box, z_at, blockers=(), roads_xy=()):
    """Car centres for regular stalls inside mapped outlines with no aisle network supplied."""
    return _row_spots(_plain_lot_rows(rings, box, blockers, roads_xy, z_at), box, z_at)


def lot_markings(rings, box, z_at, blockers=(), roads_xy=()):
    """Paint the same regular stall geometry used for lot_spots."""
    return _row_paint(_plain_lot_rows(rings, box, blockers, roads_xy, z_at), box, z_at)


def aisle_layout(roads, aisles, box, blockers=(), lots=(), *, ground=None):
    """Car centres and paint for bays served by mapped aisles, using a shared clearance pass."""
    rows = list(_clear_rows(_aisle_bands(roads, aisles, box), [*blockers, *lots], _road_corridors(roads),
                            min_band=AISLE_MIN_BAND, z_at=ground))
    return _row_spots(rows, box, ground), _row_paint(rows, box, ground)


def aisle_spots(roads, aisles, box, blockers=(), lots=()):
    return aisle_layout(roads, aisles, box, blockers, lots)[0]


def aisle_markings(roads, aisles, box, blockers=(), lots=()):
    return aisle_layout(roads, aisles, box, blockers, lots)[1]


def _assign_lots(row, lots, lot_bounds):
    """Return the mapped lot holding each stall, discarding stalls that cross a parcel boundary."""
    from signplacement import Context

    xy = row.footprints()[:, :, :2]
    matched = np.full(len(xy), -1, int)
    if not lots:
        return matched
    outlines = Context(lots)
    for i in np.flatnonzero(row.keep):
        r = xy[i]
        lo, hi = r.min(0), r.max(0)
        nearby = np.flatnonzero(((lot_bounds[:, 0] <= hi) & (lot_bounds[:, 1] >= lo)).all(axis=1))
        for j in nearby:
            if _inside(lots[j], r[None])[0]:
                matched[i] = j
                break
        else:
            if len(nearby) and not outlines.clear_polygon(r, .02):
                row.keep[i] = False
    return matched


def finish_layout(frame, tx, ty, md, ground, items, existing, near_roads, aisles, *, drives=(), building_rings=(), separate_bays=False):
    """One site plan for paint and gameplay parking, with mapped access geometry taking precedence."""
    import roads

    box = roads.tile_bbox(tx, ty)
    blockers = [np.asarray(r)[:, :2] for r in building_rings]
    blockers += [spec.ring + np.array(box[:2]) for spec, *_ in (items or ()) if getattr(spec, 'ring', None) is not None]
    bays = [] if separate_bays else None
    unpaved, holes = [], []
    try:
        layers = [md.cell(k, layers=('infrastructure',), kind='demand').layers.get('infrastructure')
                  for k in roads.cells_of_tile(frame, tx, ty, margin=AISLE_LAYOUT_HALO_M)]
    except (OSError, RuntimeError):
        layers = []
    paved = lot_rings(frame, layers, bay_rings=bays, unpaved=unpaved, holes=holes)
    lots = paved + unpaved
    if not aisles and not lots:
        return existing, []
    blockers += [*(bays or ()), *holes]
    corridors = _road_corridors(near_roads, drives)
    occupied = defaultdict(list)
    # Existing aisles supply the row orientation and entrances. A separate grid is used for lots described only by area.
    lot_bounds = np.array([(r.min(0), r.max(0)) for r in lots])
    served, rows = set(), []
    candidates = _aisle_bands(near_roads, aisles, box)
    def fitted():
        for owner, row in candidates:
            row.lots = _assign_lots(row, lots, lot_bounds)
            yield owner, row

    for row in _clear_rows(fitted(), blockers, corridors, min_band=AISLE_MIN_BAND, occupied=occupied, z_at=ground):
        matched = row.lots[row.keep]
        served.update(m for m in matched if m >= 0)
        hard = np.ones(len(row.keep), bool)
        hard[row.keep] = matched < len(paved)
        if np.any(row.keep & ~hard):
            rows.append(_StallRow(row.entry, row.head, row.keep & ~hard, paint=False))
            row.keep &= hard
        rows.append(row)

    inferred = ((None, row) for idx, ring in enumerate(paved) if idx not in served
                for row in _lot_bands(ring, box))
    rows.extend(_clear_rows(inferred, blockers + unpaved, corridors, occupied=occupied, z_at=ground))
    # Keep the previous game-only parking on gravel and other soft surfaces.
    for idx, ring in enumerate(unpaved, start=len(paved)):
        if idx not in served:
            for row in _clear_rows(((None, row) for row in _lot_bands(ring, box)), blockers, corridors,
                                   occupied=occupied, z_at=ground):
                row.paint = False
                rows.append(row)
    marks = [*_pave_rows(rows), *_row_paint(rows, box, ground, with_paving=True)]
    if existing is None:
        return None, marks
    pts = np.asarray([r[:2] for r in existing]).reshape(-1, 2)
    hit = _hits([Path(r) for r in blockers + lots if len(r) >= 3], pts)
    existing = [r for r, covered in zip(existing, hit) if not (covered and (separate_bays or len(r) > 4 and r[4] == 1))]
    return existing + _row_spots(rows, box, ground), marks

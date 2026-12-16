"""Mapped chain-link fences and noise walls (Overture infrastructure lines).

OpenStreetMap's barrier=fence with fence_type=chain_link, and barrier=wall with wall=noise_barrier (or
barrier=noise_barrier), kept on the feature's class and in source_tags; stone walls (wall=dry_stone ...) as
stone meshes (stone_walls). In France with PR #505's European road details on (streetfront.country_at_tile), the
mapped fences, walls and hedges use measured ground sections (boundarymesh), bridges keep Forest panels and yards get inferred
boundaries (inferred_rows). Other fences and walls are left out. Straight stock panels along the line: West Coast USA's chain-link panel (s_chainlink_old, 2.04 m,
origin at its forward end) and its concrete noise blocker (s_concrete_noiseblocker, 4 m along local +y,
origin at one end). A panel is kept when its centre is in the tile, so a line split across tiles is not
drawn twice.
"""
import json
import logging
import math
import os

import numpy as np
import dmath
import dnp

import mapcells
import mapgeom
from guardrails import DECK_AUTO_SNAP_TOLERANCE_M, DECK_WIDE_REACH_M, _deck_level_hint, _surface_info

log = logging.getLogger("earthd.fences")

G_CHAIN, G_WALL = "chainlink", "noisewall"
G_FR_WALL = "fr_noisewall"
WALL_GROUPS = {G_WALL, G_FR_WALL}
G_HEDGE = "fr_hedge"           # (PR #505: French hedges, the stock shrub)
# s_chainlink_old: x -2.02..0.02, z -0.16..1.60. The centre is 1 m behind the origin along local +x.
CHAIN_LEN, CHAIN_OX, CHAIN_H, CHAIN_LIFT = 2.04, 1.0, 1.76, 0.16
# s_concrete_noiseblocker: x 0..2.5 (thickness), y 0..4 (along the wall), z 0..2.4. Centre (1.25, 2).
WALL_LEN, WALL_ALONG, WALL_ACROSS, WALL_H = 4.0, 2.0, 1.25, 2.4
# French acoustic panels have a centred pivot and clear glazing above a low plinth.
FR_WALL_HALF_M, FR_WALL_JOIN_M = .16, .04
FR_WALL_OPAQUE_H, FR_WALL_SINK_M = .34, .35
FR_WALL_RAIL_CLEAR_M = .25
FR_WALL_RAIL_SHIFT_M = 3.5
FR_WALL_TAPER_M = .35     # at most this much crosswise shift between neighbouring 4 m panels
PANEL_MAX_GRADE = .70     # an abrupt terrain step is not a reason to tip the model onto its side
# its flat face is the full-height one at local x = 2.5; the other side has a 0.48 m base and a slope up
# (the mesh: 9.6 m2 of face at +x against 2.0 m2 at -x), so a panel is laid with local +x toward the road.
# A noise wall stands off the carriageway it runs along, not on the mapped line the way happens to have: the line
# follows the real deck's outer edge, which is a shoulder's width outside the carriageway drawn here. It is laid
# along the carriageway, WALL_EDGE_M beyond its painted edge, with the flat face toward it.
WALL_EDGE_M = 0.5           # m between the carriageway's edge and the wall's face (its inner side)
WALL_FIT_REACH_M = 20.0     # m: a wall farther from every carriageway keeps its mapped line
WALL_FIT_MAX_DEG = 40.0     # a wall this far off the carriageway's direction is not laid along it
WALL_ACROSS_DEG = 50.0      # ... and over the carriageway: never drawn, the wall must not cross the road
WALL_ON_ROAD_M = 0.3        # m past a carriageway's edge no wall panel stands, whatever its direction (GitHub #1022)
WALL_LEVEL_M = 3.0          # m: a carriageway this far above or below the wall is not the one it runs along
WALL_DECK_REACH_M = 4.0     # m past a deck's edge a bridge wall (its own layer/bridge tags) still stands on it
                            # (a road passing under a rail viaduct)
CHAIN_TYPES = {"chain_link", "chainlink", "chain-link", "chain"}
NOISE_TYPES = {"noise_barrier", "noisebarrier", "sound_barrier"}
BBOX_PAD_M = 8.0
ALONG_EDGE_M = 4.0      # m past a deck's edge an untagged barrier running along it is its parapet (ALONG_*)
ALONG_DEG = 15.0        # within this angle of the deck's direction
ALONG_FRAC = 0.7        # ... for this share of its panels
PARAPET_ON = os.environ.get("BNE_FENCE_PARAPET", "on") != "off"
CHAIN_OFF_ROAD_ON = os.environ.get("BNE_FENCE_OFF_ROAD", "on") != "off"
OUTLINE_PAD_M = 1.0     # m past a bridge outline's edge a barrier along it still counts as on it (both mapped by hand)
# PR #505 (exencendre): French boundary panels and hedges
PANEL_M = 2.2
# The two dressed-stone models have a continuous 2 cm buried base. The
# composed models have a 5 cm plinth and slightly deeper posts.
FR_PANEL_HALF_M = .16
FR_PANEL_BASE_M = {"limestone": .02, "dark_stone": .02}
FR_PANEL_BURY_M = .025
HEDGE_STEP_M = 1.15
# The Forest instance scales the stock shrub uniformly, including its crown.
HEDGE_CROWN_PER_M = 1.0
HEDGE_ROAD_MARGIN_M = .15
HEDGE_SHIFT_M = 2.5
FR_HEIGHTS = {"limestone": .95, "dark_stone": .94, "brick": 1.05, "iron": 1.23, "mesh": 1.14,
              "wood": 1.16, "slats": 1.12, "rails": 1.19, "trim": 1.70}
FR_PALETTES = {
    "alsace": ("wood", "mesh", "rails", "iron", "wood", "limestone"),
    "east": ("wood", "mesh", "iron", "rails", "limestone"),
    "north": ("brick", "brick", "rails", "mesh", "slats"),
    "loire": ("slats", "iron", "rails", "mesh", "slats", "limestone"),
    "southwest": ("iron", "mesh", "iron", "limestone", "wood"),
    "central": ("iron", "mesh", "wood", "rails", "dark_stone"),
    "brittany": ("mesh", "wood", "rails", "slats", "dark_stone"),
    "normandy": ("wood", "mesh", "limestone", "iron"),
    "paris_basin": ("iron", "rails", "limestone", "mesh"),
    "mediterranean": ("iron", "limestone", "slats", "mesh"),
    "alpine": ("wood", "rails", "dark_stone", "mesh"),
    "pyrenees": ("dark_stone", "wood", "iron", "mesh"),
    "basque": ("wood", "iron", "limestone", "mesh"),
    "toulouse": ("brick", "iron", "rails", "mesh"),
}
FR_WALLS = {"north": "brick", "toulouse": "brick", "central": "dark_stone", "alpine": "dark_stone",
            "brittany": "dark_stone", "pyrenees": "dark_stone"}



def _tags(feats, i):
    """source_tags of feature i as a lower-case dict, or {}."""
    tags = feats.attrs.get("tags")
    if tags is None:
        return {}
    try:
        values = json.loads(str(tags[i]))
    except (TypeError, ValueError):
        return {}
    if not isinstance(values, dict):
        return {}
    return {str(k).strip().lower(): str(v).strip().lower() for k, v in values.items()}


def _fence_deck_hint(feats, i):
    hint = _deck_level_hint(feats, i)
    if hint is not None:
        return hint
    # Overture can carry the OSM layer only in the feature's own level.
    try:
        level = float(np.asarray(feats.attrs.get("level"))[i])
    except (TypeError, ValueError, IndexError):
        return None
    return True if level > 0 else (False if level < 0 else None)


def is_ground_boundary(feats, i, tags):
    """Only ground-level boundaries and openings can own part of a garden."""
    if (tags.get("location") in {"underground", "underwater", "underground_passage"}
            or tags.get("tunnel") in {"yes", "true", "1"} or _fence_deck_hint(feats, i)):
        return False
    levels = feats.attrs.get("level")
    for layer in (tags.get("layer"), tags.get("level"), levels[i] if levels is not None else None):
        try:
            if math.isfinite(float(layer)) and float(layer) != 0.:
                return False
        except (TypeError, ValueError):
            continue
    return True


def _measurement(value, low, high, field):
    """Single OSM measure in metres. Ambiguous units and lists are unknown."""
    if value is None or value == "":
        return None
    import fast
    fast.require(0, "boundary_metres")
    metres = fast._ef.boundary_metres(str(value), low, high)
    if metres is None:
        log.debug("mapped boundary: invalid %s %r", field, str(value)[:64])
    return metres


def gate_radius(feats, i, tags=None):
    """Clear half span of a mapped access, or None for a different object/level."""
    cls = str(feats.attrs["class"][i]).lower() if feats.attrs.get("class") is not None else ""
    tags = _tags(feats, i) if tags is None else tags
    kind = tags.get("barrier") or cls
    if kind not in STONE_GATE_TYPES | {"sliding_gate", "entrance", "stile", "turnstile", "cycle_barrier"}:
        return None
    if kind == "entrance" and not tags.get("barrier"):
        subtypes = feats.attrs.get("subtype")
        if subtypes is not None and subtypes[i] == "building":
            return None
    if not is_ground_boundary(feats, i, tags):
        return None
    width = _measurement(tags.get("width") or tags.get("maxwidth:physical"), .4, 24., "gate width")
    if width:
        return width / 2. + .10
    return .75 if kind in {"kissing_gate", "stile", "turnstile"} else STONE_GATE_GAP_M


def kind_of(feats, i, tags=None):
    """'chainlink' or 'noisewall' when the mapped line is one, else None."""
    classes = feats.attrs.get("class")
    cls = str(classes[i]).strip().lower() if classes is not None else ""
    tags = _tags(feats, i) if tags is None else tags
    barrier = tags.get("barrier", "")
    fence_type = tags.get("fence_type") or tags.get("fence:type") or ""
    wall = tags.get("wall") or ""
    if cls in CHAIN_TYPES or barrier in CHAIN_TYPES or fence_type in CHAIN_TYPES:
        return G_CHAIN
    if cls in ("fence",) or barrier == "fence":
        return G_CHAIN if fence_type in CHAIN_TYPES else None
    if cls in NOISE_TYPES or barrier in NOISE_TYPES or wall in NOISE_TYPES:
        return G_WALL
    return None


def _yaw(dx, dy):
    """Degrees that turn a Forest item's local +x toward (dx, dy)."""
    return math.degrees(dmath.atan2(dy, dx)) % 360.0


def _centres(line, length):
    """(centre (2,), unit tangent) every `length` metres along a polyline, the first half a panel in."""
    line = np.asarray(line, np.float64)
    if len(line) < 2:
        return
    step = np.diff(line, axis=0)
    seglen = dnp.hypot(step[:, 0], step[:, 1])
    total = float(seglen.sum())
    if total < length * 0.5:
        return
    arc = np.concatenate(([0.0], np.cumsum(seglen)))
    s = length * 0.5
    while s <= total - length * 0.25:
        k = min(max(int(np.searchsorted(arc, s, side="right") - 1), 0), len(line) - 2)
        span = max(float(arc[k + 1] - arc[k]), 1e-9)
        t = (s - float(arc[k])) / span
        p = line[k] + t * (line[k + 1] - line[k])
        yield p[:2], step[k] / span
        s += length


def _place(group, centre, tangent):
    """(x, y, yaw) of one panel whose centre sits on the mapped line."""
    tx, ty = float(tangent[0]), float(tangent[1])
    cx, cy = float(centre[0]), float(centre[1])
    if group == G_CHAIN:
        return cx + CHAIN_OX * tx, cy + CHAIN_OX * ty, _yaw(tx, ty)
    if group == G_FR_WALL:
        return cx, cy, _yaw(ty, -tx)
    # the noise wall's long axis is local +y, so local +x points to the right of the line
    return (cx - WALL_ACROSS * ty - WALL_ALONG * tx, cy + WALL_ACROSS * tx - WALL_ALONG * ty,
            _yaw(ty, -tx))


def noise_face(row, *, endpoint_heights=False):
    """Return the road-facing endpoints and opaque Z limits of an emitted wall row."""
    group, x, y, z, _, _, height, *_ = row
    scale = height / WALL_H
    if group == G_FR_WALL:
        front, along = FR_WALL_HALF_M, -WALL_ALONG-FR_WALL_JOIN_M
        length, base, top = -2.*along, -FR_WALL_SINK_M, FR_WALL_OPAQUE_H
    elif group == G_WALL:
        front, along, length, base, top = 2 * WALL_ACROSS, 0., WALL_LEN, 0., WALL_H
    else:
        raise ValueError(f'Not a noise wall: {group}')
    side, axis, up = _row_basis(row)
    start = np.array([x, y, z]) + scale*(side*front+axis*along)
    ends = np.stack((start, start+scale*length*axis))
    if endpoint_heights:
        # At a fixed XY on the plane, the top of a tilted plinth shifts along
        # the wall as well as up. Account for that shift in its height there.
        return ends[:, :2], ends[:, 2]+scale*base/up[2], ends[:, 2]+scale*top/up[2]
    return ends[:, :2], ends[:, 2].mean()+scale*base/up[2], ends[:, 2].mean()+scale*top/up[2]


def _row_basis(row):
    if len(row) >= 17:
        return np.asarray(row[8:17]).reshape(3, 3)
    angle = math.radians(row[4])
    c, s = dmath.cos(angle), dmath.sin(angle)
    return np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])


def _deck_ends(centres, axes, ends, heights, decks):
    """Sample the same longitudinally aligned deck that supports the panel centre."""
    import furniture

    best = np.full(len(centres), np.inf)
    samples = np.full((len(centres), 2), np.nan)
    for deck in decks:
        line = np.asarray(deck.get('n', ()), float)
        if line.ndim != 2 or line.shape[1] < 3 or len(line) < 2:
            continue
        at, direction = furniture._at(line, furniture._project(line, centres))
        distance = dnp.norm(at[:, :2]-centres, axis=1)
        match = ((distance < best) & (distance <= float(deck.get('w', 0.))/2+DECK_WIDE_REACH_M)
                 & (abs(at[:, 2]-heights) < .08) & (abs((axes*direction).sum(1)) >= .6))
        if match.any():
            probes = ends[match].reshape(-1, 2)
            z = furniture._at(line, furniture._project(line, probes))[0][:, 2].reshape(-1, 2)
            samples[match], best[match] = z, distance[match]
    return samples


def _ground_samples(frame, elev, points):
    lat, lon, _ = frame.enu_to_geodetic(*points.T, 0.)
    return np.asarray(frame.geodetic_to_enu(lat, lon, np.asarray(elev(lat, lon), float))[2])


def _slope_rows(rows, ground, decks=(), elevated=()):
    """Fit each rigid panel's base to its longitudinal chord and keep its joins and pivot."""
    from dem import DemUnavailable
    import revisit

    shapes = {G_CHAIN: (CHAIN_H, CHAIN_LEN, (-CHAIN_OX, 0., -CHAIN_LIFT), .04, 0.),
              G_WALL: (WALL_H, WALL_LEN, (WALL_ACROSS, WALL_ALONG, 0.), WALL_ACROSS, 0.),
              G_FR_WALL: (WALL_H, WALL_LEN, (0., 0., 0.), FR_WALL_HALF_M, FR_WALL_SINK_M-.04)}
    shapes.update({f'fr_fence_{style}': (height, PANEL_M, (0., 0., 0.), .32 if style == "trim" else FR_PANEL_HALF_M,
                                        FR_PANEL_BASE_M.get(style, .05)-FR_PANEL_BURY_M)
                   for style, height in FR_HEIGHTS.items()})
    panels = [(i, row, shapes[row[0]]) for i, row in enumerate(rows) if row[0] in shapes]
    if not panels:
        return rows
    indices, source, model = zip(*panels)
    height, length, pivots, depth, sink = map(np.asarray, zip(*model))
    lifts = np.array([r[0] in WALL_GROUPS for r in source])
    scale = np.array([r[6] for r in source])/height
    base = np.array([r[1:4] for r in source])
    flat = np.array([_row_basis(r) for r in source])
    centres = base+(pivots[:, :, None]*scale[:, None, None]*flat).sum(axis=1)
    along = flat[np.arange(len(source)), lifts.astype(int), :2]
    across = flat[np.arange(len(source)), (~lifts).astype(int), :2]
    half = scale*length/2
    ends = centres[:, None, :2] + along[:, None, :]*half[:, None, None]*np.array([-1., 1.])[None, :, None]
    on_deck = np.asarray(elevated, bool)[np.array(indices)] if len(elevated) else np.zeros(len(indices), bool)
    samples = np.full((len(source), 2), np.nan)
    if on_deck.any():
        samples[on_deck] = _deck_ends(centres[on_deck, :2], along[on_deck], ends[on_deck], centres[on_deck, 2], decks)
    land = ~on_deck
    try:
        if land.any():
            samples[land] = ground(ends[land].reshape(-1, 2)).reshape(-1, 2)
        grade = np.clip((samples[:, 1]-samples[:, 0])/(2*half), -PANEL_MAX_GRADE, PANEL_MAX_GRADE)
        grade[abs(grade) < .006] = 0.
        ratios = np.sqrt(1.+dnp.sq(np.where(np.isfinite(grade), grade, 0.)))
        # Keep the deeper, scaled panel's near face at the original road setback.
        shift = flat[:, 0, :2]*((ratios-1.)*scale*depth*lifts)[:, None]
        centres[:, :2] -= shift
        # Probe along both faces as well as the centreline. On a terrace, a
        # terrain triangle between the posts can sit below the panel's chord.
        selected = np.flatnonzero(land & np.isfinite(grade))
        if len(selected):
            reach = across[selected]*(depth[selected]*scale[selected]*ratios[selected])[:, None]
            stations = half[selected, None]*np.linspace(-1., 1., 5)
            centreline = centres[selected, None, :2] + along[selected, None, :]*stations[:, :, None]
            probes = centreline[:, :, None] + reach[:, None, None, :]*np.array([-1., 0., 1.])[None, None, :, None]
            terrain = ground(probes.reshape(-1, 2)).reshape(probes.shape[:-1])
            roots = np.minimum(samples[selected].mean(1), terrain[:, 2, 1])
            residual = terrain.min(axis=2) - grade[selected, None]*stations
            buried = sink[selected] * scale[selected] * dnp.sq(ratios[selected])
            centres[selected, 2] = np.fmin(roots, residual.min(1)+buried)
    except DemUnavailable:
        # A panel can extend into an unavailable DEM tile even when its pivot
        # is available. Keep the previously anchored rows and retry this tile.
        revisit.fault(here=True)
        return rows
    rows = list(rows)
    for j, i in enumerate(indices):
        g = grade[j]
        if not np.isfinite(g) or (g == 0. and abs(centres[j, 2]-base[j, 2]-scale[j]*pivots[j, 2]) < .016):
            continue
        ratio = ratios[j]
        size = scale[j]*ratio
        basis = flat[j].copy()
        basis[int(lifts[j])] = np.r_[along[j], g]/ratio
        basis[2] = np.cross(basis[0], basis[1])
        origin = centres[j]-dnp.matmul(pivots[j]*size, basis)
        row = list(source[j])
        row[1:4] = [round(float(v), 2) for v in origin]
        row[6] = float(height[j]*size)
        if g:
            row.extend(round(float(v), 8) for v in basis.ravel())
        rows[i] = row
    return rows


def _rail_footprints(rows):
    from guardrails import ALL_GROUPS, G_JERSEY, G_JERSEY_END

    a, b, width = [], [], []
    for row in rows:
        if len(row) < 17:
            continue
        group = int(row[0])
        if not 0 <= group < len(ALL_GROUPS) or not ALL_GROUPS[group].startswith(("guardrail", "jersey", "cable")):
            continue
        concrete = group in (G_JERSEY, G_JERSEY_END)
        point = np.asarray(row[1:4], np.float64)
        arm = np.asarray(row[11:14] if concrete else row[8:11], np.float64) * 1.5
        a.append(point - arm)
        b.append(point + arm)
        width.append(.42 if concrete else .36)
    return np.asarray(a).reshape(-1, 3), np.asarray(b).reshape(-1, 3), np.asarray(width)


def _outside_rails(centre, tangent, outward, z, rails):
    """Outward movement needed beside rails intersecting this panel's station and level."""
    a, b, half = rails
    if not len(a):
        return 0.
    margin = FR_WALL_HALF_M + half + FR_WALL_RAIL_CLEAR_M
    ab = b - a
    relative = a[:, :2] - centre
    sa = dnp.matmul(relative, tangent)
    ds = dnp.matmul(ab[:, :2], tangent)
    sb = sa + ds
    reach = WALL_ALONG + FR_WALL_JOIN_M + margin
    near = ((np.minimum(sa, sb) <= reach) & (np.maximum(sa, sb) >= -reach) &
            (np.minimum(a[:, 2], b[:, 2]) <= z + WALL_LEVEL_M) &
            (np.maximum(a[:, 2], b[:, 2]) >= z - WALL_LEVEL_M))
    if not near.any():
        return 0.
    sa, ds, reach, margin = sa[near], ds[near], reach[near], margin[near]
    moving = abs(ds) > 1e-6
    safe_ds = np.where(moving, ds, 1.)
    low = np.where(moving, np.clip((-reach-sa)/safe_ds, 0., 1.), 0.)
    high = np.where(moving, np.clip((reach-sa)/safe_ds, 0., 1.), 1.)
    lateral = dnp.matmul(relative[near], outward)
    step = dnp.matmul(ab[near, :2], outward)
    first, last = lateral + low*step, lateral + high*step
    nearest, furthest = np.minimum(first, last), np.maximum(first, last)
    conflict = (nearest <= margin) & (furthest >= -margin)
    return max(0., float(np.max((furthest + margin)[conflict], initial=0.)))


def _place_french_run(pending, original, moves):
    """Keep neighbouring panels joined where an individual rail requires extra setback."""
    if not moves:
        return
    indexes, normals, axes, shifts = map(np.asarray, zip(*moves))
    linked = np.array([b == a+1 and pending[a][7:9] == pending[b][7:9]
                       for a, b in zip(indexes[:-1], indexes[1:])], bool)
    linked &= (normals[:-1]*normals[1:]).sum(axis=1) > .9
    for i in range(1, len(shifts)):
        if linked[i-1]:
            shifts[i] = max(shifts[i], shifts[i-1] - FR_WALL_TAPER_M)
    for i in range(len(shifts)-2, -1, -1):
        if linked[i]:
            shifts[i] = max(shifts[i], shifts[i+1] - FR_WALL_TAPER_M)
    centres = original[indexes] + normals*shifts[:, None]
    for i, j in enumerate(indexes):
        a = i-1 if i and linked[i-1] else i
        b = i+1 if i < len(linked) and linked[i] else i
        axis = axes[i]
        if a != b and abs(shifts[b] - shifts[a]) > .01:
            # Turn only as much as the taper requires. The mapped line and
            # carriageway can bend at different points at an interchange.
            along = float(dnp.matmul(original[indexes[b]] - original[indexes[a]], axis))
            slope = math.copysign(1., along) * (shifts[b] - shifts[a]) / (WALL_LEN * (b-a))
            axis = (axis + slope*normals[i]) / dmath.sqrt(1. + slope*slope)
        p = pending[j]
        px, py, yaw = _place(p[0], centres[i], axis)
        pending[j] = (p[0], px, py, yaw, px, py) + p[6:10] + tuple(axis)


def _in_outlines(rings, pts):
    """Which points lie in one of the rings ((k, 2) bridge outlines) or within OUTLINE_PAD_M of its edge."""
    from polygon import contains_points
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    m = np.zeros(len(pts), bool)
    for ring in rings:
        m |= np.asarray(contains_points(ring, pts), bool)
        a, b = ring[:-1], ring[1:]
        d = b - a
        l2 = np.maximum(np.sum(d * d, axis=1), 1e-12)
        t = np.clip(np.sum((pts[:, None, :] - a[None]) * d[None], axis=2) / l2[None], 0.0, 1.0)
        near = a[None] + t[:, :, None] * d[None]
        m |= dnp.hypot(pts[:, None, 0] - near[:, :, 0], pts[:, None, 1] - near[:, :, 1]).min(axis=1) <= OUTLINE_PAD_M
    return m


def _on_road(points, z, roads):
    """Which XY points (at heights z) stand on a carriageway of roads (build_tile's (fid, spec, centreline (k, 3), _))
    at their own level (WALL_LEVEL_M): within its half width + WALL_ON_ROAD_M. Pure."""
    hit = np.zeros(len(points), bool)
    for r in roads:
        try:
            pts = np.asarray(r[2] if len(r) > 2 else r, np.float64)
            wide = float(getattr(r[1] if len(r) > 1 else None, "width", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 2 or wide <= 0:
            continue
        a, b = pts[:-1, :2], pts[1:, :2]
        d = b - a
        l2 = np.maximum((d * d).sum(1), 1e-12)
        v = points[:, None, :] - a[None, :, :]
        t = np.clip((v * d[None]).sum(2) / l2[None], 0.0, 1.0)
        q = a[None, :, :] + t[:, :, None] * d[None, :, :]
        dm = dnp.hypot(q[:, :, 0] - points[:, None, 0], q[:, :, 1] - points[:, None, 1])
        k = np.argmin(dm, axis=1)
        rr = np.arange(len(points))
        zq = pts[k, 2] + t[rr, k] * (pts[k + 1, 2] - pts[k, 2])
        hit |= (dm[rr, k] < wide / 2.0 + WALL_ON_ROAD_M) & (np.abs(zq - z) <= WALL_LEVEL_M)
    return hit


def _along_deck(points, tangents, decks):
    """(distance from the nearest deck's centreline, its half width, |cos| of the angle between tangents and the
    deck there) for XY points (inf, 0, 0 with no deck within its half width + DECK_WIDE_REACH_M). Pure."""
    n = len(points)
    dist, half, cosa = np.full(n, np.inf), np.zeros(n), np.zeros(n)
    for deck in decks or ():
        line = np.asarray(deck.get("n", ()), np.float64)
        if line.ndim != 2 or len(line) < 2:
            continue
        a, b = line[:-1, :2], line[1:, :2]
        d = b - a
        l2 = np.maximum((d * d).sum(1), 1e-12)
        v = points[:, None, :] - a[None, :, :]
        t = np.clip((v * d[None]).sum(2) / l2[None], 0.0, 1.0)
        q = a[None, :, :] + t[:, :, None] * d[None, :, :]
        dm = dnp.hypot(q[:, :, 0] - points[:, None, 0], q[:, :, 1] - points[:, None, 1])
        k = np.argmin(dm, axis=1)
        rr = np.arange(n)
        dk = dm[rr, k]
        h = float(deck.get("w", 0.0) or 0.0) / 2.0
        take = (dk < dist) & (dk <= h + DECK_WIDE_REACH_M)
        if take.any():
            seg = d[k] / np.sqrt(l2[k])[:, None]
            c = np.abs((seg * tangents).sum(1))
            dist[take], half[take], cosa[take] = dk[take], h, c[take]
    return dist, half, cosa


# PR #505 (exencendre): French boundaries
def french_panel(cls, tags, region, fid):
    """Choose a model for an existing boundary. The regional mix fills missing appearance tags."""
    import furniture

    kind = tags.get("barrier") or cls
    if kind == "hedge":
        return "hedge"
    mat = tags.get("material", "")
    style = tags.get("fence_type") or tags.get("fence:type") or ""
    wall = tags.get("wall", "")
    if kind == "wall":
        if wall in {"retaining", "retaining_wall", "seawall", "flood_wall", "dyke", "castle_wall"}:
            return None
        if mat == "brick" or wall == "brick":
            return "brick"
        if mat in {"concrete", "plaster"}:
            return "limestone"
        return FR_WALLS.get(region, "limestone")
    if kind not in {"fence", *CHAIN_TYPES}:
        return None
    if mat == "wood" or style in {"wood", "wooden", "paling", "picket"}:
        return "wood"
    if mat in {"plastic", "pvc"} or style == "plastic":
        return "slats"
    if style in CHAIN_TYPES | {"wire", "wire_mesh", "welded_mesh", "mesh"} or kind in CHAIN_TYPES:
        return "mesh"
    if style in {"railings", "railing", "wrought_iron"} or mat in {"iron", "wrought_iron"}:
        return "iron"
    if mat in {"metal", "steel", "aluminium"}:
        return "rails"
    options = FR_PALETTES.get(region, FR_PALETTES["central"])
    return options[int(furniture._h01("fr-fence", fid) * len(options))]


def _panels(line, spacing=PANEL_M):
    """Centre, axis and length, fitting each segment without extending past its ends."""
    import roads
    line = roads.simplify(np.c_[line, np.zeros(len(line))], .08)[:, :2]
    for a, b in zip(line[:-1], line[1:]):
        d = b - a
        length = float(dnp.norm(d))
        if length < .66:
            continue
        count = math.ceil(length / spacing)
        for i in range(count):
            yield a + d * ((i + .5) / count), d / length, length / count


def _french_panel_row(style, centre, direction, length):
    if style == "hedge":
        # The stock East Coast shrub has a broad crown. Use its height for a planted row and
        # overlap the foliage, so a mapped hedge reads continuously along bends and slopes.
        return G_HEDGE, *centre, _yaw(*direction), 1.8 + .18 * dmath.sin(float(centre.sum()) * .7), 0.
    return ("fr_fence_" + style, *centre, _yaw(*direction),
            FR_HEIGHTS[style] * length / PANEL_M, 0.)


def _french_panels(style, line):
    if style == "hedge":
        # Place along the whole arc instead of one shrub per short vertex-to-vertex span.
        return ((centre, tangent, HEDGE_STEP_M) for centre, tangent in _centres(line, HEDGE_STEP_M))
    return _panels(line)


def _forest_rows(pending, z):
    def drawn_yaw(group, x, y, yaw):
        if group == G_HEDGE:
            # Rotate the stock shrub independently of the row. The road clearance
            # is calculated beforehand with the unrotated tangent and a circular crown.
            seed = (round(x * 16) * 73856093) ^ (round(y * 16) * 19349663)
            yaw += seed % 360
        return round(yaw, 1) % 360.

    return [[group, round(x, 2), round(y, 2), round(float(zz) + lift, 2), drawn_yaw(group, x, y, yaw), 1., height, 0.]
            for (group, x, y, yaw, height, lift), zz in zip(pending, z)]


def _clear_hedges(rows, carriageways):
    """Leave room for the entire crown. Recede from a roadside edge, and leave crossings open."""
    import roads

    hedges = [i for i, r in enumerate(rows) if r[0] == G_HEDGE]
    if not hedges or not carriageways:
        return rows
    segments, starts, half = roads._blocker_segments(carriageways)
    if not len(segments):
        return rows
    a, b = segments[:, :2], segments[:, 2:]
    span = dnp.hypot(*(b - a).T)
    half = np.repeat(half, np.diff(starts))
    keep = span > 1e-6
    a, b, half = a[keep], b[keep], half[keep]
    span = span[keep]
    direction = (b - a) / span[:, None]
    reach = half[:, None] + HEDGE_SHIFT_M + 2.5
    low, high = np.minimum(a, b) - reach, np.maximum(a, b) + reach
    adjusted = list(rows)
    for i in hedges:
        group, x, y, yaw, height, lift = rows[i]
        p = np.array([x, y])
        near = np.all((p >= low) & (p <= high), axis=1)
        if not near.any():
            continue
        u, d, s, hw = a[near], direction[near], span[near], half[near]

        def distances(q):
            along = np.clip(np.sum((q - u) * d, axis=1), 0., s)
            delta = q - (u + along[:, None] * d)
            return delta, dnp.hypot(*delta.T)

        radius = height * HEDGE_CROWN_PER_M + HEDGE_ROAD_MARGIN_M
        delta, distance = distances(p)
        gaps = distance - hw
        j = int(gaps.argmin())
        if gaps[j] >= radius:
            continue
        tangent = np.array([dmath.cos(math.radians(yaw)), dmath.sin(math.radians(yaw))])
        move = radius - gaps[j] + .06
        if gaps[j] < -.45 or move > HEDGE_SHIFT_M or abs(dnp.matmul(d[j], tangent)) < .65:
            adjusted[i] = None
            continue
        p = p + move * delta[j] / max(distance[j], 1e-6)
        if np.any(distances(p)[1] - hw < radius):
            adjusted[i] = None
        else:
            adjusted[i] = (group, *p, yaw, height, lift)
    return adjusted


def _street_segments(carriageways, kinds=("paved",)):
    import europewalks
    import roads

    starts, ends, widths, local = [], [], [], []
    for _, spec, line, _ in carriageways:
        if spec.cls not in europewalks.STREETS or spec.kind not in kinds or spec.link or spec.median:
            continue
        line = roads.simplify(line, .12)[:, :2]
        if len(line) < 2:
            continue
        starts.extend(line[:-1])
        ends.extend(line[1:])
        widths.extend([spec.width / 2] * (len(line) - 1))
        local.extend([spec.cls in {"residential", "living_street", "unclassified"}] * (len(line) - 1))
    a, b = np.asarray(starts).reshape(-1, 2), np.asarray(ends).reshape(-1, 2)
    delta = b - a
    length = dnp.norm(delta, axis=1)
    keep = length > .01
    return a[keep], delta[keep] / length[keep, None], length[keep], np.asarray(widths)[keep], np.asarray(local)[keep]


def _street_front(ring, streets, door, *, minimum_setback=1.7):
    """The nearest plausible street-facing wall, even when its house has no modelled door."""
    from buildings import _area2

    start, direction, length, half, local = streets
    ends = np.roll(ring, -1, axis=0)
    mid = (ring + ends) / 2
    edges = ends - ring
    widths = dnp.norm(edges, axis=1)
    along = edges / np.maximum(widths, 1e-9)[:, None]
    toward = np.c_[along[:, 1], -along[:, 0]] * (1 if _area2(ring) > 0 else -1)
    rel = mid[:, None, :] - start
    station = np.sum(rel * direction, axis=2)
    q = start + np.clip(station, 0., length)[..., None] * direction
    delta = mid[:, None, :] - q
    gap = dnp.norm(delta, axis=2)
    setback = gap - half
    faces = (np.sum(delta * toward[:, None, :], axis=2) <= -.57 * gap)
    parallel = np.abs(dnp.matmul(along, direction.T)) >= .58
    # A parallel street ending well before the wall is not its frontage.
    abreast = (station >= -2.5) & (station <= length + 2.5)
    eligible = faces & parallel & abreast & (setback >= minimum_setback) & (setback <= 22.) & (widths[:, None] >= 3.8)
    if not eligible.any():
        return None
    rank = np.where(eligible, setback - .45 * local, np.inf)
    if door is not None and door[0] < len(ring):
        rank[door[0]] -= 1.1
    edge, road = np.unravel_index(rank.argmin(), rank.shape)
    tangent = direction[road] * (1 if dnp.matmul(direction[road], along[edge]) > 0 else -1)
    return (edge, mid[edge], along[edge], widths[edge], q[edge, road], delta[edge, road] / gap[edge, road],
            tangent, half[road], setback[edge, road], local[road])


# Keep existing geometry authoritative. This calls the same V4 line-overlap
# test used for eliminating parallel mapped and generated bridge rail runs.
GARDEN_MATCH_M = 1.5


def garden_occupied(line, mapped_edges):
    if mapped_edges is None or len(line) != 2:
        return False
    from guardrails import _overlaps_bridge_parapet
    return _overlaps_bridge_parapet(line[0], line[1], mapped_edges, distance_limit=GARDEN_MATCH_M)


def inferred_rows(frame, houses, rings, walks, carriageways, barriers, paved, green, drives, z_at, photo, *,
                  residential=(), public=(), driveways=(), bands=None, mapped_edges=None, plots=None):
    """Supplement mapped French boundaries at suitable residential setbacks."""
    import furniture
    import roads
    import streetfront
    from francehouses import HOUSE_CLASSES
    from house_regions import profile

    streets = _street_segments(carriageways)
    if not houses or not len(streets[0]):
        return []
    road_bands = [(road[:, :2], spec.width / 2) for _, spec, road, _ in carriageways]
    road_blocks = roads._blocker_segments([(line, half + .30) for line, half in road_bands])
    access = [(road[:, :2], spec.width / 2 + .3) for _, spec, road, _ in carriageways if spec.cls == "service"]
    access.extend((np.asarray(d["n"])[:, :2], d["w"] / 2 + .3) for d in drives)
    access.extend((road[:, :2], spec.width / 2 + .3) for _, spec, road in driveways)
    access_blocks = roads._blocker_segments(access)
    footways = [(np.asarray(w["pts"]), w["w"] / 2) for w in walks if "pts" in w]
    foot_blocks = roads._blocker_segments([(p[:, :2], hw + .15) for p, hw in footways])
    walk_edges, corners = [], []
    for walk in walks:
        if "pts" in walk or "corner" in walk:
            curb, back = streetfront._walk_outline(walk)
            walk_edges.extend(line for line in (curb, back) if len(line) >= 2)
            if "corner" in walk:
                corners.append(np.concatenate([curb, back[::-1]]))
    walk_walls = streetfront._walls([], walk_edges)
    blocked_ground = [*paved, *public]
    exclusion = streetfront._walls(blocked_ground, barriers)
    building_walls = streetfront._walls(rings)
    corner_walls = streetfront._walls(corners)
    blocked_bounds = streetfront._RingBounds(blocked_ground)
    building_bounds = streetfront._RingBounds(rings)
    corner_bounds = streetfront._RingBounds(corners)
    green_bounds = streetfront._RingBounds(green)
    home_bounds = streetfront._RingBounds(residential)
    pending = []
    for spec, ring in houses:
        seed = spec.seed
        chance = furniture._h01("fr-yard-fence", seed)
        if chance >= .9:
            continue
        door = getattr(spec, "door", None)
        front = _street_front(ring, streets, door)
        if front is None:
            continue
        edge, mid, along, width, q, out, tangent, half, setback, local = front
        a, b = ring[edge], ring[(edge + 1) % len(ring)]
        offset = half + 1.
        curb = q + (half - .15) * out
        first = walk_walls.ray(curb, out, min(4., setback))
        if first is not None:
            second = walk_walls.ray(curb + (first + .04) * out, out, min(4.9, setback - first + .1))
            edge_of_walk = first if second is None else first + .04 + second
            offset = max(offset, half - .15 + edge_of_walk + .53)
        depth = setback + half - offset
        if not 1. <= depth <= 18.:
            continue
        centre = q + offset * out
        hidden = building_walls.ray(centre, out, depth - .45)
        if hidden is not None:
            continue
        length = min(width * abs(dnp.matmul(along, tangent)) - .4, 20.)
        ends = np.array([centre - tangent * length / 2, centre + tangent * length / 2])
        if garden_occupied(ends, mapped_edges):
            continue
        near_wall = np.array([a + .18 * (mid - a), b + .18 * (mid - b)]) - .22 * out
        yard = np.array([*ends, near_wall[1], near_wall[0]])[None]
        if (streetfront._green_overlap(yard, blocked_bounds, exclusion, barriers)[0]
                or streetfront._road_overlap(yard, access_blocks)[0]):
            continue
        yard_centre = np.array([(centre + mid) * .5])
        garden = streetfront._inside(yard_centre, green_bounds)[0]
        if photo is not None:
            garden |= photo.strip_share(yard, photo.green)[0] >= .23
            if not garden and photo.strip_share(yard, photo.mask)[0] >= .71:
                continue
        likely_home = getattr(spec, "cls", None) in HOUSE_CLASSES or getattr(spec, "roof", None) != "flat"
        known_residential = streetfront._inside(yard_centre, home_bounds)[0]
        if not garden:
            if known_residential or local:
                minimum, density = (1.15, .84) if likely_home else (1.7, .66)
            else:
                minimum, density = (1.7, .71) if likely_home else (2.7, .46)
            if depth < minimum or chance >= density:
                continue
        # The boundary itself must clear curbs, footways, existing barriers and nearby walls.
        strip = np.array([ends[0] - .36 * out, ends[1] - .36 * out,
                          ends[1] + .36 * out, ends[0] + .36 * out])[None]
        if (streetfront._road_overlap(strip, road_blocks)[0] or streetfront._road_overlap(strip, foot_blocks)[0]
                or streetfront._green_overlap(strip, building_bounds, building_walls)[0]
                or streetfront._green_overlap(strip, blocked_bounds, exclusion, barriers)[0]
                or corners and streetfront._green_overlap(strip, corner_bounds, corner_walls)[0]):
            continue
        lat, lon, _ = frame.enu_to_geodetic(*centre, 0.)
        region = profile(float(lat), float(lon))
        if region is None:
            continue
        hedge = "trim" if plots is not None else "hedge"
        style = (hedge if garden and depth > 3. and furniture._h01("fr-yard-hedge", seed) < .20
                 else french_panel("fence", {}, region, seed))
        if door is not None and door[0] == edge:
            entry = float(dnp.matmul(a + door[1] * along - centre, tangent))
        else:
            entry = length * (.32 if furniture._h01("fr-yard-entry", seed) < .5 else -.32)
        # An open gate stays wide enough for a car, with clearance for the shrub's crown.
        if bands and bands.intersects([centre - length / 2 * tangent, centre + length / 2 * tangent], 1.0):
            continue
        gap_half = 2.2 if style == "hedge" else 1.6
        minimum = .9 if style == "hedge" else .72
        spans = ((-length / 2, min(entry - gap_half, length / 2)),
                 (max(entry + gap_half, -length / 2), length / 2))
        if plots is not None:
            # Determine mapped ownership on the complete frontage first. Two
            # separate gate returns must not hide a mapped opening between them.
            owner = (ring.min(axis=0) + ring.max(axis=0)) * .5
            modelled = getattr(spec, "fr_house", None) or getattr(spec, "cls", "") in HOUSE_CLASSES
            supported = garden or (known_residential and (modelled or local and likely_home))
            runs = plots.runs(ends, owner, bool(supported), False)
            limits = [dnp.matmul(np.asarray(run) - centre, tangent) for run in runs]
            spans = [(max(start, lo), min(finish, hi)) for start, finish in spans for lo, hi in limits]
        spans = [(start, finish) for start, finish in spans if finish - start >= minimum]
        # A fragment shorter than a panel only reads as a gate return if the other side exists.
        if style != "hedge" and len(spans) == 1 and spans[0][1] - spans[0][0] < PANEL_M:
            continue
        for start, finish in spans:
            line = np.array([centre + start * tangent, centre + finish * tangent])
            if garden_occupied(line, mapped_edges):
                continue
            pending.extend(_french_panel_row(style, p, d, panel_m)
                           for p, d, panel_m in _french_panels(style, line))
    pending = [r for r in _clear_hedges(pending, road_bands + access) if r is not None]
    if not pending:
        return []
    x, y = np.array([(r[1], r[2]) for r in pending]).T
    ground = np.asarray(z_at(x, y), dtype=float)
    valid = np.isfinite(ground)
    supported = [row for row, keep in zip(pending, valid) if keep]
    return _slope_rows(_forest_rows(supported, ground[valid]), lambda xy: np.asarray(z_at(*xy.T)))



def french_rows(frame, infra_fn, box, elev, carriageways=(), *, decks=(), ground=None, boundary_mesh=None,
                walks=(), drives=(), signs=(), buildings=(), garden_roads=(), crossings=()):
    """Return Forest rows and handled IDs. Production passes a boundary_mesh
    list for grounded property sections. Bridge panels and the Forest-only
    preview API retain their original catalogue and deck logic."""
    import boundarymesh
    if infra_fn is None:
        return [], set()
    import geotiles
    from house_regions import profile
    x0, y0, x1, y1 = map(float, box)
    pad = 76. if boundary_mesh is not None else 0.
    la, lo, _ = frame.enu_to_geodetic(np.array([x0-pad, x0-pad, x1+pad, x1+pad]),
                                     np.array([y0-pad, y1+pad, y0-pad, y1+pad]), np.zeros(4))
    pad = max(pad, BBOX_PAD_M)
    try:
        keys = mapcells.cells_for_points(la, lo, pad_lat=0.00005, pad_lon=0.00005, max_cells=64)
    except (ValueError, OverflowError):
        return [], set()
    sources, openings = [], []
    fr_pending, gates, taken, seen = [], [], set(), set()
    for key in keys:
        try:
            feats = infra_fn(key)
        except Exception as ex:
            log.debug("fences: infrastructure cell %s unavailable: %s", key, ex)
            continue
        if feats is None or not len(feats) or feats.attrs.get("class") is None and feats.attrs.get("tags") is None:
            continue
        boxes = feats.boxes(frame)
        nearby = ((boxes[:, 2] >= x0 - pad) & (boxes[:, 0] <= x1 + pad) &
                  (boxes[:, 3] >= y0 - pad) & (boxes[:, 1] <= y1 + pad))
        classes = feats.attrs.get("class")
        for i in np.flatnonzero(nearby):
            fid = str(feats.ids[i])
            if fid in seen:
                continue
            seen.add(fid)
            cls = str(classes[i]).strip().lower() if classes is not None else ""
            if feats.kind[i] == mapgeom.POINT:
                radius = gate_radius(feats, i)
                if radius:
                    point = boxes[i, :2].tolist()
                    gates.append(boxes[i, :2])
                    openings.append((point, point, radius, 3))
                continue
            if feats.kind[i] not in (mapgeom.LINE, mapgeom.POLYGON):
                continue
            tags = _tags(feats, i)
            if boundary_mesh is not None and gate_radius(feats, i, tags):
                for part in feats.parts(i):
                    if part and len(part[0]) >= 2:
                        pts = np.column_stack(mapgeom.enu_xy(feats, frame, np.asarray(part[0], np.float64))).tolist()
                        openings.extend((a, b, .12, 3) for a, b in zip(pts, pts[1:]))
                continue
            if not (cls in {"fence", "wall", "hedge", *CHAIN_TYPES}
                    or tags.get("barrier") in {"fence", "wall", "hedge", *CHAIN_TYPES}):
                continue
            group = kind_of(feats, i, tags)
            bridge = _fence_deck_hint(feats, i) is True
            if group == G_WALL or (STONE_ON and _stone_wall(feats, i, None if bridge else 'FR', tags) is not None):
                continue
            if bridge and group == G_CHAIN:
                continue
            la_, lo_, _ = frame.enu_to_geodetic(*boxes[i].reshape(2, 2).mean(axis=0), 0.)
            region = profile(float(la_), float(lo_))
            if region is None:
                continue
            style = french_panel(cls, tags, region, fid)
            heights = feats.attrs.get("height")
            measured = boundary_mesh is not None and not bridge
            if not measured and style is not None and style != "hedge" and heights is not None and heights[i] is not None:
                try:
                    if float(heights[i]) > 2.3:
                        style = None
                except (TypeError, ValueError):
                    pass
            if style is None:
                continue
            taken.add(fid)
            if (bridge and not decks) or (measured and not is_ground_boundary(feats, i, tags)):
                continue
            for part in feats.parts(i):
                if not part or len(part[0]) < 2:
                    continue
                e, n = mapgeom.enu_xy(feats, frame, np.asarray(part[0], np.float64))
                line = np.column_stack((e, n))
                if getattr(elev, "content_bands", None) and elev.content_bands.intersects(line, 2.0):
                    continue
                if measured:
                    if style == "hedge" and tags.get("area") != "no" and (feats.kind[i] == mapgeom.POLYGON or (
                            tags.get("area") == "yes" and len(line) > 3 and np.array_equal(line[0], line[-1]))):
                        import vegetation
                        if vegetation.FR_COVER:  # Filled once by the area pass, not a second hedge around the rim.
                            continue
                    sources.append((fid, boundarymesh.source(feats, i, tags, style, fid, line)))
                    continue
                for centre, tangent, length_m in _french_panels(style, line):
                    if geotiles.box_owns(box, *centre):
                        fr_pending.append((style, centre, tangent, length_m, bridge))
    support = ground or (lambda xy: _ground_samples(frame, elev, xy))
    if sources:
        if garden_roads:
            import frgarden
            near = (x0 - 6., y0 - 6., x1 + 6., y1 + 6.)
            drives = [*drives, *frgarden.paths(frame, garden_roads, near, lines_only=True)]
        boundary_mesh.extend(boundarymesh.sections(box, sources, openings, support, carriageways,
                                                   walks, drives, signs, buildings, crossings))
    if not fr_pending:
        return [], taken
    import roads
    import streetfront
    carriageways = list(carriageways or ())
    centres = np.array([row[1] for row in fr_pending])
    offsets = np.array([row[2] * row[3] / 2 for row in fr_pending])
    if carriageways:
        bounds = roads._blocker_segments([(np.asarray(line)[:, :2], max(.3, spec.width / 2 - .1))
                                          for _, spec, line, *_ in carriageways])
        cross = streetfront._road_overlap(np.stack((centres - offsets, centres + offsets), axis=1), bounds)
    else:
        cross = np.zeros(len(centres), bool)
    drawn = [_french_panel_row(style, centre, direction, length) for style, centre, direction, length, _ in fr_pending]
    bands = [(np.asarray(line)[:, :2], spec.width / 2) for _, spec, line, *_ in carriageways]
    pending, elevated = [], []
    for (style, centre, direction, length, bridge), bad, raw, row in zip(
            fr_pending, cross, drawn, _clear_hedges(drawn, bands)):
        if bridge:
            row = raw  # A road below the deck must not push a hedge sideways.
        elif row is None or (bad and style != "hedge"):
            continue
        clearance = (row[4] * HEDGE_CROWN_PER_M + .75) if style == "hedge" else 1.3 + length / 2
        if any(dnp.norm(np.array(row[1:3]) - gate) < clearance for gate in gates):
            continue
        if bridge:
            elevated.append((row, centre, direction, length))
        else:
            pending.append(row)
    result = []

    if pending:
        xy = np.array([[p[1], p[2]] for p in pending], np.float64)
        result.extend(_slope_rows(_forest_rows(pending, support(xy)), support))
    if elevated:
        panels, centres, tangents, lengths = zip(*elevated)
        centres, tangents = np.asarray(centres), np.asarray(tangents)
        z, terrain, _ = _surface_info(frame, centres, elev, decks, [True] * len(elevated))
        distance, half, _ = _along_deck(centres, tangents, decks)
        # The same near-edge allowance as _surface_info, also valid when
        # the deck and terrain happen to have an identical height.
        supported = (np.abs(z - terrain) > 1e-6) | (distance <= half + 2.0)
        offsets = tangents * (np.asarray(lengths) / 2)[:, None]
        for points in (centres, centres - offsets, centres + offsets):
            supported &= ~_on_road(points, z, carriageways)
        placed = _forest_rows([p for p, keep in zip(panels, supported) if keep], z[supported])
        result.extend(_slope_rows(placed, support, decks, elevated=[True]*len(placed)))
    return result, taken


def rows(frame, infra_fn, box, elev, decks=(), roads=(), french=False, carriageways=None, *, noise_only=False,
         guardrail_rows=(), ground=None, boundary_mesh=None, walks=(), drives=(), signs=(), buildings=(),
         garden_roads=(), crossings=()):
    """Forest rows [group, x, y, z, yaw, scale, height, rank] of the chain-link fences and noise walls whose
    centre is inside box (x0, y0, x1, y1). decks ([{"n": (k, 3) XYZ, "w": road width}], as guardrails.forest_rows
    takes them): a wall or fence on a bridge stands on its deck, not on the ground under it (GitHub #775: a noise
    wall tagged layer=1 on the B 29's bridge stood on the road under it and blocked it). Which panels are on a deck
    is decided as for the mapped guardrails (guardrails._deck_level_hint / _surface_info): the way's own bridge /
    layer tags, else only where the ground already agrees with the deck. A way tagged on a bridge past its road
    deck's edge but in the bridge's mapped outline (man_made=bridge, the infrastructure's class bridge) stands at
    the nearest deck's height (guardrails.DECK_WIDE_REACH_M): the Stelling Road Overcrossing's noise wall and
    chain-link fence (OSM ways 921088133 / 921088134, layer=1) run along its outline (way 921088131) about 10 m
    from the 6.6 m road deck's centreline, its sidewalks mapped as footways (no deck), and stood on the road
    under it. roads ((fid, spec, centreline (k, 3), lon), roads.build_tile's roads_out) and the decks: a noise
    wall is laid along the carriageway it runs along, WALL_EDGE_M beyond its painted edge and with its flat face
    toward it, whichever way the way is drawn (a wall farther from every carriageway than WALL_FIT_REACH_M keeps
    its mapped line; one drawn across the carriageway is left out). french (PR #505, a French tile with the European
    road details on): the fences, garden walls and hedges as french_rows draws them. French acoustic panels keep a
    clear mapped setback, including guardrail_rows, and rest on the terrain at that setback. carriageways is another
    name for roads (PR #505). noise_only skips unrelated fences and hedges. ground(xy) is the final terrain in ENU
    for land panels. elev remains the elevation used to identify bridge decks."""
    if infra_fn is None:
        return []
    if carriageways is not None and not roads:      # (PR #505's name for the same roads_out rows)
        roads = carriageways
    support = ground or (lambda xy: _ground_samples(frame, elev, xy))
    fr_rows, fr_taken = (french_rows(frame, infra_fn, box, elev, roads, decks=decks, ground=support,
                                     boundary_mesh=boundary_mesh, walks=walks, drives=drives, signs=signs,
                                     buildings=buildings, garden_roads=garden_roads, crossings=crossings)
                         if french and not noise_only else ([], set()))
    x0, y0, x1, y1 = map(float, box)
    la, lo, _ = frame.enu_to_geodetic(np.array([x0, x0, x1, x1]), np.array([y0, y1, y0, y1]), np.zeros(4))
    try:
        keys = mapcells.cells_for_points(la, lo, pad_lat=0.00005, pad_lon=0.00005, max_cells=64)
    except (ValueError, OverflowError):
        return fr_rows
    pending = []
    seen, outlines, seen_outlines = set(fr_taken), [], set()
    for key in keys:
        try:
            feats = infra_fn(key)
        except Exception as ex:
            log.debug("fences: infrastructure cell %s unavailable: %s", key, ex)
            continue
        if feats is None or not len(feats) or feats.attrs.get("class") is None and feats.attrs.get("tags") is None:
            continue
        boxes = feats.boxes(frame)
        for i in range(len(feats)):
            fid = str(feats.ids[i])
            if fid in seen or int(feats.kind[i]) not in (mapgeom.LINE, mapgeom.POLYGON):
                continue
            classes = feats.attrs.get("class")
            if (decks and int(feats.kind[i]) == mapgeom.POLYGON and classes is not None
                    and str(classes[i]).strip().lower() == "bridge" and fid not in seen_outlines):
                seen_outlines.add(fid)
                for part in feats.parts(i):
                    if part and len(part[0]) >= 4:
                        e, n = mapgeom.enu_xy(feats, frame, np.asarray(part[0], np.float64))
                        outlines.append(np.column_stack((e, n)))
                continue
            group = kind_of(feats, i)
            if group is None or (noise_only and group != G_WALL):
                continue
            if group == G_WALL and french:
                group = G_FR_WALL
            b = boxes[i]
            if b[2] < x0 - BBOX_PAD_M or b[0] > x1 + BBOX_PAD_M or b[3] < y0 - BBOX_PAD_M or b[1] > y1 + BBOX_PAD_M:
                continue
            seen.add(fid)
            hint = _fence_deck_hint(feats, i) if decks else None
            length = CHAIN_LEN if group == G_CHAIN else WALL_LEN
            for pi, part in enumerate(feats.parts(i)):
                if not part or len(part[0]) < 2:
                    continue
                e, n = mapgeom.enu_xy(feats, frame, np.asarray(part[0], np.float64))
                line = np.column_stack((e, n))
                if getattr(elev, "content_bands", None) and elev.content_bands.intersects(line, WALL_FIT_REACH_M + length):
                    continue
                for centre, tangent in _centres(line, length):
                    px, py, yaw = _place(group, centre, tangent)
                    # (a panel is kept when its centre is in the tile; the part's panels outside it are still
                    # made, for the bridge-continuity test below, and only not drawn)
                    keep = x0 <= centre[0] < x1 and y0 <= centre[1] < y1
                    pending.append((group, px, py, yaw, float(centre[0]), float(centre[1]), hint, fid, pi,
                                    keep, float(tangent[0]), float(tangent[1])))
    if not pending:
        return fr_rows
    near = np.zeros(len(pending), bool)     # (set below: walls laid along a carriageway)
    near_deck = np.zeros(len(pending), bool)
    fr_walls = np.array([p[0] == G_FR_WALL for p in pending], bool)
    pz = np.zeros(len(pending))             # (that carriageway's own height there)
    if roads or decks:
        # A noise wall is laid along the carriageway it runs along, WALL_EDGE_M beyond its painted edge, with
        # its flat face (the stock model's local +x) toward it. The mapped line follows the real deck's outer
        # edge, a shoulder beyond the carriageway drawn here, and a way drawn at an angle laid panels over
        # the road; the carriageway decides both.
        fits = []                   # (polyline, half width, bridge, estimated verge rail)
        deck_fits = []              # ... the decks alone: a wall tagged on a bridge keeps its own level
        from euguardrails import enabled as verge_enabled, verge_candidate

        use_verge = fr_walls.any() and verge_enabled()
        for r in roads:
            try:
                pts = np.asarray(r[2] if len(r) > 2 else r, np.float64)
                spec = r[1] if len(r) > 1 else None
            except (TypeError, ValueError):
                continue
            if pts.ndim == 2 and pts.shape[1] >= 2 and len(pts) >= 2:
                try:
                    wide = float(getattr(spec, "width", 0.0) or 0.0)
                except (TypeError, ValueError):
                    wide = 0.0
                if wide > 0:
                    verge = (use_verge and getattr(spec, "cls", None) in ("motorway", "trunk", "primary", "secondary")
                             and verge_candidate(spec, french=True))
                    fits.append((pts, wide / 2.0, False, verge))
        for d in decks:
            pts = np.asarray(d.get("n", ()), np.float64)
            if pts.ndim == 2 and pts.shape[1] >= 2 and len(pts) >= 2:
                try:
                    wide = float(d.get("w", 0.0) or 0.0)
                except (TypeError, ValueError):
                    wide = 0.0
                if wide > 0:
                    fits.append((pts, wide / 2.0, True, False))
                    deck_fits.append((pts, wide / 2.0))
        walls = np.array([p[0] in WALL_GROUPS for p in pending], bool)
        if fits and walls.any():
            # A wall stands off the edge of the carriageway it runs along and is laid along it, its flat face
            # toward it. The mapped line follows the real deck's outer edge (a shoulder beyond the carriageway
            # drawn here), and a way drawn at an angle put panels across the road.
            mid = np.array([[p[4], p[5]] for p in pending], np.float64)
            row = np.arange(len(pending))
            ang = np.radians([p[3] for p in pending])
            wt = np.stack([-dnp.sin(ang), dnp.cos(ang)], axis=1)      # (wall tangent, local +y)
            par_min = dmath.cos(math.radians(WALL_FIT_MAX_DEG))
            inside = _in_outlines(outlines, mid) if outlines else None   # (a wall on a mapped bridge's plan)
            # The wall's own level. One tagged on a bridge stands on its deck, not on the ground under it: a
            # carriageway at another level (a road passing under a rail viaduct) is not the one it runs along.
            la, lo, _ = frame.enu_to_geodetic(mid[:, 0], mid[:, 1], np.zeros(len(mid)))
            ref = np.asarray(elev(la, lo), np.float64).reshape(-1)
            if deck_fits and any(p[6] is True for p in pending):
                dd = np.full(len(pending), np.inf)
                dz = np.zeros(len(pending))
                for line, _half in deck_fits:
                    xy = line[:, :2]
                    a, b = xy[:-1], xy[1:]
                    d = b - a
                    l2 = np.maximum((d * d).sum(1), 1e-12)
                    v = mid[:, None, :] - a[None, :, :]
                    t = np.clip((v * d[None]).sum(2) / l2[None], 0.0, 1.0)
                    q = a[None, :, :] + t[:, :, None] * d[None, :, :]
                    dm = dnp.hypot(q[:, :, 0] - mid[:, None, 0], q[:, :, 1] - mid[:, None, 1])
                    k = np.argmin(dm, axis=1)
                    dm = dm[row, k]
                    if line.shape[1] >= 3:
                        zq = line[k, 2] + t[row, k] * (line[k + 1, 2] - line[k, 2])
                    else:
                        zq = ref
                    take = dm < dd
                    dd[take] = dm[take]
                    dz[take] = zq[take]
                on = np.array([p[6] is True for p in pending], bool) & np.isfinite(dd) & (dd <= WALL_FIT_REACH_M)
                ref = np.where(on, dz, ref)
            # An untagged wall's level is the road it runs along too: the ground beside it can be a bridge's
            # approach fill, higher than the road the wall stands next to (the wall climbed it at the abutments).
            untagged = np.array([p[0] in WALL_GROUPS and p[6] is None for p in pending], bool)
            if untagged.any():
                rd = np.full(len(pending), np.inf)
                rz = np.zeros(len(pending))
                for line, _half, is_deck, _verge in fits:
                    if is_deck:
                        continue
                    xy = line[:, :2]
                    a, b = xy[:-1], xy[1:]
                    d = b - a
                    l2 = np.maximum((d * d).sum(1), 1e-12)
                    v = mid[:, None, :] - a[None, :, :]
                    t = np.clip((v * d[None]).sum(2) / l2[None], 0.0, 1.0)
                    q = a[None, :, :] + t[:, :, None] * d[None, :, :]
                    dm = dnp.hypot(q[:, :, 0] - mid[:, None, 0], q[:, :, 1] - mid[:, None, 1])
                    k = np.argmin(dm, axis=1)
                    dm = dm[row, k]
                    seg = d[k]
                    seg = seg / np.maximum(dnp.hypot(seg[:, 0], seg[:, 1]), 1e-12)[:, None]
                    if line.shape[1] >= 3:
                        zq = line[k, 2] + t[row, k] * (line[k + 1, 2] - line[k, 2])
                    else:
                        zq = ref
                    along = np.abs((wt * seg).sum(1))
                    take = (dm < rd) & (along >= par_min) & (dm <= WALL_FIT_REACH_M)
                    rd[take] = dm[take]
                    rz[take] = zq[take]
                ref = np.where(untagged & np.isfinite(rd), rz, ref)
            fd = np.full(len(pending), np.inf)      # (nearest carriageway of any direction, at its level)
            fv = np.zeros((len(pending), 2))
            ft = np.zeros((len(pending), 2))
            fh = np.zeros(len(pending))
            pd = np.full(len(pending), np.inf)      # (nearest one the wall runs along)
            pv = np.zeros((len(pending), 2))
            pt = np.zeros((len(pending), 2))
            ph = np.zeros(len(pending))
            pe = np.zeros(len(pending), bool)
            pb = np.zeros(len(pending), bool)
            for line, half, is_deck, verge in fits:
                xy = line[:, :2]
                a, b = xy[:-1], xy[1:]
                d = b - a
                l2 = np.maximum((d * d).sum(1), 1e-12)
                v = mid[:, None, :] - a[None, :, :]
                t = np.clip((v * d[None]).sum(2) / l2[None], 0.0, 1.0)
                q = a[None, :, :] + t[:, :, None] * d[None, :, :]
                dm = dnp.hypot(q[:, :, 0] - mid[:, None, 0], q[:, :, 1] - mid[:, None, 1])
                k = np.argmin(dm, axis=1)
                dm = dm[row, k]
                seg = d[k]
                seg = seg / np.maximum(dnp.hypot(seg[:, 0], seg[:, 1]), 1e-12)[:, None]
                if line.shape[1] >= 3:
                    zq = line[k, 2] + t[row, k] * (line[k + 1, 2] - line[k, 2])
                else:
                    zq = ref
                lev = np.abs(zq - ref) <= WALL_LEVEL_M      # (not a road under a viaduct)
                if is_deck:
                    # (a wall leaves a bridge at its mapped outline: an approach past it keeps its line; without
                    # an outline only the deck's own footprint counts, as in guardrails._surface_info)
                    plan = (dm <= half + WALL_DECK_REACH_M) | (inside if inside is not None else False)
                else:
                    plan = np.ones(len(pending), bool)
                take = (dm < fd) & lev & plan
                if take.any():
                    fd[take] = dm[take]
                    fv[take] = q[take, k[take]] - mid[take]
                    ft[take] = seg[take]
                    fh[take] = half
                along = np.abs((wt * seg).sum(1))
                take = (dm < pd) & (along >= par_min) & lev & plan   # (a crossing way must not steal the fit)
                if take.any():
                    pd[take] = dm[take]
                    pv[take] = q[take, k[take]] - mid[take]
                    pt[take] = seg[take]
                    ph[take] = half
                    pe[take] = verge
                    pb[take] = is_deck
                    pz[take] = zq[take]
            near = walls & np.isfinite(pd) & (pd <= WALL_FIT_REACH_M)
            near_deck = near & pb
            across = walls & np.isfinite(fd) & (fd <= WALL_FIT_REACH_M) & (fd <= fh + 1.0) \
                & (np.abs((wt * ft).sum(1)) < dmath.cos(math.radians(WALL_ACROSS_DEG)))
            rails = _rail_footprints(guardrail_rows) if fr_walls.any() else None
            french_moves = []
            for i in np.flatnonzero(near).tolist():
                p = pending[i]
                T = pt[i]
                left = np.array([-T[1], T[0]])
                side = 1.0 if float((pv[i] * left).sum()) < 0.0 else -1.0
                half_depth = FR_WALL_HALF_M if p[0] == G_FR_WALL else WALL_ACROSS
                t_new = side * T
                outward = side * left
                target = ph[i] + WALL_EDGE_M + half_depth
                if p[0] == G_FR_WALL:
                    # Keep a real mapped setback. The estimated verge rail's design
                    # offset is stable across tiles, even if its centre belongs next door.
                    if pe[i]:
                        target = max(target, ph[i] + 1. + .36 + FR_WALL_RAIL_CLEAR_M + half_depth)
                    distance = float(dnp.matmul(-pv[i], outward))
                    shift = max(0., target-distance)
                    deck_edge = pb[i] and p[6] is True and (inside is None or not inside[i])
                    if deck_edge:
                        shift = max(target, min(distance, ph[i] + 1.65)) - distance
                    moved = mid[i] + shift*outward
                    if p[9] or (x0-BBOX_PAD_M <= moved[0] <= x1+BBOX_PAD_M and
                                y0-BBOX_PAD_M <= moved[1] <= y1+BBOX_PAD_M):
                        guard_shift = _outside_rails(moved, t_new, outward, pz[i], rails)
                        if (guard_shift > FR_WALL_RAIL_SHIFT_M
                                or deck_edge and distance+shift+guard_shift > ph[i]+2.-half_depth):
                            pending[i] = p[:9] + (False,) + p[10:]
                            continue
                        shift += guard_shift
                    french_moves.append((i, outward, t_new, shift))
                    continue
                here = mid[i] + pv[i] + outward * target
                px, py, yaw = _place(p[0], (float(here[0]), float(here[1])),
                                     (float(t_new[0]), float(t_new[1])))
                keep = x0 <= here[0] < x1 and y0 <= here[1] < y1
                pending[i] = ((p[0], px, py, yaw, float(here[0]), float(here[1])) + p[6:9]
                              + (keep, float(t_new[0]), float(t_new[1])))
            _place_french_run(pending, mid, french_moves)
            for i in np.flatnonzero(across).tolist():
                p = pending[i]
                pending[i] = p[:9] + (False,) + p[10:]      # (never a panel across the road)
            # nor one standing on a carriageway at its own level, whatever its direction: a wall mapped along the edges of
            # a wildlife overpass over the S7 (Jankowo Gdanskie, GitHub #1022), its deck not built, left panels on the
            # lanes after the across rule took the rest (its centre or either end within the carriageway + WALL_ON_ROAD_M)
            keep_ix = [i for i, p in enumerate(pending) if p[0] in WALL_GROUPS and p[9]]
            if keep_ix:
                kp = np.array([[pending[i][4], pending[i][5]] for i in keep_ix], np.float64)
                kt = np.array([[pending[i][10], pending[i][11]] for i in keep_ix], np.float64)
                ends = np.array([WALL_ALONG + (FR_WALL_JOIN_M if pending[i][0] == G_FR_WALL else 0.)
                                 for i in keep_ix])
                probes = (kp, kp + kt * ends[:, None], kp - kt * ends[:, None])
                kref = ref[keep_ix]
                on = np.zeros(len(keep_ix), bool)
                for line, half, is_deck, _verge in fits:
                    if is_deck:
                        continue
                    xy_l = line[:, :2]
                    a, b = xy_l[:-1], xy_l[1:]
                    d = b - a
                    l2 = np.maximum((d * d).sum(1), 1e-12)
                    for pt in probes:
                        v = pt[:, None, :] - a[None, :, :]
                        t = np.clip((v * d[None]).sum(2) / l2[None], 0.0, 1.0)
                        q = a[None, :, :] + t[:, :, None] * d[None, :, :]
                        dm = dnp.hypot(q[:, :, 0] - pt[:, None, 0], q[:, :, 1] - pt[:, None, 1])
                        k = np.argmin(dm, axis=1)
                        r = np.arange(len(pt))
                        lev = np.ones(len(pt), bool)
                        if line.shape[1] >= 3:
                            zq = line[k, 2] + t[r, k] * (line[k + 1, 2] - line[k, 2])
                            lev = np.abs(zq - kref) <= WALL_LEVEL_M
                        on |= (dm[r, k] < half + WALL_ON_ROAD_M) & lev
                for j in np.flatnonzero(on).tolist():
                    p = pending[keep_ix[j]]
                    pending[keep_ix[j]] = p[:9] + (False,) + p[10:]
    xy = np.array([[p[1], p[2]] for p in pending], np.float64)
    lat, lon, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
    _, _, z = frame.geodetic_to_enu(lat, lon, np.asarray(elev(lat, lon), np.float64))
    z = np.asarray(z, np.float64)
    elevated = np.zeros(len(pending), bool)
    if decks:
        # (the deck's height under the panel's centre on the mapped line: the panel's origin is beside it)
        mid = np.array([[p[4], p[5]] for p in pending], np.float64)
        surf, ground, wide = _surface_info(frame, mid, elev, decks, [p[6] for p in pending])
        on = np.abs(surf - ground) > 1e-6
        if outlines:
            edge = ~on & np.isfinite(wide) & np.array([p[6] is True for p in pending])
            if edge.any():
                edge[edge] = _in_outlines(outlines, mid[edge])
            surf, on = np.where(edge, wide, surf), on | edge
        z = np.where(on, surf, z)
        elevated |= on
        if walls.any():
            # A wall laid along a carriageway follows that carriageway's own height: the ground beside it can be a
            # bridge's approach fill, and the wall climbed it to the deck's height at the abutments (two end panels
            # stood at the deck where a wall crossed under the Galgenbergstraße bridge).
            z = np.where(near & ~fr_walls, pz, z)
            elevated |= near_deck & ~fr_walls
        # A wall running onto a bridge keeps to its deck: a stretch of its panels that would stand on the
        # ground under the deck, with the panels on both sides of that stretch at the deck's height, is on
        # the bridge (OSM often leaves layer / bridge off a noise wall along one: the wall broke into the
        # road under the bridge mid-span, 7.5 m down). A wall really under a bridge has no such panels.
        groups = {}
        for i, p in enumerate(pending):
            if p[6] is None:            # (its own tags/level say nothing about the bridge)
                groups.setdefault((p[7], p[8]), []).append(i)
        for idx in groups.values():
            if len(idx) < 3:
                continue
            idx = np.asarray(idx, np.int64)     # (in the order the part's panels were made: along the line)
            near_deck = np.isfinite(wide[idx])
            at_deck = near_deck & (np.abs(wide[idx] - ground[idx]) <= DECK_AUTO_SNAP_TOLERANCE_M)
            off_deck = near_deck & ~at_deck
            i0 = 0
            while i0 < len(idx):
                if not off_deck[i0]:
                    i0 += 1
                    continue
                i1 = i0
                while i1 + 1 < len(idx) and off_deck[i1 + 1]:
                    i1 += 1
                # (an end of the part: the panels on that side stop there, no bridge to run onto)
                before = at_deck[i0 - 1] if i0 > 0 else None
                after = at_deck[i1 + 1] if i1 + 1 < len(idx) else None
                if (before is None or before) and (after is None or after) and (before or after):
                    span = idx[i0:i1 + 1]
                    z[span] = wide[span]
                    elevated[span] = True
                i0 = i1 + 1
        # A barrier running along a bridge's edge for most of its length is the bridge's parapet, whatever its tags
        # say (none here): OSM ways 'barrier=jersey_barrier, fence_type=chain_link' along both sides of SR 103's
        # bridge over I-75 at Bluffton, Ohio, no bridge / layer tag, stood their chain-link across the interstate
        # under it (the user, 2026-11-10). Each of its panels within ALONG_EDGE_M of the deck's edge and running with
        # it (ALONG_DEG) stands on the deck, when ALONG_FRAC of the part's panels do.
        for idx in groups.values() if PARAPET_ON else ():
            idx = np.asarray(idx, np.int64)
            tang = np.array([[pending[i][10], pending[i][11]] for i in idx], np.float64)
            dist, half, cosa = _along_deck(mid[idx], tang, decks)
            along = np.isfinite(dist) & (dist <= half + ALONG_EDGE_M) & (cosa >= dmath.cos(math.radians(ALONG_DEG))) \
                & np.isfinite(wide[idx])
            if along.sum() < max(2, ALONG_FRAC * len(idx)):
                continue
            # (only one that would otherwise stand across a road under the bridge: a wall along a viaduct with
            # nothing under it can be on the ground there)
            if not roads or not _on_road(mid[idx[along]], z[idx[along]], roads).any():
                continue
            j = idx[along]
            z[j] = wide[j]
            elevated[j] = True
    # and never a chain-link panel standing on a carriageway at its own level (a fence ending at a road is mapped
    # to its edge; one drawn over it is a level the data left out)
    chain_on = [i for i, p in enumerate(pending) if p[0] == G_CHAIN and p[9]]
    if chain_on and roads and CHAIN_OFF_ROAD_ON:
        cxy = np.array([[pending[i][4], pending[i][5]] for i in chain_on], np.float64)
        for j in np.flatnonzero(_on_road(cxy, z[chain_on], roads)).tolist():
            p = pending[chain_on[j]]
            pending[chain_on[j]] = p[:9] + (False,) + p[10:]
    out, deck = [], []
    for p, zz, above in zip(pending, z, elevated):
        if not p[9]:
            continue
        group, px, py, yaw = p[0], p[1], p[2], p[3]
        lift = CHAIN_LIFT if group == G_CHAIN else 0.0
        height = CHAIN_H if group == G_CHAIN else WALL_H
        out.append([group, round(px, 2), round(py, 2), round(float(zz) + lift, 2), round(yaw, 1) % 360.0,
                    1.0, height, 0.0])
        deck.append(above)
    return fr_rows + _slope_rows(out, support, decks, deck)


# Mapped stone walls (GitHub #938: the field walls along Ireland's and Britain's country roads). OSM's barrier=wall with
# wall=dry_stone (or another stone wall type, or material=stone and no wall=), drawn as a stone solid along the mapped
# line: STONE_THICK_M thick, its own height= tag within STONE_H_RANGE else STONE_H_M over the ground, its foot
# STONE_FOOT_M into it (the ground between the line's points is not flat). The retaining walls' mesh draws it
# (roadmesh._retaining_walls, a parapet: stone on both faces down to its foot). Left out: a wall on a bridge (its
# bridge / layer tags or Overture's level), and the metres of it within STONE_ROAD_GAP_M of a ground road's edge (a
# wall mapped to the road's centre line at a gate or a junction would block it). BNE_STONE_WALLS=off: none.
STONE_ON = os.environ.get("BNE_STONE_WALLS", "on") != "off"
STONE_TYPES = {"dry_stone", "drystone", "dry_stone_wall", "stone", "field_stone", "fieldstone", "flint", "rubble",
               "stone_wall", "cobblestone", "cobblestones"}
FIELDSTONE_TYPES = {"dry_stone", "drystone", "dry_stone_wall", "field_stone", "fieldstone", "rubble",
                    "cobblestone", "cobblestones", "pebblestone"}
STONE_MATERIALS = FIELDSTONE_TYPES | {"stone", "granite", "limestone", "sandstone", "slate", "flint", "schist", "basalt"}
RETAINING_TYPES = {"retaining", "retaining_wall"}
STONE_CLASSES = {"wall", *RETAINING_TYPES}
STONE_GATE_TYPES = {"gate", "lift_gate", "swing_gate", "kissing_gate"}
STONE_H_M = 1.1
STONE_LOCAL_H_M = .9
STONE_LOCAL_MAX_H_M = 1.65
STONE_RETAINING_H_M = .85
STONE_RETAINING_PROBE_M = 1.15
STONE_H_RANGE = (0.4, 2.5)
STONE_THICK_M = 0.5         # (roadmesh.WALL_COPING_M: all of its top is stone, no strip of soil)
STONE_FOOT_M = 0.3
STONE_STEP_M = 1.0
STONE_ROAD_GAP_M = 0.6
STONE_GATE_GAP_M = 1.6
STONE_CONTEXT_M = 5.0
# Short, very steep pieces in an unmeasured earth bank look like detached strips.
STONE_CREST_GRADE = .75
STONE_GRADE_SLACK_M = .12
STONE_BANK_RELIEF_M = .85
STONE_BANK_FREEBOARD_M = .20
STONE_MIN_BANK_RUN_M = 3.0
STONE_STRUCTURE_GAP_M = .25


def stone_height(feats, i):
    """The height (m) of an explicitly mapped stone wall."""
    wall = _stone_wall(feats, i)
    return None if wall is None else wall[0]


def _stone_wall(feats, i, country=None, tags=None):
    """Height, masonry and terrain-fit flag for mapped stone and low European walls."""
    from europeinfra import COUNTRIES

    classes = feats.attrs.get("class")
    cls = str(classes[i]).strip().lower() if classes is not None else ""
    tags = _tags(feats, i) if tags is None else tags
    barrier = tags.get("barrier") or cls
    if barrier not in STONE_CLASSES:
        return None
    wall, material = tags.get("wall", ""), tags.get("material", "")
    retaining = barrier in RETAINING_TYPES or wall in RETAINING_TYPES
    mapped = (wall in STONE_TYPES or wall in {'', 'boundary', *RETAINING_TYPES} and material in STONE_MATERIALS)
    local = country in COUNTRIES and barrier == 'wall' and not wall and not material
    local_retaining = country in COUNTRIES and retaining and wall in {'', *RETAINING_TYPES} and not material
    if not (mapped or local or local_retaining):
        return None
    try:                            # Overture's height, else the OSM tag
        h = float(np.asarray(feats.attrs.get("height"))[i])
    except (TypeError, ValueError, IndexError):
        h = float("nan")
    if not h == h:
        try:
            h = float(tags.get("height", "").replace("m", "").strip())
        except ValueError:
            h = float("nan")
    if country == 'FR' and not retaining:
        import boundarymesh
        measured, _ = boundarymesh.dimensions(feats, i, tags)
        h = measured if measured is not None else float("nan")
    if local_retaining:
        if math.isfinite(h) and not STONE_H_RANGE[0] <= h <= STONE_H_RANGE[1]:
            return None
        return h, None, True
    if local and not mapped:
        if math.isfinite(h) and not STONE_H_RANGE[0] <= h <= STONE_LOCAL_MAX_H_M:
            return None
        return h if math.isfinite(h) else STONE_LOCAL_H_M, 'fieldstone', False
    masonry = 'fieldstone' if wall in FIELDSTONE_TYPES or material in FIELDSTONE_TYPES else None
    if country == 'FR' and not retaining and math.isfinite(h):
        return h, masonry, False
    return h if STONE_H_RANGE[0] <= h <= STONE_H_RANGE[1] else STONE_H_M, masonry, False


def _resample(line, step):
    """Points every ~step m along a polyline, keeping its mapped corners and distance along it."""
    delta = np.diff(line, axis=0)
    seg = dnp.hypot(*delta.T)
    arc = np.concatenate(([0.0], np.cumsum(seg)))
    if arc[-1] < 1e-6:
        return line[:1], arc[:1]
    # Resample each original edge separately so two near-coincident measurements cannot sandwich a corner.
    count = np.where(seg >= 1.e-6, np.ceil(seg / step).astype(np.intp), 0)
    end = np.cumsum(count)
    edges = np.repeat(np.arange(len(seg)), count)
    share = (np.arange(end[-1]) - (end - count)[edges]) / count[edges]
    xy = line[edges] + share[:, None] * delta[edges]
    return np.concatenate((xy, line[-1:])), np.r_[arc[edges] + share * seg[edges], arc[-1]]


def _wall_runs(keep):
    return np.flatnonzero(np.diff(np.r_[False, keep, False])).reshape(-1, 2)


def _wall_ground(ground, runs):
    """Probe wall faces, midspans and retaining slopes in one terrain read."""
    points, sizes, columns = [], [], []
    for xy, _along, normal, _h, _masonry, retaining in runs:
        offsets = [0., -STONE_THICK_M / 2, STONE_THICK_M / 2]
        if retaining:
            offsets += [-STONE_RETAINING_PROBE_M, STONE_RETAINING_PROBE_M]
        sections = xy[:, None] + normal[:, None] * np.asarray(offsets)[None, :, None]
        middles = (sections[:-1, :3] + sections[1:, :3]) / 2.
        points.extend((sections.reshape(-1, 2), middles.reshape(-1, 2)))
        sizes.extend((sections.shape[0] * sections.shape[1], middles.shape[0] * middles.shape[1]))
        columns.append(len(offsets))
    heights = np.split(ground(np.concatenate(points)), np.cumsum(sizes)[:-1])
    return ((profile.reshape(-1, n), mid.reshape(-1, 3).min(1))
            for profile, mid, n in zip(heights[::2], heights[1::2], columns))


def _wall_structure_clear(xy, normal, foot, top, decks, piers):
    """Check both edges and the midpoint of each wall segment against nearby solid bridge members."""
    from roads import _deck_floor, WALL_DECK_OVER_M

    vertices = xy[:, None] + normal[:, None] * np.array([-.5, 0., .5])[None, :, None] * STONE_THICK_M
    points = np.concatenate((vertices, (vertices[:-1]+vertices[1:]) / 2.)).reshape(-1, 2)
    low = np.repeat(np.r_[foot, (foot[:-1]+foot[1:])/2.], 3)
    high = np.repeat(np.r_[top, (top[:-1]+top[1:])/2.], 3)
    blocked = _deck_floor(points, low - WALL_DECK_OVER_M, decks) <= high + STONE_STRUCTURE_GAP_M
    if piers:
        import roadmesh

        for pier in piers:
            direction = np.asarray(pier[2:4])
            lateral = np.array([-direction[1], direction[0]])
            for centre, half_length, half_width, bottom, crest, taper in roadmesh.pier_boxes(pier):
                grow = taper * max(crest - bottom, 0.)
                delta = points - centre
                blocked |= ((np.abs(dnp.matmul(delta, direction)) <= half_length + grow/2 + STONE_STRUCTURE_GAP_M)
                            & (np.abs(dnp.matmul(delta, lateral)) <= half_width + grow + STONE_STRUCTURE_GAP_M)
                            & (low <= crest + STONE_STRUCTURE_GAP_M) & (high >= bottom - STONE_STRUCTURE_GAP_M))
    blocked = blocked.reshape(-1, 3).any(axis=1)
    n = len(xy)
    return ~(blocked[:n-1] | blocked[1:n] | blocked[n:])


def stone_walls(frame, infra_fn, box, elev, roads=(), *, country=None, context_out=None, decks=(), piers=(), ground=None,
                walks=(), drives=()):
    """The mapped stone walls in box (x0, y0, x1, y1) as roads.retaining_walls' wall dicts (base, top, foot, toward,
    thick, back_top, parapet), for roadmesh.tunnel's stone: each mapped line's pieces whose segments' middles are in
    the box (a wall split across tiles meets at the edge, not drawn twice), cut where a ground road (roads: build_tile's
    roads_out, (fid, spec, pts, ...)) runs or a gate stands. If supplied, context_out includes a small halo for other
    barriers' clearance. French walls fit both feet to the bank and clear the bridge geometry.
    ground(xy) -> the final drawn height in ENU. Falls back to elev(lat, lon) -> altitude."""
    if infra_fn is None or not STONE_ON:
        return []
    import geotiles

    x0, y0, x1, y1 = map(float, box)
    french = country == 'FR'
    # Include adjacent midspans when computing a foundation shared across two tile edges.
    pad = STONE_CONTEXT_M if context_out is not None or french else STONE_STEP_M
    lo_xy, hi_xy = np.asarray([x0, y0]), np.asarray([x1, y1])
    la, lo, _ = frame.enu_to_geodetic(np.array([x0-pad, x0-pad, x1+pad, x1+pad]),
                                      np.array([y0-pad, y1+pad, y0-pad, y1+pad]), np.zeros(4))
    try:
        keys = mapcells.cells_for_points(la, lo, pad_lat=0.00005, pad_lon=0.00005, max_cells=64)
    except (ValueError, OverflowError):
        return []
    lines, gates, seen = [], [], set()
    gate_lines = []
    for key in keys:
        try:
            feats = infra_fn(key)
        except Exception as ex:
            log.debug("stone walls: infrastructure cell %s unavailable: %s", key, ex)
            continue
        if feats is None or not len(feats) or feats.attrs.get("class") is None and feats.attrs.get("tags") is None:
            continue
        boxes = feats.boxes(frame)
        margin = pad + (12.1 if french else STONE_GATE_GAP_M) + STONE_STEP_M
        nearby = ((boxes[:, 2:] >= lo_xy - margin) & (boxes[:, :2] <= hi_xy + margin)).all(axis=1)
        classes, subtypes = feats.attrs.get('class'), feats.attrs.get('subtype')
        for i in np.flatnonzero(nearby):
            fid = str(feats.ids[i])
            if fid in seen:
                continue
            kind = int(feats.kind[i])
            if kind == mapgeom.POINT:
                cls = str(classes[i]).strip().lower() if classes is not None else ''
                tags = _tags(feats, i)
                barrier = tags.get('barrier')
                opening = barrier == 'entrance' or (cls == 'entrance' and subtypes is not None and subtypes[i] == 'barrier')
                radius = (gate_radius(feats, i, tags) if french else STONE_GATE_GAP_M
                          if cls in STONE_GATE_TYPES or barrier in STONE_GATE_TYPES or opening else None)
                if radius:
                    gates.append((*boxes[i, :2], radius))
                    seen.add(fid)
                continue
            if kind not in (mapgeom.LINE, mapgeom.POLYGON):
                continue
            tags = _tags(feats, i)
            if french and gate_radius(feats, i, tags):
                seen.add(fid)
                for part in feats.parts(i):
                    if part and len(part[0]) >= 2:
                        gate_lines.append(np.column_stack(mapgeom.enu_xy(feats, frame, np.asarray(part[0], np.float64))))
                continue
            wall = _stone_wall(feats, i, country, tags)
            if wall is None:
                continue
            h, masonry, retaining = wall
            seen.add(fid)
            if (_deck_level_hint(feats, i) or tags.get("location") in {"underground", "underwater", "underground_passage"}
                    or tags.get("tunnel") in {"yes", "true", "1"}):
                continue
            try:
                lv = float(np.asarray(feats.attrs.get("level"))[i])
            except (TypeError, ValueError, IndexError):
                lv = float("nan")
            try:
                layer = float(tags.get("layer", 0.0))
            except ValueError:
                layer = 0.0
            if any(math.isfinite(v) and v != 0 for v in (lv, layer)):
                continue
            for part in feats.parts(i):
                if not part or len(part[0]) < 2:
                    continue
                e, n = mapgeom.enu_xy(feats, frame, np.asarray(part[0], np.float64))
                line = np.column_stack((e, n))
                bands = getattr(elev, "content_bands", None)
                if bands and bands.intersects(line, STONE_STEP_M):
                    continue
                xy, along = _resample(line, STONE_STEP_M)
                if len(xy) < 2:
                    continue
                mid = (xy[:-1] + xy[1:]) / 2
                in_halo = ((mid >= lo_xy - pad) & (mid < hi_xy + pad)).all(axis=1)
                if in_halo.any():
                    d = np.gradient(xy, axis=0)
                    if len(xy) > 2 and np.max(abs(xy[0] - xy[-1])) < 1e-6:
                        d[0] = d[-1] = xy[1] - xy[-2]
                    d /= np.maximum(dnp.hypot(*d.T), 1e-9)[:, None]
                    normal = np.column_stack((-d[:, 1], d[:, 0]))
                    for a, b in _wall_runs(in_halo):
                        sl = slice(a, b+1)
                        lines.append((xy[sl], along[sl], normal[sl], h, masonry, retaining))
    if not lines:
        return []

    from roads import _Segs

    road_index = _Segs({i: (pts, float(getattr(spec, 'width', 0.) or 0.) / 2)
                        for i, (_fid, spec, pts, *_rest) in enumerate(roads)})
    gates = np.asarray(gates).reshape(-1, 3)
    probes_by_line = [np.concatenate((xy, (xy[:-1] + xy[1:]) / 2)) for xy, *_rest in lines]
    probe_xy = np.concatenate(probes_by_line)
    all_blocked = road_index.near(probe_xy, STONE_ROAD_GAP_M)
    if gate_lines:
        all_blocked |= _Segs({i: (line, .15) for i, line in enumerate(gate_lines)}).near(probe_xy, STONE_THICK_M / 2)
    access_blocked = None
    if french and (walks or drives):
        import boundarymesh
        access = boundarymesh._blocks((), (), walks, drives, (), (), ())
        access_index = _Segs({i: ([a, b], r) for i, (a, b, r, kind) in enumerate(access) if kind != 1})
        access_blocked = access_index.near(probe_xy, STONE_THICK_M / 2)
    runs = []
    offset = 0
    for (xy, along, normal, h, masonry, retaining), probes in zip(lines, probes_by_line):
        blocked = all_blocked[offset:offset + len(probes)]
        if access_blocked is not None and not retaining:
            # Include the full swept section of the property wall. A structural
            # retaining wall is supporting terrain and remains in its own pass.
            blocked |= access_blocked[offset:offset + len(probes)]
        offset += len(probes)
        if len(gates):
            close = gates[((gates[:, :2] >= probes.min(0) - gates[:, 2:]) &
                           (gates[:, :2] <= probes.max(0) + gates[:, 2:])).all(axis=1)]
            if len(close):
                distances = probes[:, None] - close[:, :2]
                blocked |= ((distances * distances).sum(axis=2) < close[:, 2] * close[:, 2]).any(axis=1)
        keep = ~(blocked[:len(xy)-1] | blocked[1:len(xy)] | blocked[len(xy):])
        for a, b in _wall_runs(keep):
            sl = slice(a, b+1)
            runs.append((xy[sl], along[sl], normal[sl], h, masonry, retaining))
    if not runs:
        return []
    out = []
    support = ground or (lambda xy: _ground_samples(frame, elev, xy))
    for (xy, along, normal, h, masonry, retaining), (profile, mid_ground) in zip(runs, _wall_ground(support, runs)):
        zz = profile[:, 0]
        low = profile[:, :3].min(1)
        feet = low - STONE_FOOT_M
        bank = french and retaining and not np.isfinite(h)
        if retaining:
            left, right = profile[:, -2:].T
            relief = np.abs(right - left)
            height = h if np.isfinite(h) else np.clip(relief + .20, STONE_RETAINING_H_M, STONE_H_RANGE[1])
            # Keep the cap visible at the mapped line and the foundation buried on the lower face.
            tops = np.maximum(low + height, zz + .10)
            if bank:
                bank_top = np.maximum.reduce((left, right, zz))
                tops = np.where(relief >= STONE_BANK_RELIEF_M, np.minimum(tops, bank_top + STONE_BANK_FREEBOARD_M), tops)
            finite = np.isfinite(tops) & np.isfinite(feet) & (tops - low <= STONE_H_RANGE[1] + .01)
        else:
            tops = zz + h
            finite = np.isfinite(tops) & np.isfinite(feet)
        mid = (xy[:-1] + xy[1:]) / 2
        inside = geotiles.box_owns(box, *mid.T)
        valid = finite[:-1] & finite[1:] & np.isfinite(mid_ground)
        if french:
            rise = np.maximum.reduce((abs(np.diff(tops)), abs(np.diff(feet)), abs(np.diff(zz))))
            valid &= rise <= np.diff(along) * STONE_CREST_GRADE + STONE_GRADE_SLACK_M
        # Keep the crest at its design height while extending both feet below a dip between wall sections.
        gap = (feet[:-1] + feet[1:]) / 2. - (mid_ground - STONE_FOOT_M)
        lower = np.where(valid, np.maximum(gap, 0.), 0.)
        feet -= np.maximum(np.r_[0., lower], np.r_[lower, 0.])
        if french:
            if decks or piers:
                valid &= _wall_structure_clear(xy, normal, feet, tops, decks, piers)
            if bank:
                for a, b in _wall_runs(valid):
                    if along[b] - along[a] < STONE_MIN_BANK_RUN_M:
                        valid[a:b] = False
        options = [(out, inside & valid)]
        if context_out is not None:
            options.append((context_out, valid))
        for sink, have in options:
            for a, b in _wall_runs(have):
                sl = slice(a, b+1)
                nl, top = normal[sl], tops[sl]
                sink.append({"base": xy[sl] + nl * (STONE_THICK_M / 2), "toward": nl, "top": top, "back_top": top,
                             "foot": feet[sl], "thick": np.full(len(top), STONE_THICK_M), "parapet": True,
                             "concrete": False, "mountain": False, "rock": False, "masonry": masonry,
                             "uv_along": along[sl]})
    return out


def tile_rows(frame, tx, ty, md, elev):
    """rows() for one road tile."""
    import roads
    box = roads.tile_bbox(tx, ty)

    def infra_fn(key):
        return md.cell(key, layers=("infrastructure",), kind="demand").layers.get("infrastructure")

    return rows(frame, infra_fn, box, elev)

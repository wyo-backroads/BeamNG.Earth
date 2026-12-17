"""Footbridges (GitHub #905: a footbridge over a river in Gunma, 36.3581 N 138.6982 E, was not there; its path ran on
the ground). The walkways are not drawn as roads (roads.STYLE leaves them out), so their bridges had no deck at all.

A walkway's bridge pieces (the classes grading.WALK_SPAN_CLASSES, OSM bridge=*) get a deck, edge protection and
piers, in the road tile's railway mesh (railways.tile_mesh: drawn, and colliding through its lean collider). The deck
runs between the ground at its ends (French path decks also fit both local approaches). Only where it clears what
it crosses: a carriageway under it by CLEAR_ROAD_M, the ground by CLEAR_GROUND_M somewhere, never buried more than
BURIED_M (inside END_M of its ends it may meet anything). A footbridge
over a street at grade in the elevation data (an overpass whose stairs or ramps the map has as other ways) would
need those climbs, and a slab at the street's level would block it: those are left out, as before.
Walkway tunnels stay as they are (the walkway is not drawn on the ground either).
"""
from dataclasses import dataclass

import numpy as np
import dnp

WALK_CLASSES = ("footway", "path", "pedestrian", "cycleway", "bridleway", "steps")   # (grading.WALK_SPAN_CLASSES)
STEP_M = 2.0                # m between cross-sections (railways.STEP_M)
WIDTH_M = {"cycleway": 3.0, "pedestrian": 3.0, "bridleway": 2.5}    # m, a deck's width by class (OSM width first)
WIDTH_DEFAULT_M = 2.0
WIDTH_RANGE_M = (1.0, 8.0)  # an OSM width outside this is ignored
DECK_D = 0.45               # m of slab under the walking surface
PARAPET_H, PARAPET_T = 1.1, 0.15    # m
RAIL_WIDTH_M = 0.05                # open handrails and posts
RAIL_POST_M = 1.5
RAIL_MATERIAL = "bne_rr_metal"
LIGHT_SPAN_M = 35.0                # a short pedestrian span can use a shallow slab and open edge
LIGHT_WIDTH_M = 3.0
LIGHT_DEPTH_M = 0.22
END_M = 3.0                 # m from either end where the deck may meet the ground (its abutments)
CLEAR_GROUND_M = 1.0        # m the deck's underside stands over the ground somewhere between those, at least
BURIED_M = 0.5              # m: the ground standing higher over the walking surface than this between them: no deck
CLEAR_ROAD_M = 4.5          # m its underside stands over a carriageway under it, at least
LEN_RANGE_M = (4.0, 400.0)  # a bridge piece's length (shorter: a culvert's boardwalk; longer: bad data)
PIER_EVERY = 20.0           # m between piers
PIER_ALONG = 0.6            # m
PIER_MIN_H = 2.0            # m: a lower deck stands on its ends alone
REACH_M = 30.0              # m round the tile the walkway bridges are taken


WALK_SURFACES = {"concrete": "bne_bridge_concrete", "asphalt": "bne_bridge_asphalt", "wood": "bne_bld_siding",
                 "metal": RAIL_MATERIAL, "paving_stones": "bne_eu_walk_pavers", "sett": "italy_cobblestone"}


@dataclass(frozen=True)
class Footbridge:
    material: str | None
    light: bool


def _box_hit(b, box):
    return b[0] <= box[2] and b[2] >= box[0] and b[1] <= box[3] and b[3] >= box[1]


def _width(feats, i, cls):
    import roads
    w = roads._rule_value(feats.rules.get("width"), i)
    if w is None:
        w = roads._osm(feats, "width", i, *WIDTH_RANGE_M)
    try:
        w = float(w) if w is not None else None
    except (TypeError, ValueError):
        w = None
    if w is not None and WIDTH_RANGE_M[0] <= w <= WIDTH_RANGE_M[1]:
        return w
    return WIDTH_M.get(cls, WIDTH_DEFAULT_M)


def parts(frame, cells, box, reach=REACH_M):
    """[(fid, xy (k, 2) every STEP_M, width m, style)]: the walkways' bridge pieces near box (x0, y0, x1, y1), each feature
    once (by id), in id order."""
    import franceroads
    import frpaths
    import mapgeom
    import railways
    import roads
    near = (box[0] - reach, box[1] - reach, box[2] + reach, box[3] + reach)
    seen, out = set(), []
    for feats in cells:
        if feats is None or len(feats) == 0 or "class" not in feats.attrs:
            continue
        sub = feats.attrs.get("subtype")
        cls = np.asarray(feats.attrs["class"]).astype(str)
        hit = np.isin(cls, WALK_CLASSES)
        if sub is not None:
            hit &= np.asarray(sub).astype(str) == "road"
        if hit.any():                   # (a street closed to cars is a road, its bridge the roads': roads.cycle_streets)
            hit &= ~roads.cycle_streets(feats)
        fb = None
        for i in np.flatnonzero(hit):
            c = str(cls[i])
            fid = str(feats.ids[i])
            if fid in seen:
                continue
            fb = feats.boxes(frame) if fb is None else fb
            if not _box_hit(fb[i], near):
                continue
            seen.add(fid)
            for kind, rings in railways._pieces(feats, i):
                if kind != "bridge":
                    continue
                for ring in rings:
                    e, n = mapgeom.enu_xy(feats, frame, ring)
                    xy = np.c_[e, n]
                    if len(xy) < 2 or not _box_hit((xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()),
                                                   near):
                        continue
                    xy = railways._resample(xy, STEP_M)
                    L = float(railways._arc(xy)[-1]) if len(xy) >= 2 else 0.0
                    if LEN_RANGE_M[0] <= L <= LEN_RANGE_M[1]:
                        w = _width(feats, i, c)
                        surface = roads.surface_token(roads._map_surface_value(feats, i))
                        if surface == "paved":
                            surface = "asphalt"
                        tag = feats.attrs.get("osm_bridge")
                        simple = tag is None or str(tag[i]).strip().lower() in ("", "yes", "true", "1")
                        style = Footbridge(WALK_SURFACES.get(surface), simple and w <= LIGHT_WIDTH_M and L <= LIGHT_SPAN_M)
                        part = (fid, xy, w, style)
                        if (franceroads.ON and c in frpaths.WIDTH and not roads.unbuilt(feats, i)
                                and franceroads.french_feature(feats, i)):
                            part = frpaths.bridge(frame, cells, part)
                        out.append(part)
    out.sort(key=lambda p: (p[0], float(p[1][0, 0]), float(p[1][0, 1])))
    return out


def _over_roads(xy, crossers):
    """Per point of xy: on a carriageway (crossers: [(centreline, half width, z)])."""
    on = np.zeros(len(xy), bool)
    for line, hw, _z in crossers:
        line = np.asarray(line, np.float64)[:, :2]
        if len(line) < 2:
            continue
        a, b = line[:-1], line[1:]
        d = b - a
        L2 = np.maximum((d * d).sum(1), 1e-12)
        t = np.clip(((xy[:, None, :] - a[None]) * d[None]).sum(2) / L2[None], 0.0, 1.0)
        dist = dnp.hypot(*(xy[:, None, :] - (a[None] + t[..., None] * d[None])).transpose(2, 0, 1)).min(1)
        on |= dist <= hw
    return on


def deck(xy, zg, crossers):
    """The walking surface's heights (k,) of a bridge piece xy (k, 2) over the ground zg (k,) there (the drawn ground:
    a road under it is its surface), or None where the straight line between its ends does not clear what it crosses
    (CLEAR_*). Pure."""
    import railways
    s = railways._arc(xy)
    L = float(s[-1])
    if L <= 0.0 or not np.isfinite(zg).all():
        return None
    z = zg[0] + (zg[-1] - zg[0]) * s / L
    mid = (s >= END_M) & (s <= L - END_M)
    if not mid.any():
        return None
    room = z - DECK_D - zg
    road = _over_roads(xy, crossers)
    if (room[mid & road] < CLEAR_ROAD_M).any():
        return None                 # (a slab across a carriageway at its level)
    if (z[mid] < zg[mid] - BURIED_M).any() or room[mid].max() < CLEAR_GROUND_M:
        return None                 # (in the ground: the elevation's own bridge, a hill; or nothing under it)
    return z


def _slab(mesh, left, right, tl, tr, v, u0, u1, concrete, up, material, depth):
    if len(v) >= 2:
        mesh.strip(np.c_[left, tl], np.c_[right, tr], u0, u1, v, material, up)
        mesh.strip(np.c_[left, tl - depth], np.c_[right, tr - depth], u0, u1, v, concrete, -up)


def _open_railing(mesh, edge, height, outer, stations, posts, material):
    """Continuous rails and equally spaced posts anchored on the span, independent of tile cuts."""
    r = RAIL_WIDTH_M / 2
    inside, outside = edge - outer * r, edge + outer * r
    normal = np.c_[outer, np.zeros(len(outer))]
    up = np.array([0., 0., 1.])
    v = stations / 3.
    for level in (PARAPET_H / 2, PARAPET_H):
        bottom = height + level - RAIL_WIDTH_M
        top = height + level
        a, b, c, d = np.c_[inside, bottom], np.c_[outside, bottom], np.c_[inside, top], np.c_[outside, top]
        mesh.strip(a, c, 0., .05, v, material, -normal)
        mesh.strip(b, d, 0., .05, v, material, normal)
        mesh.strip(c, d, 0., .05, v, material, up)
        mesh.strip(a, b, 0., .05, v, material, -up)
    if len(posts):
        centres = np.column_stack([dnp.interp(posts, stations, edge[:, i]) for i in range(2)])
        sideways = np.column_stack([dnp.interp(posts, stations, outer[:, i]) for i in range(2)])
        sideways /= np.maximum(dnp.norm(sideways, axis=1), 1e-9)[:, None]
        base = dnp.interp(posts, stations, height)
        mesh.boxes(centres, np.c_[sideways[:, 1], -sideways[:, 0]], sideways, r, r, base, base + PARAPET_H, material)


def add(mesh, bridges, ground, crossers, ex, concrete, small, obstacles=None):
    """The decks of bridges (parts') into railways' _Mesh mesh: the slab and its parapets over the points within ex (the
    tile's box with its overlap), the piers into small (railways.tile_mesh draws them with the sleepers, as room
    allows). ground(xy (n, 2)) -> z (one call for all of them)."""
    import railways
    if not bridges:
        return
    import frpaths
    points = [xy for _, xy, _, _ in bridges]
    extra = sum(map(len, points))
    points.extend(b.landing_probes for b in bridges if isinstance(b, frpaths.Bridge))
    zg_all = np.asarray(ground(np.concatenate(points)), np.float64)
    up = np.array([0.0, 0.0, 1.0])
    k = 0
    for part in bridges:
        _fid, xy, w, style = part
        zg = zg_all[k:k + len(xy)]
        k += len(xy)
        open_rails = style.light
        depth = LIGHT_DEPTH_M if open_rails else DECK_D
        if isinstance(part, frpaths.Bridge):
            landings = zg_all[extra:extra + 6]
            fit = frpaths.fitted_deck(xy, w, zg, landings, crossers)
            extra += 6
            if fit is None:
                continue
            z, tilt = fit
        else:
            z = deck(xy, zg, crossers)
            if z is None:
                continue
            tilt = None
        inside = (xy[:, 0] >= ex[0] - STEP_M) & (xy[:, 0] <= ex[2] + STEP_M) & \
                 (xy[:, 1] >= ex[1] - STEP_M) & (xy[:, 1] <= ex[3] + STEP_M)
        if not inside.any():
            continue
        material = mesh.mat(style.material) if style.material is not None else concrete
        u = railways._left(xy)
        s = railways._arc(xy)
        half = w / 2.0
        if tilt is None:
            zl, zr, split = z, z, (False, False)
        else:
            zl, zr, split = frpaths.landing_edges(s, w, z, tilt, landings)
        posts = np.linspace(0., s[-1], 1 + int(np.ceil(s[-1] / RAIL_POST_M))) if open_rails else np.empty(0)
        for i, j in railways._runs(~inside):
            sl = slice(i, j + 1)
            p, uu, t, v = xy[sl], u[sl], z[sl], s[sl] / 3.0
            out_l = np.c_[uu, np.zeros(len(p))]
            left, right = p + uu * half, p - uu * half
            tl, tr = zl[sl], zr[sl]
            start, finish = i == 0 and split[0], j == len(xy) - 1 and split[-1]
            body = slice(1 if start else 0, -1 if finish else None)
            _slab(mesh, left[body], right[body], tl[body], tr[body], v[body], 0., w / 3., concrete, up, material, depth)
            for fit, q in ((start, slice(0, 2)), (finish, slice(-2, None))):
                if fit:
                    # Replace this one strip with two sharing the measured centre.
                    _slab(mesh, left[q], p[q], tl[q], t[q], v[q], 0., w / 6., concrete, up, material, depth)
                    _slab(mesh, p[q], right[q], t[q], tr[q], v[q], w / 6., w / 3., concrete, up, material, depth)
            if tilt is not None:
                # Close the actual end, never the cut at a tile seam. A
                # steep bank can drop away under one corner even when the
                # centre meets its approach. Seat the end face below both
                # sampled edges without extending a fill into the channel.
                for end, k_end, sg in ((0, i, -1), (-1, j, 1)):
                    if k_end != (0 if end == 0 else len(xy) - 1):
                        continue
                    edge = [[*left[end], tl[end]], [*right[end], tr[end]]]
                    bank = list(landings.reshape(2, 3)[end, 1:])
                    uv = [0., w / 3.]
                    if split[end]:
                        edge.insert(1, [*p[end], t[end]])
                        bank.insert(1, t[end])
                        uv.insert(1, w / 6.)
                    top = np.asarray(edge)
                    low = top.copy()
                    low[:, 2] = np.minimum(top[:, 2] - depth, np.asarray(bank) - .08)
                    normal = sg * np.array([uu[end, 1], -uu[end, 0], 0.])
                    mesh.strip(top, low, 0., depth / 3., np.asarray(uv), concrete, normal)
            for sg, t in ((1, tl), (-1, tr)):
                o = out_l * sg
                edge = left if sg == 1 else right
                if open_rails:
                    mesh.strip(np.c_[edge, t], np.c_[edge, t - depth], 0.0, depth / 3.0, v, concrete, o)
                    near_posts = posts[(posts >= s[i]) & (posts <= s[j])]
                    _open_railing(mesh, edge, t, uu * sg, s[sl], near_posts, mesh.mat(RAIL_MATERIAL))
                    continue
                e_out = edge + uu * sg * PARAPET_T
                hi = t + PARAPET_H
                mesh.strip(np.c_[edge, t], np.c_[edge, hi], 0.0, 0.3, v, concrete, -o)
                mesh.strip(np.c_[edge, hi], np.c_[e_out, hi], 0.0, 0.05, v, concrete, up)
                mesh.strip(np.c_[e_out, hi], np.c_[e_out, t - depth], 0.0, 0.5, v, concrete, o)
            if obstacles is None:
                obstacles = (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
            pr = railways.pier_sites(s, xy, u, z, zg, i, j, obstacles, ground, PIER_EVERY, depth, PIER_MIN_H,
                                     np.array([PIER_ALONG / 2, max(half - 0.2, 0.4)]))
            if pr is not None:
                small.append((pr, PIER_ALONG / 2, max(half - 0.2, 0.4), concrete))



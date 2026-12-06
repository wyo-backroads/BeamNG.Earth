"""Mount mapped and inferred road lighting onto the generated bridge deck."""

from collections import defaultdict
import math

import numpy as np

import dnp
import furniture
import geotiles
import mapgeom
import roads


DECK_PICK_M = 1.8
ROAD_PICK_M = 1.8
FOOT_OUT_M = .17          # the bridge slab extends .45 m outside its paved surface
PEER_MIN_M, PEER_MAX_M = 12., 65.
PEER_SIDE_M = 2.2


def _segment_line(points, width, *, fid=None, bank=0., level=1., context=False, reach=DECK_PICK_M):
    points = np.asarray(points, np.float64)
    if len(points) < 2:
        return None
    radius = float(np.max(width)) / 2 + reach
    a = points[:-1]
    d = np.diff(points, axis=0)
    length = dnp.hypot(*d[:, :2].T)
    return (fid, a, d, length, np.broadcast_to(width, len(points)) / 2, np.broadcast_to(bank, len(points)), level,
            context, points[:, :2].min(0) - radius, points[:, :2].max(0) + radius)


def _nearest(q, line, reach):
    """Deck level and cross slope at a point's nearest supported station."""
    fid, a, d, length, half, bank, level, context, low, high = line
    if np.any(q < low) or np.any(q > high):
        return None
    v = q - a[:, :2]
    t = np.clip((v * d[:, :2]).sum(1) / np.maximum(length**2, 1e-9), 0., 1.)
    delta = v - d[:, :2] * t[:, None]
    distance = dnp.hypot(*delta.T)
    radii = half[:-1] * (1 - t) + half[1:] * t
    good = (distance <= radii + reach) & (length > 1e-4)
    if not good.any():
        return None
    j = int(np.argmin(np.where(good, distance, np.inf)))
    f = t[j]
    along = d[j, :2] / length[j]
    left = np.array([-along[1], along[0]])
    return (float(distance[j]), fid, a[j] + f * d[j], along, left, float(delta[j] @ left), radii[j],
            bank[j] * (1 - f) + bank[j + 1] * f, level, context)


def _candidates(q, lines, reach):
    return [h for line in lines if (h := _nearest(q, line, reach)) is not None]


def _mount(row, hit, deck_lines, permit_other_side=False):
    """Fit the mounting point to the shoulder and aim its arm onto its own deck."""
    _, fid, p, _along, normal, lateral, half, bank, _level, _context = hit
    side = 1. if lateral >= 0. else -1.
    for side in (side, -side) if permit_other_side else (side,):
        off = side * (half + FOOT_OUT_M)
        xy = p[:2] + normal * off
        z = p[2] + bank * off
        for distance, other, q, _u, _n, across, width, tilt, _layer, _ctx in _candidates(xy, deck_lines, 0.2):
            other_z = q[2] + tilt * across
            if other != fid and distance < width + .08 and abs(other_z - z) < 1.0:
                break           # an adjacent lane overlaps this shoulder
            if distance < width and z + 1.0 < other_z < z + row[6] + .5:
                break           # a higher deck would intersect the lamp
        else:
            post = list(row[:9])
            post[1:4] = [round(float(v), 2) for v in (*xy, z)]
            if row[0] not in ("streetlight_high_mast", "streetlight_pedestrian"):
                toward = -normal * side
                yaw = furniture._yaw(*toward) + (90. if row[0] == "streetlight_straight_mast" else 0.)
                post[4] = round(yaw % 360., 1)
            return post
    return None


def _sites(frame, feats, index, fid, spacing):
    for part in roads.bridge_parts(feats, index):
        e, n = mapgeom.enu_xy(feats, frame, part)
        points = np.column_stack((e, n, np.zeros(len(part))))
        length = furniture._arclen(points)[-1]
        if length < 8.:
            continue
        first = furniture._h01(fid, "pphase") * spacing
        at = np.arange(first, length - furniture.END_CLEAR_M, spacing)
        at = at[at >= furniture.END_CLEAR_M]
        if not len(at):
            at = np.array([length / 2])
        yield from zip(*furniture._at(points, at))


def plan(frame, box, chunks, ground, mapped, sources, region=None, left_hand=False, in_country=None):
    """Separate the ground's mapped posts from the posts mounted on their own bridge deck."""
    from worldprops import _tags_of

    active = {ch.get("fid") for ch in chunks if ch.get("deck") and len(ch["n"]) >= 2}
    levels = {}
    for fid in active & sources.keys():
        feats, i, _spec = sources[fid]
        tags = _tags_of(feats, i)
        try:
            layer = tags.get("layer")
            if layer is None and (layer_values := feats.attrs.get("osm_layer")) is not None:
                layer = layer_values[i]
            level = float(layer)
            if math.isfinite(level):
                levels[fid] = level
                continue
        except (ValueError, TypeError):
            pass
        local = roads.bridge_levels(feats, i)
        levels[fid] = local[0] if local and all(v == local[0] for v in local) else 1.
    deck_lines = []
    for ch in chunks:
        if not ch.get("deck") or len(ch["n"]) < 2:
            continue
        fid = ch.get("fid")
        widths = ch.get("ws")
        bank = ch.get("bk")
        line = _segment_line(ch["n"], ch["w"] if widths is None else widths, fid=fid, bank=0. if bank is None else bank,
                             level=levels.get(fid, 1.), context=ch.get("ctx", False))
        deck_lines.append(line)
    if not deck_lines:
        return mapped, []

    ground_lines = [_segment_line(pts, sp.width, reach=ROAD_PICK_M) for _fid, sp, pts, _lon in ground if len(pts) >= 2]
    base, fitted = [], []
    provisional = []
    peers = defaultdict(list)
    for row in mapped or ():
        # The source's layer follows its optional lens colour in the internal row.
        layer = row[9] if len(row) > 9 else None
        if layer is not None and layer != "bridge" and layer <= 0.:
            base.append(row)
            continue
        q = np.asarray(row[1:3])
        hits = _candidates(q, deck_lines, DECK_PICK_M)
        if layer is not None and layer != "bridge":
            hits = [h for h in hits if h[8] == layer]
        if not hits:
            base.append(row)
            continue
        hit = min(hits, key=lambda h: (h[0], h[9]))
        lower = min(_candidates(q, ground_lines, ROAD_PICK_M), key=lambda h: h[0], default=None)
        uncertain = layer is None and lower is not None and lower[0] <= hit[0] + 1.0
        provisional.append((row, hit, lower if uncertain else None))
        if not uncertain:
            peers[hit[1]].append(hit)

    mapped_decks = set()
    for row, h, lower in provisional:
        fid, at, direction, offset = h[1], h[2][:2], h[3], h[5]
        if lower is not None and (
            abs(lower[3] @ direction) > .8 or not any(
                abs(peer[5] - offset) <= PEER_SIDE_M and PEER_MIN_M <= abs((peer[2][:2] - at) @ direction) <= PEER_MAX_M
                for peer in peers[fid]
            )
        ):
            base.append(row)
            continue
        mounted = _mount(row, h, deck_lines)
        if mounted is None:
            continue
        if in_country is not None and not in_country(*mounted[1:3]):
            base.append(row)
            continue
        mapped_decks.add(fid)
        if geotiles.box_owns(box, *mounted[1:3]):
            fitted.append(mounted)

    lamps = furniture.lamp_spacing(region)
    regional_spacing = "na" if furniture._na(region) else None
    lit = {}
    for fid, (feats, i, sp) in sources.items():
        if fid in mapped_decks:
            continue
        values = feats.attrs.get("osm_lit")
        tag = str(values[i]).lower().strip() if values is not None else str(_tags_of(feats, i).get("lit", "")).lower()
        highway = sp.cls in furniture.HIGHWAY_CLASSES
        if (tag == "no" or sp.cls == "raceway" or
            (tag not in {"yes", "24/7", "automatic"} and not (
                furniture.highway_lit(region, sp.link, sp.urban) if highway else sp.urban and sp.cls in lamps
            ))
        ):
            continue
        lit[fid] = (feats, i, sp, highway)
    for fid, (feats, i, sp, highway) in lit.items():
        own = [line for line in deck_lines if line[0] == fid]
        if not own:
            continue
        spacing = ((furniture.LINK_LAMP_SPACING if sp.link else furniture.HIGHWAY_LAMP_SPACING)[regional_spacing]
                   if highway else lamps.get(sp.cls, (furniture.HIGHWAY_LAMP_SPACING[None], False))[0])
        height = furniture.HIGHWAY_LAMP_H[regional_spacing] if highway and not sp.link else furniture.LAMP_H[furniture.G_LAMP]
        side = (sp.dir if left_hand else -sp.dir) if sp.oneway and sp.dir else (
            1 if furniture._h01(fid, "pside") < .5 else -1)
        for p, along in _sites(frame, feats, i, fid, spacing):
            # The source supplies a stable station origin. The generated deck supplies each actual mount.
            if not (box[0] - sp.width <= p[0] <= box[2] + sp.width and box[1] - sp.width <= p[1] <= box[3] + sp.width):
                continue
            hit = min(_candidates(p[:2], own, DECK_PICK_M), key=lambda h: (h[0], h[9]), default=None)
            if hit is None:
                continue
            hit = (*hit[:5], side if along @ hit[3] >= 0 else -side, *hit[6:])
            row = _mount([furniture.G_LAMP, 0., 0., 0., 0., 1., height, 0.], hit, deck_lines, permit_other_side=True)
            if row is not None and geotiles.box_owns(box, *row[1:3]) and (in_country is None or in_country(*row[1:3])):
                fitted.append(row)
    return base, fitted

"""Infer scenic motorway noise walls near clusters of mapped Swiss homes."""
import numpy as np

import droprails
import fences
import guardrails
import swissnational

STEP_M = fences.WALL_LEN
HOME_REACH_M = 110.0
MIN_HOMES = 3
OUT_M = 3.4
HOME_CLASSES = {"house", "detached", "semidetached_house", "terrace", "residential",
                "apartments", "apartment", "dwelling_house", "chalet", "bungalow", "farmhouse"}


def motorway(spec):
    return spec is not None and spec.kind == "paved" and spec.cls == "motorway" and spec.width > 0


def mapped_centres(props):
    centres = []
    for row in props:
        if len(row) >= 8 and row[0] in {"ch_noisewall", fences.G_WALL}:
            angle = np.radians(row[4])
            normal = np.array([np.cos(angle), np.sin(angle)])
            centres.append(np.asarray(row[1:3]) + fences.WALL_ACROSS * normal
                           + fences.WALL_ALONG * np.array([-normal[1], normal[0]]))
    return np.asarray(centres)


def surveyed(frame, box, elev, roads, props):
    from swisssigns import corridors

    x0, y0, x1, y1 = box
    mapped = mapped_centres(props)
    output = []
    for run in corridors()["walls"]:
        lat = np.array([p["lat"] for p in run["points"]])
        lon = np.array([p["lon"] for p in run["points"]])
        x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
        if max(x) < x0 or min(x) >= x1 or max(y) < y0 or min(y) >= y1:
            continue
        stations = [(q, t) for q,t in fences._centres(np.c_[x,y], STEP_M)
                    if x0 <= q[0] < x1 and y0 <= q[1] < y1]
        if not stations:
            continue
        points, tangent = map(np.asarray, zip(*stations))
        clear = np.ones(len(points), dtype=bool)
        if len(mapped):
            clear &= (np.linalg.norm(points[:, None] - mapped[None], axis=2) >= 5).all(1)
        segments = guardrails._road_segments(roads)
        for sample in (points, points - tangent * STEP_M / 2, points + tangent * STEP_M / 2):
            clear &= droprails._clear(sample, segments, .25)
        height = droprails._ground(frame, elev, points)
        for i in np.flatnonzero(clear & np.isfinite(height)):
            px, py, yaw = fences._place(fences.G_WALL, points[i], tangent[i])
            output.append(["ch_noisewall", px, py, float(height[i] - .10), yaw, 1., fences.WALL_H, 0.])
    return output


def rows(frame, tx, ty, md, box, elev, roads, decks, props):
    """Run only for Swiss motorway tiles and use buildings from neighbouring tiles too."""
    from buildings import near_rings

    x0, y0, x1, y1 = box
    if not swissnational.contains(frame, (x0 + x1) / 2, (y0 + y1) / 2):
        return []
    known = surveyed(frame, box, elev, roads, props)
    if not any(motorway(row[1]) for row in roads):
        return known
    rings = near_rings(frame, tx, ty, md, margin=HOME_REACH_M + 50, classes=HOME_CLASSES)
    if len(rings) < MIN_HOMES:
        return known
    obstacles = near_rings(frame, tx, ty, md, margin=30)
    return known + panels(frame, box, elev, roads, decks, [*props, *known], [r.mean(axis=0) for r in rings], obstacles)


def panels(frame, box, elev, roads, decks, props, homes, rings=()):
    if len(homes) < MIN_HOMES:
        return []
    homes = np.unique(np.round(np.asarray(homes, dtype=float), 1), axis=0)
    if len(homes) < MIN_HOMES:
        return []
    carriageways = guardrails._road_segments(roads)
    deck_segments = guardrails._deck_segments(decks)
    mapped = mapped_centres(props)
    x0, y0, x1, y1 = box
    out = []
    seen = set()
    for fid, spec, line, *_ in roads:
        if not motorway(spec):
            continue
        line = np.asarray(line, dtype=float)
        if line.ndim != 2 or line.shape[1] < 3 or len(line) < 2:
            continue
        ident = (str(fid), tuple(line[0, :2]), tuple(line[-1, :2]))
        if ident in seen:
            continue
        seen.add(ident)
        line = line[np.r_[True, np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1) > 1e-6]]
        if len(line) < 2:
            continue
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))]
        stations = np.arange(STEP_M / 2, arc[-1] - STEP_M / 2 + 1e-6, STEP_M)
        if len(stations) < 5:
            continue
        pos = np.column_stack([np.interp(stations, arc, line[:, i]) for i in range(3)])
        near = ((x0 - 50 < pos[:, 0]) & (pos[:, 0] < x1 + 50)
                & (y0 - 50 < pos[:, 1]) & (pos[:, 1] < y1 + 50))
        stations, pos = stations[near], pos[near]
        if len(pos) < 5:
            continue
        ahead = np.column_stack([np.interp(stations + STEP_M / 2, arc, line[:, i]) for i in range(2)])
        behind = np.column_stack([np.interp(stations - STEP_M / 2, arc, line[:, i]) for i in range(2)])
        direction = ahead - behind
        length = np.linalg.norm(direction, axis=1)
        tangent = direction / np.maximum(length, 1e-9)[:, None]
        left = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        for side in (1, -1):
            normal = side * left
            offset = spec.width / 2 + OUT_M
            q = pos[:, :2] + offset * normal
            a, b = behind + offset * normal, ahead + offset * normal
            delta = homes[None] - q[:, None]
            qualifying = ((delta * normal[:, None]).sum(2) > 2
                          ) & ((delta * delta).sum(2) < HOME_REACH_M ** 2)
            ok = (qualifying.sum(1) >= MIN_HOMES) & (length > STEP_M * .9)
            for sample in (a, q, b, q + 5 * normal, q + 12 * normal):
                ok &= droprails._clear(sample, carriageways, 1.0)
            if len(mapped):
                ok &= (np.linalg.norm(q[:, None] - mapped[None], axis=2) >= 8).all(1)
            if deck_segments is not None:
                ok &= np.array([guardrails._relate(p, deck_segments) is None for p in q])
            if not ok.any():
                continue
            # Clearance checks also include the wall ends and building bounds.
            for ring in rings:
                lo, hi = ring.min(0) - .6, ring.max(0) + .6
                intersects = ((np.maximum(a, b) >= lo) & (np.minimum(a, b) <= hi)).all(1)
                ok &= ~intersects
            if not ok.any():
                continue
            z = droprails._ground(frame, elev, q)
            za, zb = droprails._ground(frame, elev, a), droprails._ground(frame, elev, b)
            ok &= np.isfinite(z + za + zb) & (np.abs(z - pos[:, 2]) < 2.0) & (np.abs(za - zb) < .55)
            for i in np.flatnonzero(droprails.runs(ok, gap=0, min_len=5, lead=0)):
                x, y = q[i]
                if x0 <= x < x1 and y0 <= y < y1 and swissnational.contains(frame, x, y):
                    px, py, yaw = fences._place(fences.G_WALL, q[i], tangent[i] * side)
                    out.append(["ch_noisewall", px, py, float(z[i] - .10), yaw, 1., fences.WALL_H, 0.])
    return out

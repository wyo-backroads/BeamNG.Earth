"""Occasional French motorway safety boards, separate from the legal speed signs."""

import math

import numpy as np

import dmath
import dnp
import exitsigns
import frmotorwaymarkers
import geotiles
import signplacement

SIGNATURE = "fr-safety-boards-2"
CORRIDOR_MODELS = (
    "fr_safety_corridor_slow", "fr_safety_corridor_move", "fr_safety_corridor_change_lane",
)
RAIN_MODEL = "fr_safety_rain_speed_reminder"

# Trial stretches in the annex to the 5 April 2022 order (INTS2210704A).
# https://www.legifrance.gouv.fr/jorf/id/JORFSCTA000045570830
# The first station is the RRN2026 PR projected onto the directed OSM way.
# Following stations are spaced 300 m along the same mapped carriageway.
# These are reproducible scenery anchors, rather than surveyed sign poles.
# RRN2026: Ministère de la Transition écologique, Licence Ouverte 2.0.
# Road geometry: © OpenStreetMap contributors, ODbL 1.0.
CORRIDORS = (
    # A11 PR 38, toward Chartres, OSM way 128525165.
    ((48.5108539, 1.7560730, 262.21), (48.5104883, 1.7520381, 262.21),
     (48.5101227, 1.7480031, 262.21)),
    # A62 PR 12, toward Toulouse, OSM way 1198081630.
    ((44.6778706, -0.4847859, 139.68), (44.6759125, -0.4821786, 134.67),
     (44.6741410, -0.4793187, 129.49)),
    # A7 PR 9, southbound at Vienne.
    ((45.4491529, 4.8285790, 192.20), (45.4465161, 4.8277583, 192.43),
     (45.4438796, 4.8269361, 192.32)),
    # A10 PR 523, northbound at Virsac.
    ((45.0429695, -0.4480162, 336.41), (45.0454675, -0.4494589, 337.93),
     (45.0479924, -0.4508063, 339.37)),
)
RAIN_SITES = ((48.5114375, 1.7616878, 259.16),)  # A11 westbound, toward Chartres.


def explicit_130(table, i):
    """Only fully covered 130 km/h features can carry the fixed 130/110 board."""
    if table is None:
        return False
    rows = sorted(table.rows(i), key=lambda row: table.start[row])
    edge = 0.0
    for row in rows:
        if table.start[row] > edge + 1e-6 or float(table.value[row]) != 130.0:
            return False
        edge = max(edge, table.end[row])
    return edge >= 1.0 - 1e-6


def _reviewed_sites(frame, box, series, models):
    east, north, _ = frame.geodetic_to_enu(*np.array(series)[:, :2].T, 0.0)
    for x, y, (lat, lon, bearing), model in zip(east, north, series, models):
        if not geotiles.box_owns(box, x, y):
            continue
        ang = math.radians(bearing)
        here = np.array([x, y])
        # Resolve true bearing in the current tile frame, including after rebases.
        north_pt = np.asarray(frame.geodetic_to_enu(lat + .0001, lon, 0.))[:2]
        local_north = north_pt - here
        local_north /= dnp.norm(local_north)
        local_east = np.array([local_north[1], -local_north[0]])
        yield model, here, local_east * dmath.sin(ang) + local_north * dmath.cos(ang), None


def _sites(frame, box, roads):
    for series in CORRIDORS:
        yield from _reviewed_sites(frame, box, series, CORRIDOR_MODELS)
    yield from _reviewed_sites(frame, box, RAIN_SITES, (RAIN_MODEL,))

    if len(roads) < 2:
        return
    for lon, lat, _, pr in frmotorwaymarkers.nearby(frame, box):
        if pr % 40 != 17:
            continue
        at = np.asarray(frame.geodetic_to_enu(lat * 1e-7, lon * 1e-7, 0.))
        if not geotiles.box_owns(box, *at[:2]):
            continue
        pair = frmotorwaymarkers._median(roads, at)
        if pair is not None:
            centre, direction, _, _, carriageways = pair
            # Pick one direction by compass bearing so input row order has no effect.
            if tuple(direction) < (0., 0.):
                direction = -direction
            if (pr // 40) % 2:
                direction = -direction
            yield RAIN_MODEL, centre[:2], direction, frozenset(carriageways)


def place(frame, roads, box, country_at, *, ground=None, decks=(), guardrails=(),
          obstacles=None, occupied=(), pavement_rings=(), speed_130=None):
    """Render-only rows for the existing Forest prop stream, owned by fixed WGS84 stations."""
    import euguardrails

    mainlines = [row for row in roads if row[1].cls == "motorway" and row[1].kind == "paved"
                 and row[1].oneway and row[1].dir and not row[1].link and len(row[2]) >= 2]
    if not mainlines:
        return []
    sites = list(_sites(frame, box, mainlines))
    if not sites:
        return []

    pavement = signplacement.pavement(
        [(sp.width / 2, line) for _, sp, line, _ in roads]
        + [(half, line) for line, half in decks], pavement_rings,
    )
    rails = euguardrails._rail_segments(guardrails)
    obstacles = obstacles or signplacement.Context(ground=ground)
    ramps = [line[:, :2] for _, sp, line, _ in roads if sp.link and len(line) >= 2]
    taken = [np.asarray(row[1:3], float) for row in occupied if len(row) >= 3]
    result = []
    for model, at, direction, carriageways in sites:
        rain = model == RAIN_MODEL
        if country_at(*at, 0.0) != "FR" or any(_near_path(at, line, 60.0) for line in ramps):
            continue
        rows = [(fid, spec, line, spec.width) for fid, spec, line, _ in mainlines
                if carriageways is None or fid in carriageways]
        candidates = []
        for row in rows:
            near = exitsigns._nearest(at, (row,))
            if (near is not None and near[0] <= 20.
                    and float(dnp.matmul(near[7] * near[2].dir, direction)) >= .92):
                candidates.append(near)
        if not candidates:
            continue
        _, fid, spec, line, k, t, xy, tangent = min(candidates, key=lambda near: (near[0], str(near[1])))
        if rain and (speed_130 is None or not speed_130(fid)):
            continue
        travel = tangent * spec.dir
        right = np.array([travel[1], -travel[0]])
        road_z = float(line[k, 2] * (1 - t) + line[k + 1, 2] * t)
        width, span, height = (1.74, 1.10, 3.77) if rain else (1.55, .99, 2.63)
        for offset in (2.3, 3.0, 3.8, 4.7, 5.6):
            q = xy + right * (spec.width / 2 + width / 2 + offset)
            a, _, b = signplacement.span(q, travel, width)
            if (country_at(*q, road_z) != "FR" or not pavement.visible(a, b, .5)
                    or not obstacles.post(q, travel, width, [xy - travel * 30.])
                    or any(euguardrails._near_barrier(p, rails, .70) for p in (a, q, b))
                    or any(dnp.norm(q - p) < 12. for p in taken)):
                continue
            feet = signplacement.span(q, travel, span)[::2]
            heights = [obstacles.z(p, road_z) for p in feet]
            if not np.isfinite(heights).all() or max(heights) - min(heights) > .30:
                continue
            z = min(heights)
            if not road_z - 1.0 <= z <= road_z + 1.5:
                continue
            yaw = math.degrees(dmath.atan2(-travel[0], travel[1]))
            result.append([model, float(q[0]), float(q[1]), z, yaw, 1.0, height, 0.0])
            taken.append(q)
            break
    return result


def _near_path(point, line, margin):
    if np.any(point < line.min(0) - margin) or np.any(point > line.max(0) + margin):
        return False
    near = exitsigns._nearest(point, ((None, None, line, 0.),))
    return near is not None and near[0] < margin

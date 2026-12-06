"""Surveyed corrections at the A40's Chamoise and Sylans tunnel mouths."""

import numpy as np

import dnp


# The ground DEM samples the cliff below each mouth. Use the existing viaduct
# profile's approximate geodetic height at the seam, with its approach grade.
# Values are (latitude, longitude, ellipsoid height in metres, grade into the deck).
PORTALS = {
    "ecc2526f-e878-47bf-b0e0-cf8910e01e45": (46.1412300, 5.6132992, 573.6, -.015),
    "7e1e1a15-a906-48be-b605-e27b7492a612": (46.1414521, 5.6131089, 573.5, -.004),
}
WEST_MOUTHS = {
    "ecc2526f-e878-47bf-b0e0-cf8910e01e45": (46.1269173, 5.5768244),
    "7e1e1a15-a906-48be-b605-e27b7492a612": (46.1271352, 5.5764294),
}
# IGN BD TOPO A40 records TRONROUT0000000009036442 and 9036443.
# The access road crosses over the buried concrete throats, not at grade.
WEST_FLOORS = {
    "ecc2526f-e878-47bf-b0e0-cf8910e01e45": 583.2,
    "7e1e1a15-a906-48be-b605-e27b7492a612": 583.1,
}
WEST_BOX_M = 64.0
WEST_BOX_HEIGHT = 5.5
WEST_APPROACH_M = 125.0

# IGN BD TOPO access road TRONROUT0000000009038566 (Licence Ouverte 2.0).
WEST_ACCESS = "21722581-6b62-4763-a848-5a118040d9a3"
WEST_ACCESS_PROFILE = np.array([
    (5.57521165, 582.7), (5.57543500, 584.7), (5.57575579, 586.8),
    (5.57603119, 588.1), (5.57625852, 588.5), (5.57639275, 589.0),
    (5.57657305, 589.6), (5.57666642, 589.7), (5.57678001, 589.7),
    (5.57711582, 590.0), (5.57728809, 589.8), (5.57746302, 589.9),
])
WEST_ACCESS_BLEND_DEG = .00030
MATCH_M = 8.0
DAYLIGHT_M = 8.0
DECK_EASE_M = 100.0
TUNNEL_EASE_M = 320.0
GROUND_EASE_M = 205.0

# IGN BD TOPO, TRONROUT0000000009027959 (Licence Ouverte 2.0), matched to the
# Overture centreline. The DEM samples the A40 embankment at both of these mouths.
SYLANS_TUNNEL = "0f2e1b27-aeb1-4105-88e2-3d32d77c2ed0"
SYLANS_EAST = (46.15963572, 5.65161288, 600.3)
SYLANS_WEST = (46.15966082, 5.65072171, 603.6)
SYLANS_HEIGHT = 5.5
SYLANS_APPROACH_GRADE = .047

# The two short slips at the east mouth split towards the D1084 and the rest area.
# Each entry describes the open road's far end (same IGN survey, sections 9027973/4).
SYLANS_NORTH_FORK = (46.15968031, 5.65185964, 600.4)
SYLANS_SOUTH_FORK = (46.15956512, 5.65186501, 600.0)
SYLANS_SLIPS = {
    "85dd1978-91d7-45f4-9ad9-76ff5277e313": SYLANS_NORTH_FORK,
    "ecdc1681-e071-4669-b6cd-364d4e2892de": SYLANS_SOUTH_FORK,
}
SYLANS_CONNECTIONS = {
    "7e7161bd-18f6-4190-9350-c14fff68959f": (SYLANS_NORTH_FORK, 16.),
    "7e9040cd-7b8d-4ccf-8c45-8647120bff23": (SYLANS_NORTH_FORK, 16.),
    "94c6a92a-0b1d-4219-9a86-cee1d3bb8c90": (SYLANS_SOUTH_FORK, 16.),
    "e8e57235-e259-4d3e-a5bc-77c4f1c091bf": (SYLANS_SOUTH_FORK, 16.),
    "91f36237-8b12-4343-8175-90753c6dc1c6": ((46.15958742, 5.65177917, 600.), 36.),
}


def plan_tags(key):
    """Keep terrain plans around the corrected corridor separate from older plans."""
    import mapcells

    w, s, e, n = mapcells.CellKey(*key).bounds()
    tags = []
    if s <= 46.146 and n >= 46.122 and w <= 5.620 and e >= 5.570:
        tags.append("chamoise-portals-v2")
    if s <= 46.161 and n >= 46.158 and w <= 5.654 and e >= 5.649:
        tags.append("sylans-underpass-v1")
    return tuple(tags)


def _point(frame, anchor):
    return np.asarray(frame.geodetic_to_enu(*anchor[:2], 0.)[:2])


def _height(frame, xy, height):
    lat, lon, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.)
    return np.asarray(frame.geodetic_to_enu(lat, lon, height)[2], np.float64)


def sylans_floor(frame, fid, xy):
    """The floor of the surveyed box between its two mapped mouths, in either direction."""
    if fid != SYLANS_TUNNEL or len(xy) < 2:
        return None
    east, west = (_point(frame, point) for point in (SYLANS_EAST, SYLANS_WEST))
    distance = dnp.hypot(*np.diff(xy, axis=0).T)
    arc = np.r_[0., np.cumsum(distance)]
    backwards = np.linalg.norm(xy[-1] - east) < np.linalg.norm(xy[0] - east)
    a, b = (west, east) if backwards else (east, west)
    if arc[-1] <= 0. or max(np.linalg.norm(xy[0] - a), np.linalg.norm(xy[-1] - b)) > 4.:
        return None
    h0, h1 = (SYLANS_WEST[2], SYLANS_EAST[2]) if backwards else (SYLANS_EAST[2], SYLANS_WEST[2])
    return _height(frame, xy, h0 + (h1 - h0) * (arc / arc[-1]))


def sylans_approaches(frame, plans):
    """Continue the surveyed floor to the open roads and ease back to the surrounding grades."""
    for fid, plan in plans:
        joint = SYLANS_CONNECTIONS.get(fid)
        if fid != SYLANS_TUNNEL and fid not in SYLANS_SLIPS and joint is None:
            continue
        west = fid == SYLANS_TUNNEL
        mouth = joint[0] if joint else (SYLANS_WEST if west else SYLANS_EAST)
        xy = np.asarray(plan.xy, np.float64)
        origin = _point(frame, mouth)
        end = int(np.argmin(np.linalg.norm(xy[[0, -1]] - origin, axis=1)))
        step = 1 if end == 0 else -1
        xy = xy[::step]
        if np.linalg.norm(xy[0] - origin) > 4.:
            continue
        arc = np.r_[0., np.cumsum(dnp.hypot(*np.diff(xy, axis=0).T))]
        if arc[-1] <= 0.:
            continue
        z = plan.z[::step]
        if joint is not None:
            fade = np.clip(1. - arc / joint[1], 0., 1.)
            z += (mouth[2] - z[0]) * fade**2 * (3. - 2. * fade)
        elif west:
            # Surveyed grades flatten as the west ramp leaves the embankment.
            target = mouth[2] + SYLANS_APPROACH_GRADE * arc
            blend = np.clip((arc - 38.) / 20., 0., 1.)
            blend = blend**2 * (3. - 2. * blend)
            z[:] = (1. - blend) * target + blend * z
        else:
            far = SYLANS_SLIPS[fid]
            if np.linalg.norm(xy[-1] - _point(frame, far)) > 4.:
                continue
            t = arc / arc[-1]
            # Leave the tunnel on its incoming grade, then meet the neighbouring road smoothly.
            delta = far[2] - mouth[2]
            z[:] = (mouth[2] + delta * t**2 * (3. - 2. * t)
                    - SYLANS_APPROACH_GRADE * arc * (1. - t)**2 - .025 * arc * t * (t - 1.))


def _match(frame, anchors, fid, xy):
    anchor = anchors.get(str(fid).split("~lanes", 1)[0].split(".", 1)[0])
    if anchor is None or len(xy) < 3:
        return None
    e, n, _ = frame.geodetic_to_enu(*anchor[:2], 0.0)
    distances = dnp.hypot(*(np.asarray(xy)[[0, -1], :2] - [e, n]).T)
    end = 0 if distances[0] < distances[1] else -1
    if distances[end] > MATCH_M:
        return None
    return end, anchor


def west_end(frame, fid, xy):
    """Index of the endpoint at a western mouth, if the way reaches one."""
    matched = _match(frame, WEST_MOUTHS, fid, xy)
    return matched[0] if matched is not None else None


def west_station(frame, fid, xy):
    """The surveyed floor where the motorway enters the hillside."""
    matched = _match(frame, WEST_MOUTHS, fid, xy)
    if matched is None:
        return None
    end, _ = matched
    height = WEST_FLOORS[str(fid).split("~lanes", 1)[0].split(".", 1)[0]]
    return end, float(_height(frame, xy[[end]], height)[0]), 0.


def west_box(s, kinds, target):
    """Keep the west approach covered across the service road up to the deeper bore."""
    if target is None:
        return
    distance = np.abs(s - s[target[0]])
    # The legacy solve can leave the first 70–90 m open through the crossing.
    # Any residual open stubs inside the surveyed throat belong to the bore.
    kinds[(distance <= WEST_BOX_M) | ((distance <= WEST_APPROACH_M) & (kinds == 0))] = 1


def west_approaches(frame, plans, lift):
    """Fit the three ground roads serving the west portals to the survey."""
    for fid, plan in plans:
        if fid == WEST_ACCESS:
            _, lon, _ = frame.enu_to_geodetic(*np.asarray(plan.xy).T, 0.)
            stations, heights = WEST_ACCESS_PROFILE.T
            outside = np.maximum(stations[0] - lon, lon - stations[-1])
            fade = np.clip(outside / WEST_ACCESS_BLEND_DEG, 0., 1.)
            keep = 1. - fade**2 * (3. - 2. * fade)
            target = dnp.interp(lon, stations, heights)
            plan.z[:] += keep * (target - lift - plan.z)
            continue
        matched = _match(frame, WEST_MOUTHS, fid, plan.xy)
        if matched is not None:
            end, _ = matched
            height = WEST_FLOORS[str(fid).split("~lanes", 1)[0]]
            plan.z[:] = ease(plan.xy, plan.z, (end, height - lift, 0.), WEST_APPROACH_M)


def station(frame, fid, xy, *, deck):
    """(end index, height, grade into the part) at a known viaduct mouth."""
    matched = _match(frame, PORTALS, fid, xy)
    if matched is None:
        return None
    end, (_lat, _lon, height, grade) = matched
    lat, lon, _ = frame.enu_to_geodetic(*xy[end, :2], 0.0)
    z = float(frame.geodetic_to_enu(lat, lon, height)[2])
    return end, z, grade if deck else -grade


def ease(xy, z, target, reach):
    """A cubic vertical curve meeting both the portal and the existing profile tangentially."""
    if target is None or not np.isfinite(z).all():
        return z
    end, height, grade = target
    step = 1 if end == 0 else -1
    pts = np.asarray(xy, np.float64)[::step, :2]
    profile = np.asarray(z, np.float64)[::step].copy()
    arc = np.r_[0., np.cumsum(dnp.hypot(*np.diff(pts, axis=0).T))]
    j = min(int(np.searchsorted(arc, reach)), len(arc) - 2)
    length = arc[j]
    if j < 2 or length < reach / 2:
        return z
    # The adjoining segment provides the grade at the far end of the curve.
    far_grade = (profile[j+1] - profile[j]) / max(arc[j+1] - arc[j], 1e-6)
    t = arc[:j] / length
    profile[:j] = ((1. - t)**2 * ((1. + 2. * t) * height + t * length * grade)
                   + t**2 * ((3. - 2. * t) * profile[j] + (t - 1.) * length * far_grade))
    return profile[::step].copy()


def close_stub(s, kinds, target):
    """Continue the tube to its deck where the DEM breaks cover at the final few metres."""
    if target is not None:
        end = target[0]
        step = 1 if end == 0 else -1
        near = kinds[::step]
        seen = np.flatnonzero(near)
        if len(seen):
            j = int(seen[0])
            if abs(s[::step][j] - s[end]) <= DAYLIGHT_M:
                near[:j] = near[j]

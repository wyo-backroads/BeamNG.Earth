"""Vertical profiles where the A40's Chamoise bores meet the Nantua viaduct."""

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
MATCH_M = 8.0
DAYLIGHT_M = 8.0
DECK_EASE_M = 100.0
TUNNEL_EASE_M = 320.0
GROUND_EASE_M = 205.0
GRADE_SAMPLE_M = 1.0
SHOULDER_BLEND_M = 2.0


def plan_tags(key):
    """Keep terrain plans around the corrected corridor separate from older plans."""
    import mapcells

    w, s, e, n = mapcells.CellKey(*key).bounds()
    if s <= 46.146 and n >= 46.122 and w <= 5.620 and e >= 5.570:
        return ("chamoise-portals-v1",)
    return ()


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


def near_west_mouths(lat, lon):
    return lat.min() < 46.130 and lat.max() > 46.124 and lon.min() < 5.580 and lon.max() > 5.575


def hold_west_cuts(frame, plans, east, north, z, lift):
    """Keep the open cut's planned running surface through the overlapping access road."""
    lat, lon = np.asarray(list(WEST_MOUTHS.values())).T
    mouths = np.column_stack(frame.geodetic_to_enu(lat, lon, 0.)[:2])
    for p in plans:
        if not p.open_tunnel or np.min(dnp.hypot(*(p.xy[[0, -1], None, :] - mouths).T)) > MATCH_M:
            continue
        reach = p.road_half + SHOULDER_BLEND_M
        west, south = p.xy.min(0) - reach
        east_edge, top = p.xy.max(0) + reach
        indices = np.flatnonzero((east >= west) & (east <= east_edge) & (north >= south) & (north <= top))
        xy = np.column_stack((east[indices], north[indices]))
        d = np.diff(p.xy, axis=0)
        along = np.sum((xy - p.xy[0]) * d[0], axis=1) >= 0.
        along &= np.sum((xy - p.xy[-1]) * d[-1], axis=1) <= 0.
        indices, xy = indices[along], xy[along]
        delta = xy[:, None] - p.xy[:-1]
        t = np.clip((delta * d).sum(2) / np.maximum((d*d).sum(1), 1e-12), 0., 1.)
        dist = dnp.hypot(*(delta - t[..., None]*d).transpose(2, 0, 1))
        nearest = dist.argmin(1)
        row = np.arange(len(nearest))
        frac = t[row, nearest]
        w = np.clip((reach - dist[row, nearest]) / SHOULDER_BLEND_M, 0., 1.)
        w *= w * (3. - 2. * w)
        target = p.z[nearest] + frac*(p.z[nearest+1] - p.z[nearest]) + lift
        z[indices] += w * (target - z[indices])


def station(frame, fid, xy, *, deck):
    """(end index, height, grade into the part) at a known viaduct mouth."""
    matched = _match(frame, PORTALS, fid, xy)
    if matched is None:
        return None
    end, (_lat, _lon, height, grade) = matched
    lat, lon, _ = frame.enu_to_geodetic(*xy[end, :2], 0.0)
    z = float(frame.geodetic_to_enu(lat, lon, height)[2])
    return end, z, grade if deck else -grade


def ground_station(frame, fid, xy, ground_fn):
    """The height and grade of the ground approach at a western mouth."""
    matched = _match(frame, WEST_MOUTHS, fid, xy)
    if matched is None:
        return None
    end, _ = matched
    p = xy[end, :2]
    d = p - xy[1 if end == 0 else -2, :2]
    length = float(dnp.hypot(*d))
    if length < 1e-6:
        return None
    z, before = np.asarray(ground_fn(np.stack((p, p + d * (GRADE_SAMPLE_M / length)))), np.float64)
    if not np.isfinite(z) or not np.isfinite(before):
        return None
    grade = float(np.clip((z - before) / GRADE_SAMPLE_M, -.15, .15))
    return end, float(z), grade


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

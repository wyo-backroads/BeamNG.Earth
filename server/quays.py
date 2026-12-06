"""Surveyed hard waterfronts where a terrain grid cannot draw a clean vertical bank."""

from functools import lru_cache

import numpy as np

import geodesy


# IGN BD TOPO v3, construction_lineaire (Quai), Licence Ouverte 2.0.
# Bayonne, Adour south bank, CONSLINE0000000025109842 and CONSLINE0000000025109839.
# The three heights measured on the bridge deck were omitted between the adjacent quay levels.
# https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetCapabilities
_BAYONNE = (
    (-1.48538089, 43.49812804, 2.9),
    (-1.48472229, 43.49790568, 3.1),
    (-1.48391428, 43.49762462, 3.1),
    (-1.48312961, 43.49735700, 2.7),
    (-1.48282312, 43.49725253, 2.8),
    (-1.48255436, 43.49715552, 3.1),
    (-1.48260134, 43.49709139, 3.1),
    (-1.48236415, 43.49701830, 3.1),
    (-1.48240246, 43.49696986, 3.1),
    (-1.48213137, 43.49687473, 3.0),
    (-1.48217207, 43.49682529, 2.9),
    (-1.48186890, 43.49673149, 2.9),
    (-1.48134959, 43.49656463, 2.9),
    (-1.48096447, 43.49645170, 2.9),
    (-1.48076535, 43.49639054, 2.9),
)

_FACE_M = 2.9  # Stand ahead of the backing terrain's 2 m lattice triangles.
_BACK_M = 1.4  # The hard coping ties into the level promenade behind the surveyed line.
_TOE_M = -1.45
_LAND_M = 6.0
_WATER_M = 8.0


@lru_cache(maxsize=1)
def _bank():
    frame = geodesy.EnuFrame(43.4971, -1.48266)
    lon, lat, height = np.asarray(_BAYONNE).T
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.0)
    xy = np.column_stack((x, y))
    delta = np.diff(xy, axis=0)
    length = np.hypot(*delta.T)
    direction = delta / length[:, None]
    # The surveyed line runs northwest to southeast, with the river on its left.
    water = np.column_stack((-direction[:, 1], direction[:, 0]))
    station = np.r_[0., np.cumsum(length)]
    return frame, xy, height, direction, length, water, station


def _smooth(r):
    t = np.clip(r, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def shape(lat, lon, heights):
    """Keep the near-bank apron level and put the raster backing behind the quay face."""
    lat, lon, z = np.broadcast_arrays(lat, lon, heights)
    near = ((lat > 43.49627) & (lat < 43.49824) & (lon > -1.48554) & (lon < -1.48060))
    if not near.any():
        return heights

    frame, xy, height, direction, length, water, station = _bank()
    x, y, _ = frame.geodetic_to_enu(lat[near], lon[near], 0.0)
    nearest = np.full(len(x), np.inf)
    inward, crest, along = (np.zeros(len(x)) for _ in range(3))
    # Process one segment at a time to keep memory bounded on terrain arrays.
    for i, start in enumerate(xy[:-1]):
        dx, dy = x - start[0], y - start[1]
        s = dx * direction[i, 0] + dy * direction[i, 1]
        n = -(dx * water[i, 0] + dy * water[i, 1])
        sample = np.clip(s, 0.0, length[i])
        dist = (s - sample) ** 2 + n ** 2
        better = dist < nearest
        nearest[better] = dist[better]
        inward[better] = np.copysign(np.sqrt(dist[better]), n[better])
        along[better] = station[i] + s[better]
        crest[better] = height[i] + (height[i + 1] - height[i]) * sample[better] / length[i]

    blend = (1.0 - _smooth((inward - 2.0) / (_LAND_M - 2.0)))
    blend *= 1.0 - _smooth((-inward - 4.0) / (_WATER_M - 4.0))
    blend *= _smooth(np.minimum(along, station[-1] - along) / 12.0)
    target = _TOE_M + (crest - _TOE_M) * _smooth((inward + 2.0) / 2.0)
    out = z.astype(np.float64, copy=True)
    out[near] += blend * (target - out[near])
    return out


def walls(frame, box):
    """Build continuous masonry in the road collision mesh, clipped to its usual tile box."""
    west, south, east, north = box
    cx, cy, _ = frame.geodetic_to_enu(43.4971, -1.48266, 0.0)
    if not (west - 260.0 < cx < east + 260.0 and south - 160.0 < cy < north + 160.0):
        return []

    import roads

    source, xy, height, _, _, water, station = _bank()
    normals = np.vstack((water[:1], (water[:-1] + water[1:]) / 2.0, water[-1:]))
    miter = normals / np.maximum(0.4, (normals * normals).sum(axis=1))[:, None]
    front = xy + _FACE_M * miter
    rear = xy - _BACK_M * miter
    lat, lon, _ = source.enu_to_geodetic(*front.T, 0.0)
    fx, fy, top = frame.geodetic_to_enu(lat, lon, height + 0.06)
    _, _, foot = frame.geodetic_to_enu(lat, lon, _TOE_M - 0.5)
    lat, lon, _ = source.enu_to_geodetic(*rear.T, 0.0)
    bx, by, _ = frame.geodetic_to_enu(lat, lon, height)
    profile = np.column_stack((fx, fy, top, foot, bx, by, station))
    rows = []
    for part in roads.clip_polyline(profile, *box):
        base = part[:, :2]
        across = base - part[:, 4:6]
        width = np.hypot(*across.T)
        rows.append(dict(base=base, top=part[:, 2], foot=part[:, 3], toward=across / width[:, None],
                         thick=width, uv_along=part[:, 6], paved_coping=True, parapet=True))
    return rows

"""Local SNCF protection records for existing French rail-road intersections."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import dnp


DATA = Path(__file__).with_name('data') / 'fr_sncf_crossings.json.gz'
PROTECTIONS = frozenset(('sal2', 'sal4', 'flash', 'ungated'))
GRID = 20
MATCH_M = 10.
NODE_MATCH_M = 18.
SAME_SITE_M = .8


@dataclass(frozen=True)
class Inventory:
    ident: int
    xy: np.ndarray
    protection: str


@dataclass(frozen=True)
class Site:
    first: np.ndarray
    last: np.ndarray
    direction: np.ndarray
    french: bool
    osm_node: bool


def _key(lon, lat):
    return math.floor(lon * GRID), math.floor(lat * GRID)


@lru_cache(maxsize=1)
def _load():
    try:
        data = DATA.read_bytes()
        doc = json.loads(gzip.decompress(data))
        if doc['format'] != 1:
            return None, {}
        indexed = defaultdict(list)
        for ident, lon, lat, protection in doc['crossings']:
            if (not isinstance(ident, int) or ident < 1 or protection not in PROTECTIONS
                    or not -180. <= lon <= 180. or not -90. <= lat <= 90.):
                continue
            indexed[_key(lon, lat)].append((ident, lon, lat, protection))
        return 'sncf-crossings:' + hashlib.sha256(data).hexdigest(), dict(indexed)
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return None, {}


def version():
    return _load()[0]


def nearby(frame, box):
    """Inventory points in the crossing planner's frame and search window."""
    index = _load()[1]
    if not index:
        return ()
    x0, y0, x1, y1 = box
    r = NODE_MATCH_M
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-r, x1+r, x0-r, x1+r]),
                                        np.array([y0-r, y0-r, y1+r, y1+r]), 0.)
    west, east, south, north = lon.min(), lon.max(), lat.min(), lat.max()
    xa, ya = _key(west, south)
    xb, yb = _key(east, north)
    rows = [row for x in range(xa, xb+1) for y in range(ya, yb+1) for row in index.get((x, y), ())
            if west <= row[1] <= east and south <= row[2] <= north]
    if not rows:
        return ()
    lla = np.array([(v[2], v[1]) for v in rows])
    e, n, _ = frame.geodetic_to_enu(lla[:, 0], lla[:, 1], 0.)
    return tuple(Inventory(row[0], xy, row[3]) for row, xy in zip(rows, np.c_[e, n]))


def _distance(point, site):
    arm = site.last-site.first
    t = min(1., max(0., float(dnp.dot(point-site.first, arm)) / max(float(dnp.dot(arm, arm)), 1e-9)))
    return float(dnp.norm(point-site.first-t*arm))


def _same_site(a, b):
    """Complementary pieces of a road split at the rails share one crossing."""
    return (abs(float(dnp.dot(a.direction, b.direction))) >= .97
            and dnp.norm(a.first+a.last-b.first-b.last) <= 2*SAME_SITE_M)


def match(points, sites):
    """Associate one local inventory record with one physical crossing at most."""
    found = defaultdict(list)
    for row in points:
        candidates = [(key, site, dist) for key, site in sites.items()
                      if (dist := _distance(row.xy, site)) <= NODE_MATCH_M]
        if not candidates or any(not _same_site(a, b) for i, (_, a, _) in enumerate(candidates)
                                 for _, b, _ in candidates[i+1:]):
            continue
        if not any(site.french and dist <= (NODE_MATCH_M if site.osm_node else MATCH_M)
                   for _, site, dist in candidates):
            continue
        for key, site, _ in candidates:
            if site.french:
                found[key].append(row)
    return {key: rows[0] for key, rows in found.items() if len(rows) == 1}

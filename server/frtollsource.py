"""Bundled French OSM toll-booth points for public motor vehicles."""
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import signshards


DATA = Path(__file__).with_name('data') / 'fr_toll_crossings.json.gz'
ROAD_CLASSES = frozenset(('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified',
                          'residential', 'living_street', 'service', 'unknown'))
PRIVATE = frozenset(('no', 'private', 'customers', 'permit', 'delivery'))


def public(tags):
    access = next((str(tags[k]).lower() for k in ('motorcar', 'motor_vehicle', 'vehicle', 'access') if tags.get(k)), '')
    return access not in PRIVATE and str(tags.get('toll', '')).lower() != 'no'


@lru_cache(maxsize=1)
def _load():
    try:
        data = DATA.read_bytes()
        coverage = json.loads(gzip.decompress(data))
        if coverage['format'] == 1:
            bins = defaultdict(list)
            for row in coverage['crossings']:
                _, lon, lat, _ = row
                bins[signshards.tile(lat, lon)].append(row)
            return hashlib.sha256(data).hexdigest()[:16], dict(bins)
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        pass
    return None, {}


def version():
    return _load()[0]


def nodes(frame, box):
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x0, x1, x1]), np.array([y0, y1, y0, y1]), 0.)
    west, east, south, north = min(lon), max(lon), min(lat), max(lat)
    xa, ya = signshards.tile(north, west)
    xb, yb = signshards.tile(south, east)
    bins = _load()[1]
    rows = [r for x in range(xa, xb+1) for y in range(ya, yb+1) for r in bins.get((x, y), ())
            if west <= r[1] <= east and south <= r[2] <= north]
    if not rows:
        return []
    east, north, _ = frame.geodetic_to_enu(np.array([r[2] for r in rows]), np.array([r[1] for r in rows]), 0.)
    return [(float(x), float(y), 'toll_booth', dict(info), str(ident))
            for x, y, (ident, _, _, info) in zip(east, north, rows) if x0 <= x <= x1 and y0 <= y <= y1]

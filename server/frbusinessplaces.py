"""Optional verified locality for French storefront POIs, from bundled IGN commune contours."""

from collections import OrderedDict
from functools import lru_cache
import json
import logging
from pathlib import Path
from threading import Lock

import numpy as np

import countrybounds
import dnp


log = logging.getLogger('earthd.frbusinessplaces')
ASSET = Path(__file__).with_name('data') / 'fr_business_communes'
GUARD_DEG = 125. / 110540.
_CACHE_LIMIT = 8192
_cache = OrderedDict()
_lock = Lock()


@lru_cache(maxsize=1)
def _dataset():
    try:
        with ASSET.with_suffix('.json').open(encoding='utf-8') as source:
            names = json.load(source)
        if not isinstance(names, dict):
            return None, {}
        return countrybounds.BandIndex(ASSET.with_suffix('.bin')), names
    except (OSError, ValueError) as exc:
        log.debug('French storefront communes unavailable: %s', exc)
        return None, {}


def _lookup(index, names, keys):
    ll = np.array(keys, np.float64)
    offsets = np.array([(lat, lon) for lat in (-1., 0., 1.) for lon in (-1., 0., 1.)])
    scale = np.c_[np.full(len(ll), GUARD_DEG), GUARD_DEG / np.maximum(.2, dnp.cos(np.radians(ll[:, 0])))]
    check = ll[:, None, :] + offsets * scale[:, None, :]
    codes = np.asarray(index.codes_at(check.reshape(-1, 2)), dtype=object).reshape(-1, len(offsets))
    return [names.get(code) if inside else None for code, inside in zip(codes[:, 4], np.all(codes == codes[:, 4:5], axis=1))]


def annotate(rows):
    """Attach the true commune only if a margin around the POI stays in the same area."""
    if not rows:
        return
    index, names = _dataset()
    if index is None:
        return
    points = [(row['lat'], row['lon']) for row in rows]
    found, missing = {}, []
    with _lock:
        for point in dict.fromkeys(points):
            key = (index, point)
            if key in _cache:
                found[point] = _cache[key]
                _cache.move_to_end(key)
            else:
                missing.append(point)
    if missing:
        try:
            new = dict(zip(missing, _lookup(index, names, missing)))
        except (OSError, ValueError) as exc:
            log.debug('French storefront commune lookup failed: %s', exc)
            new = {}
        with _lock:
            _cache.update(((index, point), value) for point, value in new.items())
            while len(_cache) > _CACHE_LIMIT:
                _cache.popitem(last=False)
        found.update(new)
    for row, point in zip(rows, points):
        if (name := found.get(point)):
            row['town'] = name

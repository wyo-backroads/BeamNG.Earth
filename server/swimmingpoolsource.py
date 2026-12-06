"""Read mapped outdoor swimming basins from the existing vector layers."""

from collections import defaultdict

import numpy as np

import areaprops
import mapgeom
from sportssource import source_parts


MAX_SPAN_M = 100.


def _outdoor(feats, i):
    tags = areaprops._tags(feats, i)
    if (areaprops._cls(feats, i) != 'swimming_pool' and tags.get('leisure') != 'swimming_pool'
            and tags.get('water') != 'swimming_pool'):
        return False
    if tags.get('location') in ('indoor', 'roof', 'rooftop', 'underwater', 'underground'):
        return False
    if any(tags.get(name) == 'yes' for name in ('indoor', 'covered', 'roof', 'abandoned', 'disused')):
        return False
    try:
        level = float(_value(feats, i, 'level', np.nan))
        return ((not np.isfinite(level) or abs(level) < .01)
                and abs(float(tags.get('layer', 0.))) < .01 and abs(float(tags.get('level', 0.))) < .01)
    except (TypeError, ValueError):
        return False


def indices(feats):
    """Polygon rows with an explicit outdoor pool classification or tag."""
    if feats is None or not len(feats):
        return ()
    memo = feats.__dict__.get('_swimming_pool_indices')
    if memo is None:
        classes = feats.attrs.get('class')
        tags = feats.attrs.get('tags')
        memo = tuple(i for i in np.flatnonzero(feats.kind == mapgeom.POLYGON)
                     if ((classes is not None and classes[i] == 'swimming_pool')
                         or (tags is not None and 'swimming_pool' in str(tags[i]))) and _outdoor(feats, i))
        feats.__dict__['_swimming_pool_indices'] = memo
    return memo


def _value(feats, i, key, default):
    column = feats.attrs.get(key)
    return default if column is None else column[i]


def parts(frame, box, layers):
    """Complete ENU pool rings shared by every road tile that their footprint touches."""
    groups = defaultdict(list)
    for feats in layers:
        for i in indices(feats):
            record = str(_value(feats, i, 'src_record', '')).partition('@')[0]
            key = str(feats.ids[i]) if record in ('', 'None', 'nan') else record
            groups[key].append((feats, i))

    low, high = np.asarray(box[:2]), np.asarray(box[2:])
    result = []
    for group in groups.values():
        feats, i = group[0]
        centre = np.array([_value(feats, i, key, np.nan) for key in ('cx', 'cy')], dtype=np.float64)
        if np.isfinite(centre).all():
            xy = np.asarray(frame.geodetic_to_enu(centre[1], centre[0], 0.))[:2]
            if np.any(xy < low - MAX_SPAN_M) or np.any(xy > high + MAX_SPAN_M):
                continue
        for poly in source_parts(group, centre):
            if not poly or any(len(ring) < 4 or not np.isfinite(ring).all() for ring in poly):
                continue
            rings = tuple(np.column_stack(mapgeom.enu_xy(None, frame, ring)) for ring in poly)
            bottom, top = rings[0].min(axis=0), rings[0].max(axis=0)
            if np.all(top >= low) and np.all(bottom <= high) and np.max(top - bottom) <= MAX_SPAN_M:
                result.append(rings)
    return tuple(result)

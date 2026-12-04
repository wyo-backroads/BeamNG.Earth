"""The locally mapped French department at a vehicle's spawn position."""
from functools import lru_cache

import countrybounds
import house_regions


BATCH_MAX = 24


@lru_cache(maxsize=1)
def overseas_index():
    return countrybounds.BandIndex(house_regions.DATA / 'fr_plate_overseas.bin')


def departments(coords):
    """An aligned department code or False per flat lat/lon pair. No map downloads."""
    if not isinstance(coords, list) or len(coords) % 2 or len(coords) > 2 * BATCH_MAX:
        return []
    result = [False] * (len(coords) // 2)
    mainland, overseas = [], []
    for n, (lat, lon) in enumerate(zip(coords[::2], coords[1::2])):
        if type(lat) not in (float, int) or type(lon) not in (float, int):
            continue
        if 41. < lat < 52. and -6. < lon < 11.:
            mainland.append((n, lat, lon))
        elif -23. < lat < 18. and (-63. < lon < -50. or 43. < lon < 57.):
            overseas.append((n, lat, lon))
    if mainland:
        for n, code in zip((p[0] for p in mainland), house_regions.departments([p[1:] for p in mainland])):
            result[n] = code or False
    if overseas:
        for n, code in zip((p[0] for p in overseas), overseas_index().codes_at([p[1:] for p in overseas])):
            result[n] = code or False
    return result

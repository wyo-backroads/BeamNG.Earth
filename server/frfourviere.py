"""Surveyed scenery corrections on Lyon's Fourvière hill."""

from dataclasses import dataclass
import json
import unicodedata

import numpy as np

import mapgeom


SITE = (45.7622766, 4.8226808)
MAIN_WAY = 'w29179429'
NAME = 'basilique notre dame de fourviere'
ENTRANCE_WAY = 'w125690785'
THEATRE = (45.75953, 4.82159)
# These two cadastral polygons in the archaeological park sit under tree
# canopy in IGN orthophotos. The correlated BD TOPO heights make them appear
# as 13.6 m and 7.3 m freestanding buildings. Match the surveyed map revisions
# so a future correction to either footprint can pass through normally.
THEATRE_FALSE_FOOTPRINTS = frozenset(('w125690879@2', 'w125690824@2'))
# Mapped tower centres and heights in order NW, SW, NE, SE. Use the surveyed
# footprint (~75 × 32 m) and the site grade to fit the sanctuary's silhouette.
TOWERS = (
    ('w167592991', 45.7624543411, 4.82210067464, 38.),
    ('w167592993', 45.7622125189, 4.82205870109, 38.),
    ('w167592998', 45.7623935070, 4.82283570435, 40.),
    ('w167593000', 45.7621519416, 4.82279789373, 40.),
)
TOWER_WAYS = frozenset(row[0] for row in TOWERS)


@dataclass(frozen=True)
class Plan:
    origin: tuple[float, float]
    west: tuple[float, float]
    north: tuple[float, float]
    towers: tuple[tuple[float, float, float], ...]

    @property
    def height(self):
        return max(tower[2] for tower in self.towers)


@dataclass(frozen=True)
class Placement:
    plan: Plan
    ring: np.ndarray
    centre: tuple[float, float]  # Anchor-frame centroid used by the normal building owner test.
    replaced: frozenset[tuple[int, int]]


def _name(value):
    text = unicodedata.normalize('NFKD', str(value)).encode('ascii', 'ignore').decode('ascii')
    return ' '.join(text.casefold().replace('-', ' ').split())


def _match(attrs, i, way):
    def column(key):
        return attrs[key][i] if key in attrs else ''

    if way == MAIN_WAY:
        return 3
    tags = column('tags')
    if tags:
        try:
            tags = json.loads(str(tags))
        except ValueError:
            tags = None
    if not isinstance(tags, dict):
        tags = {}
    if str(column('wikidata') or tags.get('wikidata', '')).upper() == 'Q1516':
        return 2
    name = _name(column('name') or tags.get('name', ''))
    if name == NAME or str(column('ref:mhs') or tags.get('ref:mhs', '')).upper() == 'PA00117783':
        return 1
    return 0


def theatre_exclusions(frame, bounds):
    if abs(frame.lat0 - THEATRE[0]) > 1. or abs(frame.lon0 - THEATRE[1]) > 2.:
        return ()
    x0, y0, x1, y1 = bounds
    x, y, _ = frame.geodetic_to_enu(*THEATRE, 0.)
    if x0 - 115. <= x <= x1 + 115. and y0 - 115. <= y <= y1 + 115.:
        return THEATRE_FALSE_FOOTPRINTS
    return ()


def _covered_entrance(layer, i, frame, tower_front, west, north, way):
    """Identify the lower entrance outline already represented by the custom stairs."""
    attrs = layer.attrs
    if 'has_parts' in attrs and attrs['has_parts'][i]:
        return False
    if way != ENTRANCE_WAY:
        height = attrs['height'][i] if 'height' in attrs else 0.
        if not 0. < height <= 3.5 or not _match(attrs, i, way):
            return False
    parts = layer.parts(i)
    if len(parts) != 1 or len(parts[0]) != 1 or len(parts[0][0]) < 4:
        return False
    xy = np.column_stack(mapgeom.enu_xy(layer, frame, np.asarray(parts[0][0], np.float64))) - tower_front
    along, across = xy @ west, xy @ north
    # The mapped doorway is 5.5–8.3 m in front of the west towers, between the two stair flights.
    return bool(np.ptp(along) <= 4.5 and np.ptp(across) <= 6.8
                and np.all((along >= 3.) & (along <= 12.) & (np.abs(across) <= 4.)))


def placement(frame, bounds, layers, skip):
    """Find the main building and replace the surveyed towers and entrance it already includes.

    Each neighbouring tile sees the same outline through its map-cell halo. Towers
    from a partial load stay generic until the intact basilica outline is available.
    """
    if abs(frame.lat0 - SITE[0]) > 1. or abs(frame.lon0 - SITE[1]) > 2.:
        return None
    x0, y0, x1, y1 = bounds
    sx, sy, _ = frame.geodetic_to_enu(*SITE, 0.)
    if not (x0 - 65. <= sx <= x1 + 65. and y0 - 65. <= sy <= y1 + 65.):
        return None

    import buildings

    _, lat, lon, height = zip(*TOWERS)
    tx, ty, _ = frame.geodetic_to_enu(lat, lon, 0.)
    stations = np.column_stack((tx, ty)) - (x0, y0)
    origin = stations.mean(axis=0)
    west = stations[:2].mean(axis=0) - stations[2:].mean(axis=0)
    west /= np.linalg.norm(west)
    north = np.array((west[1], -west[0]))
    tower_front = stations[:2].mean(axis=0) + (x0, y0)
    plan = Plan(tuple(origin), tuple(west), tuple(north),
                tuple((float(x), float(y), h) for (x, y), h in zip(stations, height)))
    replaced = set()
    best = None
    for layer in layers:
        if not isinstance(layer, mapgeom.Features) or not len(layer):
            continue
        cx, cy = layer.outer_centres(frame)
        attrs = layer.attrs
        source = attrs.get('src_record')
        for i in np.flatnonzero((abs(cx - sx) < 60.) & (abs(cy - sy) < 60.)):
            if layer.kind[i] != mapgeom.POLYGON or layer.ids[i] in skip:
                continue
            way = str(source[i]).partition('@')[0] if source is not None else ''
            row = id(layer), int(i)
            if way in TOWER_WAYS:
                replaced.add(row)
                continue
            if max(abs(cx[i] - sx), abs(cy[i] - sy)) > 16.:
                delta = np.array((cx[i], cy[i])) - tower_front
                if 3. <= delta @ west <= 12. and abs(delta @ north) <= 4. \
                        and _covered_entrance(layer, i, frame, tower_front, west, north, way):
                    replaced.add(row)
                continue
            rank = _match(attrs, i, way)
            if not rank:
                continue
            if 'is_underground' in attrs and attrs['is_underground'][i]:
                continue
            if 'level' in attrs and attrs['level'][i] < 0:
                continue
            parts = layer.parts(i)
            if len(parts) != 1 or len(parts[0]) != 1:
                continue
            e, n = mapgeom.enu_xy(layer, frame, np.asarray(parts[0][0], np.float64))
            ring = buildings.clean_ring(np.column_stack((e - x0, n - y0)))
            if ring is None or not 1200. <= abs(buildings._area2(ring)) * .5 <= 2600.:
                continue
            if not (64. <= np.ptp((ring - origin) @ west) <= 88.
                    and 24. <= np.ptp((ring - origin) @ north) <= 40.):
                continue
            replaced.add(row)
            if best is None or rank > best[0]:
                best = rank, ring, (float(cx[i]), float(cy[i]))
    if best is not None:
        return Placement(plan, best[1], best[2], frozenset(replaced))
    return None

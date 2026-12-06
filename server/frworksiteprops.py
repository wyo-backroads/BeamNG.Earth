"""Park small equipment and material stacks inside mapped French construction yards."""

from dataclasses import dataclass
import math

import numpy as np

import geotiles


VERSION = '1'
MAX_TILE = 8
MAX_SITE_M2 = 200_000.
MAX_NEAR = 48
MAX_FAR = 48
SITE_MARGIN = .65
ROAD_MARGIN = 1.25
MAX_GRADE = .26


@dataclass(frozen=True)
class Model:
    group: str
    bounds: tuple

    @property
    def height(self):
        return self.bounds[-1]

    @property
    def reach(self):
        x0, y0, _, x1, y1, _ = self.bounds
        return math.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1)))


EXCAVATOR = Model('fr_site_excavator', (-1.45, -.87, 0., 2.22, .87, 2.39))
PIPES = Model('fr_site_pipes', (-1.29, -.81, 0., 1.29, .81, 1.04))
CABIN = Model('fr_site_cabin', (-1.84, -1.31, 0., 1.84, 1.05, 2.48))
BARRIERS = Model('fr_site_barriers', (-1.25, -.67, 0., 1.25, .67, 1.03))
MODELS = (EXCAVATOR, PIPES, CABIN, BARRIERS)
COLLISION_BOXES = {model.group: (model.height, (model.bounds,)) for model in MODELS}
REACH = {model.group: model.reach for model in MODELS} | {
    'fr_rolloff_skip': 2.2, 'towercrane': 3.4, 'construction_chainlink': 1.45, 'container': 6.4,
}


def _models(area, key):
    import areaprops

    stock = (PIPES, BARRIERS) if areaprops._h01(key, 'material') < .5 else (BARRIERS, PIPES)
    if area < 68.:
        return stock[:1]
    if area < 130.:
        return stock
    if area < 360.:
        return (EXCAVATOR, *stock)
    return (EXCAVATOR, CABIN, *stock)


def _basis(yaw):
    angle = math.radians(yaw)
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, s), (-s, c)))


def _footprint(point, basis, model):
    x0, y0, _, x1, y1, _ = model.bounds
    return np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1))) @ basis + point


def _inside(point, footprint, basis, model, site):
    import areaprops
    import furniture

    pts, off = site
    if not areaprops._on_site(pts, off, footprint).all():
        return False
    # Check the whole rectangle against the boundary, including recesses and holes lying between its corners.
    x0, y0, _, x1, y1, _ = model.bounds
    low, high = np.array((x0, y0)), np.array((x1, y1))
    for i, j in zip(off[:-1], off[1:]):
        a = (pts[i:j] - point) @ basis.T
        b = np.roll(a, -1, axis=0)
        if (furniture._box_distance2(a, b, low, high) < SITE_MARGIN**2).any():
            return False
    return True


def _active(tags):
    return tags.get('construction') != 'no' and not any(tags.get(key) == 'yes' for key in ('abandoned', 'disused', 'ruins'))


def _candidates(pts, off, box):
    import areaprops

    # The native grid is aligned to the site, with spare centres for our independent per-model footprint fits.
    segments = np.zeros((0, 5), dtype=float)
    empty = (np.zeros((0, 2), dtype=float), np.zeros(1, dtype=np.int64))
    stations = areaprops._grid(pts, off, math.nan, (.60, .60), (2.65, 2.65), (0, 0), (0., 0.), SITE_MARGIN,
                               segments, empty, 0., box)
    if not len(stations):
        return stations
    center = .5 * (pts.min(0) + pts.max(0))
    distance = np.sum((stations[:, :2] - center)**2, axis=1)
    order = np.lexsort((stations[:, 4], stations[:, 3], np.round(distance, 4)))
    if len(order) > MAX_NEAR + MAX_FAR:
        # Occupied courtyards can have a usable apron well away from their centre.
        far = np.linspace(MAX_NEAR, len(order)-1, MAX_FAR, dtype=int)
        order = np.concatenate((order[:MAX_NEAR], order[far]))
    return stations[order]


def rows(frame, box, elev, sites, *, surface, obstacles, occupied=(), clearance=None, countries_at=None):
    """Fit stable, grounded model footprints wholly inside construction areas in France.

    ``sites`` contains decoded areaprops construction polygons. ``surface`` describes roads, parking, rail, drives and
    walking surfaces. ``obstacles`` protects surrounding buildings and the other mapped physical obstructions.
    """
    import areaprops

    if not sites or surface is None or obstacles is None:
        return []
    if countries_at is None:
        import countrybounds

        countries_at = countrybounds.bundled().codes_at
    used = np.asarray([(row[1], row[2], REACH.get(row[0], .8)) for row in occupied if len(row) >= 3],
                      dtype=float).reshape(-1, 3)
    result, done = [], set()
    for key, pts, off, bounds, tags in sorted(sites, key=lambda site: (str(site[0]), *site[3])):
        stamp = str(key), *np.round(bounds, 2)
        if stamp in done or not _active(tags) or not areaprops._meets(box, bounds):
            continue
        done.add(stamp)
        area = areaprops._area(pts, off)
        if not 28. <= area <= MAX_SITE_M2:
            continue
        stations = _candidates(pts, off, box)
        if not len(stations):
            continue
        site = pts, off
        for model in _models(area, key):
            if len(result) >= MAX_TILE:
                return result
            for x, y, yaw, *_ in stations:
                if not geotiles.box_owns(box, x, y):
                    continue
                point = np.array((x, y))
                delta = used[:, :2] - point
                if ((delta**2).sum(1) < (used[:, 2] + model.reach + .40)**2).any():
                    continue
                yaw = round(float(yaw), 1) % 360.
                basis = _basis(yaw)
                footprint = _footprint(point, basis, model)
                if (not _inside(point, footprint, basis, model, site) or
                        not surface.clear_polygon(footprint, ROAD_MARGIN) or not obstacles.clear_polygon(footprint, .55)):
                    continue
                probes = np.vstack((footprint, .5*(footprint + np.roll(footprint, 1, axis=0)), point))
                lat, lon, _ = frame.enu_to_geodetic(*probes.T, np.zeros(len(probes)))
                if any(code != 'FR' for code in countries_at(np.column_stack((lat, lon)))):
                    continue
                heights = areaprops._z(frame, elev, *probes.T)
                if not np.isfinite(heights).all() or np.ptp(heights) > MAX_GRADE:
                    continue
                row = [model.group, round(float(x), 2), round(float(y), 2), round(float(np.min(heights)), 2), yaw,
                       1., model.height, .15]
                if clearance is not None and not clearance.clear(row):
                    continue
                used = np.vstack((used, (x, y, model.reach)))
                result.append(row)
                break
    return result

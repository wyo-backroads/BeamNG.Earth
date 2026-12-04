"""Small equipment groups on mapped French farmyards and beside farm buildings."""

from dataclasses import dataclass
import math

import numpy as np

import dnp
import geotiles
import mapgeom
import signplacement


SIGNATURE = 'fr-farm-props-v2'
MAX_ROWS = 8
MAX_SITES = 10
BARNS = ('barn', 'farm_auxiliary', 'stable', 'cowshed')
FIELDS = ('farmland', 'meadow', 'pasture', 'cropland')
FIELD_CONTEXT_M = 38.
BARN_GROUP_M = 25.
BARN_REACH_M = 36.
FARM_REACH_M = 48.
CONTEXT_M = BARN_GROUP_M + FARM_REACH_M
EXTRA_GROUND_TRIES = 6
EXCLUDED_LAND = ('orchard', 'vineyard', 'plant_nursery', 'greenhouse_horticulture', 'forest', 'wood',
                 'cemetery', 'pitch', 'playground', 'parking')
BARRIERS = ('fence', 'wall', 'hedge', 'retaining_wall', 'guard_rail', 'jersey_barrier', 'city_wall')
ACCESS_ROADS = ('service', 'track', 'unclassified', 'residential')


@dataclass(frozen=True)
class Model:
    group: str
    half_x: float
    half_y: float
    height: float

    @property
    def radius(self):
        return float(np.sqrt(self.half_x * self.half_x + self.half_y * self.half_y))


TRACTOR = Model('fr_farm_tractor', .98, 1.76, 2.14)
TRAILER = Model('fr_farm_hay_trailer', 1.10, 2.30, 2.10)
BALES = Model('fr_farm_square_bales', 1.15, 1.05, 1.65)
WOOD = Model('fr_farm_covered_firewood', 1.18, .67, 1.53)
CHURNS = Model('fr_farm_milk_churns', .62, .31, .70)
MODELS = (TRACTOR, TRAILER, BALES, WOOD, CHURNS)


@dataclass(frozen=True)
class Site:
    key: str
    kind: str
    rings: tuple
    centre: np.ndarray
    anchor: np.ndarray
    axis: np.ndarray
    length: float
    width: float


def _select(frame, feats, rows, box, select):
    if rows is not None:
        select = np.intersect1d(select, rows, assume_unique=True)
    if not len(select):
        return select
    bounds = feats.boxes(frame)[select]
    return select[np.all(bounds[:, :2] <= box[2:], axis=1) & np.all(bounds[:, 2:] >= box[:2], axis=1)]


def _polygons(frame, feats, i):
    for part in feats.parts(int(i)):
        raw = mapgeom.enu_rings(feats, frame, part)
        if not raw or (outer := signplacement.ring_of(raw[0])) is None:
            continue
        yield (outer, *(r for pp in raw[1:] if (r := signplacement.ring_of(pp)) is not None))


def _active(tags):
    return (not any(tags.get(k) in ('yes', 'ruins') for k in ('abandoned', 'disused', 'ruins', 'demolished', 'construction'))
            and not any(k.startswith(('abandoned:', 'disused:', 'demolished:', 'razed:')) for k in tags)
            and tags.get('building') not in ('ruins', 'construction')
            and tags.get('location') != 'underground')


def _building_uses(feats, classes):
    subtype = feats.attrs.get('subtype')
    if subtype is None:
        return classes
    # Overture can provide an agricultural subtype without a more specific
    # class. A mapped farmhouse, greenhouse or other explicit class still wins.
    return np.where((classes == '') & (subtype == 'agricultural'), 'agricultural', classes)


def _sites(frame, layers, box, *, yards):
    import buildings
    import worldprops as wp

    kinds = ('farmyard',) if yards else (*BARNS, 'agricultural')
    name = 'fr_farm_yards' if yards else 'fr_farm_barns'
    result = {}
    for feats, rows in layers:
        classes = wp._cls(feats)
        if classes is None:
            if yards or 'subtype' not in feats.attrs:
                continue
            classes = np.full(len(feats), '')
        if not yards:
            classes = wp._memo(feats, 'fr_farm_building_uses', None, lambda: _building_uses(feats, classes))
        candidates = wp._memo(feats, name, None, lambda: np.flatnonzero(np.isin(classes, kinds)
                                                                        & (feats.kind == mapgeom.POLYGON)))
        underground = feats.attrs.get('is_underground')
        for i in _select(frame, feats, rows, box, candidates):
            tags = wp._tags_of(feats, int(i))
            if not _active(tags) or (underground is not None and underground[i] == 1):
                continue
            rings = max(_polygons(frame, feats, i), default=None, key=lambda p: wp._area(p[0]))
            if rings is None:
                continue
            area = wp._area(rings[0])
            minimum = 155. if yards else 55. if classes[i] == 'agricultural' else 30.
            if not minimum <= area <= (38000. if yards else 3500.):
                continue
            centre, axis, length, width = buildings.oriented_box(rings[0])
            if width < (4.2 if yards else 1.6):
                continue
            anchor = _source_anchor(frame, feats, i, centre)
            if anchor is None:
                continue
            key = str(feats.ids[i])
            kind = 'cowshed' if tags.get('building') == 'cowshed' else str(classes[i])
            distance = float(dnp.norm(centre - anchor))
            if key not in result or distance < result[key][0]:
                result[key] = distance, Site(key, kind, rings, centre, anchor, axis, length, width)
    return [site for _, site in result.values()]


def _source_anchor(frame, feats, i, centre):
    # Overture repeats the original centroid on every clipped polygon piece.
    # Using that centroid keeps a farm at the edge of two mapcells single-owned.
    cx, cy = feats.attrs.get('cx'), feats.attrs.get('cy')
    if cx is not None and cy is not None:
        lon, lat = float(cx[i]), float(cy[i])
        if math.isfinite(lon) and math.isfinite(lat):
            return np.asarray(frame.geodetic_to_enu(lat, lon, 0.)[:2])
    return None if feats.clipped is not None and feats.clipped[i] else centre


def _contains(site, p, pad=0.):
    outer, *holes = site.rings
    return (signplacement.inside(p, outer) and signplacement.distance(p, outer) >= pad
            and not any(signplacement.inside(p, h) or signplacement.distance(p, h) < pad for h in holes))


def _obstructions(frame, box, blds, land, water, infra):
    import worldprops as wp

    rings, fields, residential = [], [], []
    for layers, out, kinds in ((blds, rings, None), (water, rings, None), (land, fields, FIELDS),
                               (land, residential, ('residential',)), (land, rings, EXCLUDED_LAND),
                               (infra, rings, BARRIERS)):
        for feats, rows in layers:
            candidates = np.flatnonzero(feats.kind == mapgeom.POLYGON)
            if kinds is not None:
                classes = wp._cls(feats)
                if classes is None:
                    continue
                candidates = candidates[np.isin(classes[candidates], kinds)]
            for i in _select(frame, feats, rows, box, candidates):
                # The clearance contexts normalize their rings once when built.
                for part in feats.parts(int(i)):
                    out.extend(mapgeom.enu_rings(feats, frame, part[:1]))
    barriers = []
    for feats, rows in infra:
        classes = wp._cls(feats)
        if classes is None:
            continue
        candidates = np.flatnonzero((feats.kind == mapgeom.LINE) & np.isin(classes, BARRIERS))
        for i in _select(frame, feats, rows, box, candidates):
            for part in feats.parts(int(i)):
                barriers.extend((.45, p) for p in mapgeom.enu_rings(feats, frame, part))
    return signplacement.pavement(barriers, rings), signplacement.Context(fields), signplacement.Context(residential)


def _carriageways(frame, box, layers):
    import roads
    import signroads

    access, strips = [], []
    for feats, rows in layers:
        candidates = _select(frame, feats, rows, box, np.flatnonzero(feats.kind == mapgeom.LINE))
        if not len(candidates):
            continue
        specs = signroads.cell_specs(feats)
        placement = roads.placement_context([feats])
        for i in candidates:
            spec = specs[i]
            # Keep clear of paths, verge/kerbs and the wider per-section road rules too.
            mapped = roads.mapped_osm_width(feats, i, 1., 90.)
            width = max(spec.width if spec is not None else 2.0, mapped or 0.)
            for part in feats.parts(int(i)):
                for raw in part:
                    if len(raw) < 2:
                        continue
                    if spec is not None:
                        raw = placement.ring(frame, feats, i, raw, spec)
                    e, n = mapgeom.enu_xy(feats, frame, raw)
                    line = np.column_stack((e, n))
                    strips.append((width / 2 + 1.5, line))
                    if spec is not None and spec.cls in ACCESS_ROADS:
                        access.append(line)
    return signplacement.pavement(strips), access


def _yard_candidates(site, barns, flip):
    axis = site.axis * flip
    across = np.array([-axis[1], axis[0]])
    extent = min(site.length, 30.)
    # First try along an actual barn flank, then along the yard's own edges.
    for barn in barns:
        yield from _barn_candidates(barn, flip)
    for depth in (min(site.width - 3.6, 28.), min(max(site.width - 7.3, 0.), 21.)):
        for side in (1., -1.) if depth > 0. else (1.,):
            for offset in (0., -.22, .22, -.44, .44, -.66, .66, -.85, .85):
                yield site.centre + across * depth * side + axis * extent * offset, axis


def _barn_candidates(site, flip, *, machinery=False):
    axis = site.axis * flip
    across = np.array([-axis[1], axis[0]])
    # Do not line the short gable ends, where doors and service ways often enter.
    for setback in ((3.15, 5.2, 7.2, 10.) if machinery else (3.15, 5.2, 7.2)):
        for side in (1., -1.):
            for offset in (0., -.38, .38, -.76, .76):
                yield site.centre + across * (site.width + setback) * side + axis * min(site.length, 18.) * offset, axis


def _barn_groups(barns, yards, fields, access):
    from worldprops import _road_delta

    candidates = []
    for site in barns:
        if any(_contains(yard, site.centre) for yard in yards):
            continue
        farming = not fields.clear(site.anchor, FIELD_CONTEXT_M)
        if site.kind == 'agricultural' and not farming:
            continue
        reach = FARM_REACH_M if farming else BARN_REACH_M
        if _road_delta(site.centre, access, reach) is not None:
            candidates.append((site, farming))
    # Use the same nearby source anchors on both sides of a tile edge.
    # Prefer a known dairy yard, then a specific barn over a broad subtype.
    candidates.sort(key=lambda item: (item[0].kind != 'cowshed', item[0].kind == 'agricultural', item[0].key))
    groups = {}
    for i, (site, farming) in enumerate(candidates):
        if not any(dnp.norm(site.anchor - other.anchor) < BARN_GROUP_M for other, _ in candidates[:i]):
            groups[site.key] = farming
    return groups


def _ground(frame, elev, point, front, model, countries):
    right = np.array([front[1], -front[0]])
    feet = np.array([point + x * model.half_x * right + y * model.half_y * front
                     for x in (-1, 0, 1) for y in (-1, 0, 1)])
    lat, lon, _ = frame.enu_to_geodetic(*feet.T, 0.)
    if any(code != 'FR' for code in countries.codes_at(np.column_stack((lat, lon)))):
        return None
    ground = np.asarray(elev(lat, lon), np.float64)
    _, _, z = frame.geodetic_to_enu(lat, lon, ground)
    if not np.isfinite(z).all() or np.ptp(z) > (.15 if model is CHURNS else .23):
        return None
    return float(np.min(z)) - .025


def tile_rows(frame, box, land, blds, layers, elev, existing):
    """Each bounded arrangement is emitted by its source tile. Only inspect extra cells at proven farm sites."""
    import countrybounds
    import franceroads
    import furniture
    import worldprops as wp

    if not franceroads.ON or not wp.french_water_scene(frame, box):
        return []
    candidates = (*_sites(frame, land, box, yards=True), *_sites(frame, blds, box, yards=False))
    own = [site for site in candidates if geotiles.box_owns(box, *site.anchor)]
    if not own:
        return []
    centres = np.array([site.anchor for site in own])
    lat, lon, _ = frame.enu_to_geodetic(*centres.T, 0.)
    countries = countrybounds.bundled()
    own = [site for site, code in zip(own, countries.codes_at(np.column_stack((lat, lon)))) if code == 'FR']
    if not own:
        return []

    x0, y0, x1, y1 = box
    near = (x0 - CONTEXT_M, y0 - CONTEXT_M, x1 + CONTEXT_M, y1 + CONTEXT_M)
    land, blds = layers('land_use'), layers('buildings')
    yards_all = _sites(frame, land, near, yards=True)
    barns_all = _sites(frame, blds, near, yards=False)
    own_keys = {s.key for s in own}
    own = [s for s in (*yards_all, *barns_all) if s.key in own_keys and geotiles.box_owns(box, *s.anchor)]
    obstacles, fields, residential = _obstructions(frame, near, blds, land, layers('water'), layers('infrastructure'))
    road, access = _carriageways(frame, near, layers('roads'))
    groups = _barn_groups(barns_all, yards_all, fields, access) if any(s.kind != 'farmyard' for s in own) else {}
    # The stock container is at most 12.2 m long. Other existing scenery uses a smaller local exclusion.
    used = [(np.array([row['x'], row['y']]), 6.6 if row['group'] == 'container' else 1.7)
            for row in existing]
    result = []

    sites = sorted((s for s in own if s.kind == 'farmyard' or s.key in groups),
                   key=lambda s: (s.kind != 'farmyard', s.key))
    for site in sites[:MAX_SITES]:
        yard = site.kind == 'farmyard'
        flip = -1. if wp._hash(site.key, 'heading') < .5 else 1.
        extra = ()
        if yard:
            buildings = sorted((b for b in barns_all if dnp.norm(b.centre - site.centre) <= 35.
                                and _contains(site, b.centre)), key=lambda b: (dnp.norm(b.centre - site.centre), b.key))[:4]
            models = (TRACTOR, TRAILER, BALES)
            if any(b.kind == 'cowshed' for b in buildings):
                models += (CHURNS,)
            elif (buildings or site.length >= 11. and site.width >= 6.) and wp._hash(site.key, 'wood') < .8:
                extra = (WOOD,)
            positions = tuple(_yard_candidates(site, buildings, flip))
        else:
            machinery = groups[site.key] and site.kind != 'stable'
            models = (BALES, CHURNS if site.kind == 'cowshed' else WOOD)
            if machinery:
                extra = (TRACTOR, TRAILER)
            positions = tuple(_barn_candidates(site, flip, machinery=machinery))

        local = []
        for model in (*models, *extra):
            pad = model.radius + .35
            ground_tries = 0
            for point, front in positions:
                x, y = point
                if not geotiles.box_owns(box, x, y):
                    continue
                if model in extra and not any(dnp.norm(point - q) < 15. for q in local):
                    continue
                if yard and not _contains(site, point, pad):
                    continue
                if (not road.clear(point, pad) or not obstacles.clear(point, pad)
                        or any(dnp.norm(point - q) < pad + r + .55 for q, r in used)):
                    continue
                if not fields.clear(point, pad) or (not yard and not residential.clear(point, pad)):
                    continue
                # Neighboring tile's containers also keep their own source positions.
                edge = pad + 6.6
                if not np.all(geotiles.box_owns(box, x + np.array([-edge, edge, -edge, edge]),
                                               y + np.array([-edge, -edge, edge, edge]))):
                    continue
                z = _ground(frame, elev, point, front, model, countries)
                if z is None:
                    ground_tries += 1
                    if model in extra and ground_tries >= EXTRA_GROUND_TRIES:
                        break
                    continue
                yaw = furniture._yaw(float(front[1]), -float(front[0]))
                result.append([model.group, round(float(x), 2), round(float(y), 2), round(z, 2),
                               round(yaw, 1) % 360., 1., model.height, .15])
                used.append((point, pad))
                local.append(point)
                if len(result) == MAX_ROWS:
                    return result
                break
    return result

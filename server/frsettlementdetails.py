"""Place occasional decorative furniture in gaps along developed French streets."""

import math

import numpy as np

import europewalks
import frposters
import geotiles
import mapgeom
import parking as parkingmod
import revisit
import sidewalks
import signplacement
import streetfront
from frlocaldirections import barrier_context
from frurbanfurniture import _crossing_rings


# Half width, half depth and height of the actual models.
NOTICE = ('fr_community_notice', .68, .24, 1.95)
PLANTER = ('fr_stone_planter', .50, .27, .61)
CACHE_VERSION = 'fr-settlement-details-1'
CLASSES = ('primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'living_street')
LOCAL_STREETS = {'residential', 'unclassified', 'living_street'}
WALKWAY_M = 1.45
STREET_GAP_M = 45.
STREET_REACH_M = 19.
PROP_GAP_M = 72.
HALO_M = 18.
TILE_LIMIT = 2
MAPPED_DETAILS = {'bench', 'post_box', 'bicycle_parking', 'recycling', 'waste_basket', 'traffic_sign', 'parking_meter',
                  'charging_station', 'bus_stop', 'shelter', 'fountain', 'drinking_water', 'information', 'advertising',
                  'artwork', 'memorial', 'clock'}
MAPPED_CLEARANCE = MAPPED_DETAILS | {'bollard', 'gate', 'lift_gate', 'swing_gate', 'cycle_barrier', 'crossing',
                                    'street_lamp', 'fire_hydrant'}
DETAIL_GROUPS = {'bench', 'bin', 'bikestand', 'recyclebin', 'postbox_eu', 'bus_stop', 'stop', 'giveway',
                 'fr_park_bench', 'fr_postbox', 'fr_signpost', 'fr_parking_meter', 'fr_bottle_bank', NOTICE[0], PLANTER[0]}
DETAIL_PREFIXES = ('fr_cafe_', 'fr_poster_', 'fr_fountain', 'fr_shop_', 'fr_play_', 'fr_bench', 'fr_bakery_',
                   'fr_parking_sign', 'speed_', 'shelter_', 'parking_meter', 'evcharger', 'eu_stop_')


def _points(frame, box, layers):
    x0, y0, x1, y1 = box
    for layer in layers:
        if layer is None or 'class' not in layer.attrs:
            continue
        bounds = layer.boxes(frame)
        near = ((bounds[:, 2] >= x0 - STREET_GAP_M) & (bounds[:, 0] <= x1 + STREET_GAP_M) &
                (bounds[:, 3] >= y0 - STREET_GAP_M) & (bounds[:, 1] <= y1 + STREET_GAP_M))
        classes = layer.attrs['class']
        for i in np.flatnonzero(near & (layer.kind == mapgeom.POINT) & np.isin(classes, list(MAPPED_CLEARANCE))):
            for part in layer.parts(int(i)):
                if part and len(part[0]):
                    x, y = mapgeom.enu_xy(layer, frame, part[0][:1])
                    yield (float(x[0]), float(y[0])), classes[i]


def _gap(point, axis, details):
    delta = details - point
    return not np.any((np.abs(delta @ axis) <= STREET_GAP_M) &
                      (np.abs(delta @ np.array([-axis[1], axis[0]])) <= STREET_REACH_M))


def _settled(spec):
    return spec.urban or getattr(spec.street, 'village', False)


def _can_have_verge(spec):
    return getattr(spec.street, 'village', False) or (not spec.urban and
        (spec.cls in LOCAL_STREETS or (spec.kmh is not None and spec.kmh <= 50)))


def _road_family(fid):
    # Parallel parts of a divided street can share the same station on both sides of a tile seam.
    return fid.split('~', 1)[0]


def _verges(road, axis, half, index):
    normal = np.array([-axis[1], axis[0]])
    _, width, depth, _ = PLANTER
    for side in (1, -1) if index % 2 else (-1, 1):
        outward, along = side * normal, side * axis
        point = road + (half + 2.8) * outward
        near, far = point - depth*outward, point + depth*outward
        corners = np.array([near-width*along, near+width*along, far+width*along, far-width*along])
        approach = corners.copy()
        approach[:2] = road + (half + .70)*outward + np.array([-along, along]) * width
        yield point, along, corners, approach, 0.


def _height(ground, point, footprint, passage, lift):
    # Check the model footing and the public approach for drops and embankments.
    samples = np.vstack((point, footprint, passage[:2], passage[:2].mean(axis=0)))
    z = np.asarray(ground(samples), float)
    if not np.isfinite(z).all() or np.ptp(z[:5]) > .19 or np.ptp(z) > .32:
        return None
    return float(z[:5].min() + lift)


def rows(frame, box, roads, walks, ground, pavement, obstacles, props, *, development, mapped, signs=(),
         crossings=(), guardrails=(), parking=()):
    """Fill clear gaps on rendered walks or verified village verges, using decorative models only."""
    eligible = [(str(fid), spec, np.asarray(line, float)[:, :2]) for fid, spec, line, _ in roads
                if (spec.cls in CLASSES and spec.kind in ('paved', 'cobble') and not spec.link and not spec.mountain
                    and (_settled(spec) or (development is not None and _can_have_verge(spec)))
                    and (spec.kmh is None or 0 < spec.kmh <= 60) and len(line) >= 2)]
    stations = [(fid, spec, road, axis, index) for fid, spec, line in eligible
                for road, axis, index in frposters._stations(frame, fid, line, box, 95. if spec.urban else 118., HALO_M)]
    if not stations or obstacles is None:
        return []
    signs = tuple(signs)
    details = [row[1:3] for row in props if isinstance(row[0], str) and
               (row[0] in DETAIL_GROUPS or row[0].startswith(DETAIL_PREFIXES))]
    drawn_details = np.asarray([*details, *signs], float).reshape(-1, 2)
    stations = [item for item in stations if _gap(item[2], item[3], drawn_details)]
    if not stations:
        return []
    with revisit.scope() as mapping:
        layers = mapped() if callable(mapped) else mapped
        if layers is not None:
            layers = tuple(layers)
    if not mapping.kept_until()[0]:
        return []
    if layers is None:
        return []
    anchors = list(_points(frame, box, layers))
    mapped_details = np.asarray([pt for pt, kind in anchors if kind in MAPPED_DETAILS], float).reshape(-1, 2)
    stations = [item for item in stations if _gap(item[2], item[3], mapped_details)]
    if not stations:
        return []
    mapped_points = [pt for pt, _ in anchors]
    blocked_points = np.asarray([*[row[1:3] for row in props], *signs, *mapped_points], float).reshape(-1, 2)
    rails = barrier_context(guardrails)
    walk_runs = list(frposters._slabs(walks))
    walk_outline = signplacement.Context(
        np.vstack((curb, back[::-1])) for walk in walks if 'corner' in walk or len(walk.get('pts', ())) >= 2
        for curb, back in [sidewalks._slab_edges(walk)])
    barrier_box = (box[0]-HALO_M, box[1]-HALO_M, box[2]+HALO_M, box[3]+HALO_M)
    frontage = signplacement.pavement([(0.22, line) for line in streetfront.barrier_lines(frame, layers, barrier_box)],
                                      _crossing_rings(crossings))
    default_radius = math.hypot(parkingmod.SPOT_W_M, parkingmod.SPOT_LEN_M)/2.
    bays = np.asarray([(*bay[:2], math.hypot(*bay[5:7])/2. if len(bay) >= 7 else default_radius)
                       for bay in parking], float).reshape(-1, 3)

    result, chosen = [], []
    used_stations = set()
    for fid, spec, road, axis, index in sorted(stations, key=lambda row: (CLASSES.index(row[1].cls), row[0], row[4])):
        family_station = (_road_family(fid), index)
        if family_station in used_stations or any(math.hypot(*(road - point)) < PROP_GAP_M for point in chosen):
            continue
        half = spec.width / 2.
        assets = (NOTICE, PLANTER) if index % 3 == 0 else (PLANTER, NOTICE)
        options = []
        if _settled(spec):
            for asset in assets:
                sites = sorted(frposters._sites(road, axis, half, walk_runs, half_width=asset[1],
                                               half_depth=asset[2], walkway=WALKWAY_M), key=lambda site: tuple(site[0]))
                options.extend((asset, site, False) for site in sites[::1 if index % 2 else -1])
        if development is not None and _can_have_verge(spec):
            options.extend((PLANTER, site, True) for site in _verges(road, axis, half, index))
        for (group, _, _, height), (point, tangent, footprint, passage, lift), verge in options:
            if (np.any(np.linalg.norm(blocked_points - point, axis=1) < 2.4) or
                    np.any(np.linalg.norm(bays[:, :2] - point, axis=1) < bays[:, 2] + 1.) or
                    not all(ctx.clear_polygon(passage, .15) for ctx in (pavement, obstacles, rails, frontage))):
                continue
            if verge:
                # This option needs an open, settled frontage with no footway or boundary in its approach.
                if not walk_outline.clear_polygon(passage, .25):
                    continue
                sample = development.sample(road, np.array([-tangent[1], tangent[0]]), half)
                if (sample is None or sample.frontage < .43 or sample.tier < 1 or
                        (not spec.urban and spec.kmh is None and sample.residential < .18)):
                    continue
            z = _height(ground, point, footprint, passage, lift)
            if z is None:
                continue
            lat, lon, _ = frame.enu_to_geodetic(*point, 0.)
            if europewalks.country_for(float(lon), float(lat)) != 'FR':
                continue
            used_stations.add(family_station)
            chosen.append(point)
            if not geotiles.box_owns(box, *point):
                break
            yaw = math.degrees(math.atan2(tangent[1], tangent[0])) % 360.
            result.append([group, *np.round(point, 2).tolist(), round(z, 2), round(yaw, 1) % 360., 1., height, .16])
            break
        if len(result) >= TILE_LIMIT:
            break
    return result

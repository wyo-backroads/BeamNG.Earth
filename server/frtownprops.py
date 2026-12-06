"""Small French models on mapped furniture, terrace, plaza, shop and waste sites."""

import hashlib
from itertools import chain
import math

import numpy as np

import dmath
import dnp
import geotiles


SIGNATURE = 'fr-town-props-8'
MODELS = {
    'recyclebin': ('fr_bottle_bank', 1.72, 1.28, (.90, .82)),
    'bikestand': ('fr_cycle_rack', 1.18, .92, (1.04, .45)),
}
CAFE = ('fr_cafe_set', 2.48, 2.62, (1.16, 1.16))
CAFE_KINDS = ('cafe', 'coffee_shop', 'tea_room')
OUTDOOR_VENUE_KINDS = (*CAFE_KINDS, 'restaurant', 'pub')
NEAR_M = 10.
MAX_SHIFT_M = 7.
PLAZA_EDGE_M = 2.35
MAX_INFERRED = 6
MAX_CAFE_SETS = 12
MAX_TERRACE_SETS = 3
MAX_CAFE_TRIALS = 64
CAFE_SPACING_M = 3.6
MAX_TOWN_PROPS = 12
MAX_HOME_BINS = 4
MAX_HOME_TRIALS = 20
MAX_MAPPED_TRIALS = 32
HOME_BIN_GAP_M = 24.
HOME_CLASSES = ('house', 'detached', 'semidetached_house', 'terrace', 'residential', 'apartments')
HOME_STREETS = ('residential', 'living_street')
SERVICE_STREETS = (*HOME_STREETS, 'service', 'unclassified', 'tertiary')
FRONTAGE_REACH_M = 10.
SHOP_MODELS = {
    'bakery': ('fr_baguette_display', 1.22, (.41, .32)),
    'produce': ('fr_produce_crates', .80, (.54, .33)),
    'florist': ('fr_flower_buckets', 1.13, (.54, .33)),
}
SHOP_KINDS = {'bakery': 'bakery', 'boulangerie': 'bakery', 'greengrocer': 'produce', 'produce_market': 'produce',
              'fruit_and_vegetable_store': 'produce', 'fruit_and_vegetable_shop': 'produce', 'farm_shop': 'produce',
              'florist': 'florist', 'flower_shop': 'florist', 'flower_store': 'florist'}
SHOP_GROUPS = frozenset(model[0] for model in SHOP_MODELS.values())
BIN_COLOURS = ('green', 'blue', 'yellow')
WASTE_SKIP = ('fr_rolloff_skip', 1.32, (1.96, .95))
WASTE_INDUSTRIES = {'waste_management', 'recycling', 'waste_transfer_station'}
WASTE_CLASSES = ('amenity', 'construction', 'industrial', 'works', 'service', 'recycling',
                 'waste_disposal', 'waste_transfer_station', 'waste_management')
PASSAGE_M = 1.45
PROP_REACH = {'container': 6.4, 'fr_cafe_set': 1.65, 'fr_rolloff_skip': 2.2}
PLAZA_SEATS = (('bench', -.8, (1., .34)), ('bin', 1.1, (.27, .27)))
PLAZA_SEAT_MIN_AREA_M2 = 180.
PLAZA_SEAT_MAX_SPAN_M = 100.
PLAZA_SEAT_TILE_LIMIT = 2

# One bottle bank is visible in the Hénoville reference near the mapped stop.
# The two Calais cafés have verified outdoor seating.
REVIEWED = (
    ('henoville-glass-bank', (50.5233615, 1.9601315), MODELS['recyclebin']),
    # Café de la Tour's venue point is obstructed. Fit the set on its clear
    # Place d'Armes frontage, a few metres east.
    ('calais-cafe-de-la-tour', (50.9591852, 1.8488548), CAFE),
    ('calais-linnatendu-terrace', (50.9515767, 1.8537970), CAFE),
)


def pavement(roads, *, all_surfaces=False):
    import signplacement
    import signroads

    outlines = signroads.Outlines(signroads.polygon(line, spec.width) for _, spec, line, _ in roads
                                  if len(line) >= 2 and (all_surfaces or spec.kind in ('paved', 'cobble')))
    return signplacement.Context(outlines)


def fits(frame, elev, point, yaw, half, surface, obstacles):
    """Test both the model's footprint and the grade beneath its corners."""
    angle = math.radians(yaw)
    along = np.array([dmath.cos(angle), dmath.sin(angle)])*half[0]
    across = np.array([-dmath.sin(angle), dmath.cos(angle)])*half[1]
    footprint = np.asarray([point, point+along+across, point+along-across, point-along+across,
                            point-along-across, point+along, point-along, point+across, point-across])
    if any(not surface.clear(p, .16) or (obstacles is not None and not obstacles.clear(p, .16)) for p in footprint):
        return None
    return _ground_height(frame, elev, footprint)


def _ground_height(frame, elev, footprint):
    x, y = footprint.T
    lat, lon, _ = frame.enu_to_geodetic(x, y, np.zeros(len(x)))
    _, _, z = frame.geodetic_to_enu(lat, lon, elev(lat, lon))
    if not np.isfinite(z).all() or np.ptp(z) > .27:
        return None
    return float(np.min(z))


def _near(box, point):
    x0, y0, x1, y1 = box
    x, y = point
    return x0-NEAR_M <= x < x1+NEAR_M and y0-NEAR_M <= y < y1+NEAR_M


def _venue_closed(feats, i, tags):
    status = feats.attrs.get('operating_status')
    return (tags.get('access') in ('no', 'private') or tags.get('indoor') == 'yes'
            or tags.get('disused') == 'yes' or (status is not None and str(status[i]).lower() in
                        ('closed', 'permanently_closed', 'temporarily_closed')))


def _seating(feats, i, tags):
    if _venue_closed(feats, i, tags):
        return 'no'
    col = feats.attrs.get('outdoor_seating')
    return tags.get('outdoor_seating', str(col[i]).lower() if col is not None else '')


def place_candidates(feats):
    """Café POI records retained by the road tiles' slim place layer."""
    from shelters import _tags

    if (cached := feats.__dict__.get('_fr_cafe_places')) is not None:
        return cached
    possible = np.zeros(len(feats), bool)
    for key in ('basic_category', 'taxonomy', 'class'):
        if (col := feats.attrs.get(key)) is not None:
            possible |= np.isin(col, CAFE_KINDS)
    return [(int(i), _seating(feats, int(i), _tags(feats, int(i)))) for i in np.flatnonzero(possible)]


def shop_candidates(feats):
    """Exact supported shop categories for the slim place layer and mapped POIs."""
    from shelters import _tags

    if (cached := feats.__dict__.get('_fr_shop_places')) is not None:
        return cached
    columns = [col for key in ('basic_category', 'taxonomy', 'class') if (col := feats.attrs.get(key)) is not None]
    possible = np.zeros(len(feats), bool)
    for column in columns:
        possible |= np.isin(column, (*SHOP_KINDS, 'shop'))
    confidence = feats.attrs.get('confidence')
    out = []
    for i in np.flatnonzero(possible):
        tags = _tags(feats, int(i))
        names = (tags.get('shop'), *(col[i] for col in columns))
        family = next((SHOP_KINDS[k] for k in names if k in SHOP_KINDS), None)
        if (family is None or tags.get('outdoor_display') == 'no' or tags.get('level', '0') not in ('0', '')
                or tags.get('location') in ('indoor', 'underground', 'roof')
                or _venue_closed(feats, int(i), tags)
                or confidence is not None and math.isfinite(confidence[i]) and confidence[i] < .5):
            continue
        out.append((int(i), family))
    return out


def _terraces(frame, box, layers):
    """Explicit mapped terraces, café candidates and opt-outs."""
    import shelters
    import mapgeom
    from signplacement import ring_of

    for feats in layers:
        classes = feats.attrs.get('class')
        if classes is None:
            continue
        candidates = np.flatnonzero(np.isin(classes, ('outdoor_seating', 'amenity', *OUTDOOR_VENUE_KINDS)))
        if not len(candidates):
            continue
        bounds = feats.boxes(frame)[candidates]
        nearby = (np.all(bounds[:, :2] <= np.asarray(box[2:])+NEAR_M, axis=1)
                  & np.all(bounds[:, 2:] >= np.asarray(box[:2])-NEAR_M, axis=1))
        for i in candidates[nearby]:
            kind = str(classes[i])
            tags = shelters._tags(feats, int(i))
            venue = tags.get('amenity', kind)
            state = _seating(feats, int(i), tags)
            terrace = kind == 'outdoor_seating' or tags.get('leisure') == 'outdoor_seating'
            if terrace:
                state = 'no' if state == 'no' else 'yes'
            elif venue not in CAFE_KINDS and (venue not in OUTDOOR_VENUE_KINDS or state != 'yes'):
                continue
            site = None
            if terrace and feats.kind[i] == mapgeom.POLYGON and (feats.clipped is None or not feats.clipped[i]):
                parts = feats.parts(int(i))
                if len(parts) == 1:
                    rings = [ring_of(np.column_stack(mapgeom.enu_xy(feats, frame, p))) for p in parts[0]]
                    if rings and rings[0] is not None:
                        site = rings[0], tuple(r for r in rings[1:] if r is not None)
            point = site[0].mean(0) if site is not None else shelters._spot(feats, frame, int(i))
            if point is not None:
                yield str(feats.ids[i]), np.asarray(point), state, site


def _squares(frame, box, layers):
    """The same pedestrian polygons the surface renderer treats as paved."""
    import mapgeom
    import plazas
    import signplacement
    import surface
    from shelters import _tags

    low, high = np.asarray(box[:2])-NEAR_M, np.asarray(box[2:])+NEAR_M
    for feats in layers:
        want = surface._plazas(feats)
        if want is None or not want.any():
            continue
        boxes = feats.boxes(frame)
        want &= np.all(boxes[:, :2] <= high, axis=1) & np.all(boxes[:, 2:] >= low, axis=1)
        materials = feats.attrs.get('surface')
        levels = feats.attrs.get('level')
        for i in np.flatnonzero(want):
            tags = _tags(feats, int(i))
            mat = str((materials[i] if materials is not None else None) or tags.get('surface', '')).lower()
            if (mat in plazas.UNPAVED or tags.get('access') in ('no', 'private')
                    or tags.get('motor_vehicle') in ('yes', 'designated')):
                continue
            parts = feats.parts(int(i))
            public_square = feats.attrs['class'][i] == 'plaza' or tags.get('place') == 'square'
            level = float(levels[i]) if levels is not None else 0.
            complete = len(parts) == 1 and (feats.clipped is None or not feats.clipped[i])
            driving = any(tags.get(k, '') not in ('', 'no') for k in ('vehicle', 'motor_vehicle', 'motorcar'))
            driving |= any(k in tags for k in ('vehicle:conditional', 'motor_vehicle:conditional', 'motorcar:conditional'))
            ground = tags.get('level', '0') in ('', '0') and (not math.isfinite(level) or level == 0.)
            outdoors = tags.get('indoor') != 'yes' and tags.get('location', '') in ('', 'outdoor')
            public = tags.get('access', '') in ('', 'yes', 'public', 'permissive') and tags.get('foot') != 'no'
            seating = public_square and complete and not driving and ground and outdoors and public
            seat_id = str(feats.ids[i]) if seating else None
            for part in parts:
                rings = tuple(signplacement.ring_of(np.column_stack(mapgeom.enu_xy(feats, frame, p))) for p in part)
                if rings and rings[0] is not None:
                    yield rings[0], tuple(r for r in rings[1:] if r is not None), seat_id


def _on_square(point, squares):
    from signplacement import distance, inside

    return any(inside(point, outer) and distance(point, outer) >= PLAZA_EDGE_M
               and all(not inside(point, hole) and distance(point, hole) >= PLAZA_EDGE_M for hole in holes)
               for outer, holes in squares)


def _walks(walks):
    """Continuous slab outlines, with the mapped drive and ramp interruptions."""
    import sidewalks
    from signplacement import ring_of

    for walk in walks:
        if 'pts' not in walk or 'corner' in walk or walk.get('w', 0.) < .3 or len(walk['pts']) < 2:
            continue
        curb, back = sidewalks._slab_edges(walk)
        ring = ring_of(np.vstack((curb, back[::-1])))
        if ring is not None:
            yield ring, curb, (*walk.get('drives', ()), *walk.get('ramps', ())), float(
                walk.get('height', walk.get('h', sidewalks.CURB_H)))


def _samples(point, axis, outward, half, extra=0.):
    depths = (-half[1], 0., half[1])
    if extra:
        depths += (half[1]+extra/2, half[1]+extra)
    return np.array([point + axis * x * half[0] + outward * y for x in (-1, 0, 1) for y in depths])


def _bounds(points):
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    return x0, y0, x1, y1


def _walk_lift(point, probes, walks, squares, *, crossing_margin=1.1):
    from furniture import _project
    from signplacement import inside

    x0, y0, x1, y1 = _bounds(probes)
    for ring, curb, crossings, height, (left, bottom, right, top) in walks:
        if x0 < left or y0 < bottom or x1 > right or y1 > top:
            continue
        if all(inside(q, ring) for q in probes):
            if crossings:
                station = float(_project(curb, point[None, :])[0])
                if any(a-crossing_margin < station < b+crossing_margin for a, b in crossings):
                    continue
            return height
    for ring, holes, (left, bottom, right, top) in squares:
        if x0 < left or y0 < bottom or x1 > right or y1 > top:
            continue
        if all(inside(q, ring) and not any(inside(q, h) for h in holes) for q in probes):
            import plazas

            return plazas.LIFT_M
    return None


def _frontage_mounts(point, street, half, obstacles, *, service=False):
    """Find a road-facing wall at this building, leaving space beside the entrance."""
    from signplacement import inside, distance

    if obstacles is None or street is None:
        return
    road = np.asarray(street[:2])
    faces = []
    for i in obstacles._near_bounds(point-2., point+2.):
        ring = obstacles._ring(i)
        if ring is None or (not inside(point, ring) and distance(point, ring) > 1.8):
            continue
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            delta = b-a
            length = float(dnp.norm(delta))
            if length < 2. * half[0]+2.9:
                continue
            u = delta/length
            normal = np.array([u[1], -u[0]])
            anchor = float(dnp.dot(point-a, u))
            front = a+np.clip(anchor, 0., length)*u
            toward = road-front
            if dnp.dot(toward, normal) < .65*dnp.norm(toward) or dnp.norm(front-point) > FRONTAGE_REACH_M:
                continue
            if not obstacles.visible(front+normal*.18, road):
                continue
            yaw = math.degrees(dmath.atan2(u[1], u[0]))
            offsets = (2.65, -2.65, 3.7, -3.7) if service else (1.38, -1.38, 2.25, -2.25, 3.1, -3.1)
            for shift in offsets:
                station = anchor + shift + math.copysign(half[0], shift)
                if half[0]+.18 <= station <= length-half[0]-.18:
                    centre = a+u*station+normal*(half[1]+.19)
                    faces.append((float(dnp.norm(centre-point)), centre, yaw, u, normal))
    for _, centre, yaw, axis, outward in sorted(faces, key=lambda f: f[0]):
        yield centre, yaw, axis, outward


def _waste_sites(frame, box, layers):
    import mapgeom
    from shelters import _spot, _tags
    from signplacement import ring_of

    low, high = np.asarray(box[:2])-NEAR_M, np.asarray(box[2:])+NEAR_M
    for feats in layers:
        classes = feats.attrs.get('class')
        if classes is None or not (want := np.isin(classes, WASTE_CLASSES)).any():
            continue
        bounds = feats.boxes(frame)
        for i in np.flatnonzero(want & np.all(bounds[:, :2] <= high, axis=1) & np.all(bounds[:, 2:] >= low, axis=1)):
            kind = str(classes[i])
            tags = _tags(feats, int(i))
            if (tags.get('indoor') == 'yes' or any(tags.get(k) == 'yes' for k in ('disused', 'abandoned', 'ruins'))
                    or tags.get('location') in ('indoor', 'underground', 'roof')):
                continue
            ident = str(feats.ids[i])
            amenity = tags.get('amenity', kind)
            transfer = (amenity in ('waste_transfer_station', 'waste_management') or
                        amenity == 'recycling' and tags.get('recycling_type') == 'centre' or
                        tags.get('industrial') in WASTE_INDUSTRIES)
            if transfer or kind == 'construction' and tags.get('landuse', 'construction') == 'construction':
                for part in feats.parts(int(i)) if feats.kind[i] == mapgeom.POLYGON else ():
                    rings = tuple(ring_of(np.column_stack(mapgeom.enu_xy(feats, frame, p))) for p in part)
                    if not rings or rings[0] is None:
                        continue
                    ring = rings[0]
                    if (np.ptp(ring, axis=0) >= (5., 5.)).all():
                        yield ident, ring.mean(0), WASTE_SKIP, (ring, tuple(r for r in rings[1:] if r is not None))
                continue
            if amenity != 'waste_disposal' or (point := _spot(feats, frame, int(i))) is None:
                continue
            # Point sources otherwise refer to communal bins. A separate
            # glass-bank/recycling source still goes through street_rows.
            waste = tags.get('waste', '')
            if waste in ('dog_excrement', 'cigarette', 'cigarettes', 'glass', 'oil', 'toilets'):
                continue
            yield ident, np.asarray(point), _bin_model(ident), None


def _bin_model(ident):
    digest = hashlib.blake2s(ident.encode(), digest_size=2).digest()
    colour = BIN_COLOURS[int.from_bytes(digest, 'little') % len(BIN_COLOURS)]
    return 'fr_wheelie_dumpster_'+colour, 1.24, (.73, .47)


def _home_bins(frame, box, layers):
    """Occasional bins at mapped homes. A clear entrance recess is still required."""
    import mapgeom
    from worldprops import _hash, _memo, _tags_of

    for feats in layers:
        cls = feats.attrs.get('class')
        if cls is None:
            continue
        candidates = _memo(feats, 'fr_home_bins', None, lambda: np.flatnonzero(
            np.isin(cls, HOME_CLASSES) & (feats.kind == mapgeom.POLYGON)))
        if not len(candidates):
            continue
        bounds = feats.boxes(frame)[candidates]
        nearby = (np.all(bounds[:, :2] <= box[2:], axis=1) & np.all(bounds[:, 2:] >= box[:2], axis=1))
        cx, cy = feats.attrs.get('cx'), feats.attrs.get('cy')
        for i, bounds_for_home in zip(candidates[nearby], bounds[nearby]):
            ident = str(feats.ids[i])
            if _hash(ident, 'home-bin') >= .58:
                continue
            tags = _tags_of(feats, int(i))
            if any(tags.get(k) == 'yes' for k in ('abandoned', 'disused', 'ruins', 'construction')):
                continue
            if cx is not None and cy is not None and np.isfinite([cx[i], cy[i]]).all():
                point = frame.geodetic_to_enu(float(cy[i]), float(cx[i]), 0.)[:2]
            elif feats.clipped is None or not feats.clipped[i]:
                point = (bounds_for_home[:2] + bounds_for_home[2:]) / 2
            else:
                continue
            if geotiles.box_owns(box, *point):
                yield ident, np.asarray(point), _bin_model(ident), None


def _mapped_sites(frame, md, box, urban, service_roads, walk_cover, home_streets):
    import areaprops
    from shelters import _spot

    keys = areaprops._keys_of(frame, box)
    has_sites = urban or service_roads or walk_cover
    infra = areaprops._layers(md, keys, 'infrastructure') if has_sites else ()
    land = areaprops._layers(md, keys, 'land_use') if has_sites else ()
    batches = [infra] if urban or walk_cover else []
    ready = getattr(getattr(md, 'picnic_osm', None), 'terrace_cells', None)
    if ready is not None:
        # Use the same POI columns and requests already made by the picnic
        # scenery pass. Explicit outdoor seating also exists beside rural roads.
        batches.append(ready(keys))
    venues = [record for layers in batches for record in sorted(_terraces(frame, box, layers), key=lambda r: r[0])]
    sites = tuple(_squares(frame, box, land)) if urban else ()
    squares = tuple((ring, holes) for ring, holes, _ in sites)
    square_seats = {ident: (ring, holes) for ring, holes, ident in sites if ident is not None}
    shops = []
    if urban or walk_cover:
        import mapdata

        place_layers = list(infra)
        for key in keys:
            try:
                feats = mapdata.places_of(md, key)
            except Exception:
                continue
            if feats is None:
                continue
            place_layers.append(feats)
            if squares or walk_cover:
                for i, state in place_candidates(feats):
                    point = _spot(feats, frame, i)
                    if point is not None and _near(box, point):
                        venues.append((str(feats.ids[i]), np.asarray(point), state, None))
        for feats in place_layers:
            candidates = shop_candidates(feats)
            if not candidates:
                continue
            indices = [i for i, _ in candidates]
            bounds = feats.boxes(frame)[indices]
            near = (np.all(bounds[:, :2] <= np.asarray(box[2:])+NEAR_M, axis=1)
                    & np.all(bounds[:, 2:] >= np.asarray(box[:2])-NEAR_M, axis=1))
            for (i, family), ok in zip(candidates, near):
                if not ok:
                    continue
                point = _spot(feats, frame, i)
                if point is not None and _near(box, point):
                    shops.append((str(feats.ids[i]), np.asarray(point), SHOP_MODELS[family], None))
    homes = _home_bins(frame, box, areaprops._layers(md, keys, 'buildings')) if home_streets else ()
    return venues, squares, shops, list(_waste_sites(frame, box, (*infra, *land))), list(homes), square_seats


def _within_site(probes, site):
    from signplacement import inside

    ring, holes = site
    return all(inside(p, ring) and not any(inside(p, h) for h in holes) for p in probes)


def _terrace_positions(point, axis, cross):
    offsets = (axis, -axis, cross, -cross, axis+cross, -axis+cross, axis-cross, -axis-cross)
    yield point
    yield from (point + CAFE_SPACING_M * off for off in offsets)


def _cafe_fit(frame, elev, point, axis, outward, half, paths, surface, access, obstacles, used,
              *, site=None, needs_paving=False):
    """Fit the furniture and reserve a pedestrian strip wherever it occupies a walking surface."""
    from signplacement import Context

    footprint = _samples(point, axis, outward, half)
    perimeter = footprint[[0, 2, 8, 6]]
    if site is not None:
        if not _within_site(footprint, site) or site[1] and not Context(site[1]).clear_polygon(perimeter, .04):
            return None

    def clear(poly):
        return (surface.clear_polygon(poly, .12) and access.clear_polygon(poly, .18)
                and (obstacles is None or obstacles.clear_polygon(poly, .10)))

    if not clear(perimeter):
        return None
    walks, squares, pavement = paths()
    lift = 0.
    if needs_paving or not pavement.clear_polygon(perimeter, .10):
        lift = None
        for rim in (outward, -outward):
            probes = _samples(point, axis, rim, half, PASSAGE_M)
            candidate = _walk_lift(point, probes, walks, squares, crossing_margin=1.1 + float(dnp.norm(half)))
            if candidate is None or not clear(probes[[0, 4, 14, 10]]):
                continue
            # Existing poles, planters or seats cannot use up the promised 1.45 m passage.
            if any(abs(float(dnp.dot(p-point, axis))) < half[0] + PROP_REACH.get(kind, .65) and
                   half[1] - PROP_REACH.get(kind, .65) < float(dnp.dot(p-point, rim)) <
                   half[1] + PASSAGE_M + PROP_REACH.get(kind, .65) for kind, p in used):
                continue
            lift = candidate
            break
        if lift is None:
            return None
    z = _ground_height(frame, elev, footprint)
    return None if z is None else z + lift


def _waste_mounts(point, street, half):
    if street is None:
        return
    cx, cy, dx, dy, side = street
    axis = np.array([dx, dy])
    normal = np.array([-dy, dx])
    road = np.array([cx, cy])
    offset = float(dnp.dot(point-road, normal))
    if abs(offset) < .8:
        return
    outward = normal * math.copysign(1., offset)
    centre = point+outward*max(side+.5+half[1]-abs(offset), 0.)
    # The front of a bin or skip faces its servicing road.
    axis *= math.copysign(1., offset)
    yaw = math.degrees(dmath.atan2(axis[1], axis[0]))
    for shift in (0., 1.4, 2.8):
        yield centre+outward*shift, yaw, axis, outward


def _skip_mounts(point, site, half, street):
    # For a deep construction site try the apron by the site boundary too.
    yield from _waste_mounts(point, street(*point), half)
    ring, _ = site
    step = max(1, (len(ring)+7)//8)
    for i in range(0, len(ring), step):
        edge = (ring[i] + ring[(i+step) % len(ring)]) / 2
        delta = point-edge
        width = float(dnp.norm(delta))
        if width < 3.:
            continue
        inner = edge + delta * (3./width)
        yield from _waste_mounts(inner, street(*inner), half)


def _road_lookup(roads):
    from shelters import NEAR_ROAD_M, _closest

    nearby = []
    for item in roads:
        _, spec, points, _ = item
        if len(points) < 2:
            continue
        x0, y0, x1, y1 = _bounds(np.asarray(points)[:, :2])
        pad = NEAR_ROAD_M + spec.width / 2.
        nearby.append((item, x0-pad, y0-pad, x1+pad, y1+pad))

    def closest(x, y):
        return _closest((item for item, x0, y0, x1, y1 in nearby if x0 <= x <= x1 and y0 <= y <= y1), x, y)

    return closest


def _site_rows(frame, box, elev, streets, closest, squares, walks, shops, waste, homes, surface, obstacles, used,
               countries_at):
    from signplacement import Context
    from signroads import Outlines
    from worldprops import _Once

    if countries_at is None:
        import countrybounds

        countries_at = countrybounds.bundled().codes_at
    service_lookup = _road_lookup(row for row in streets if row[1].cls in SERVICE_STREETS) if waste else None
    home_lookup = _road_lookup(row for row in streets if row[1].cls in HOME_STREETS) if homes else None
    # Bins belong in a servicing recess, clear of the footway or plaza.
    walk_data = _Once(lambda: tuple(_walks(walks)))
    paved_walks = _Once(lambda: Context(Outlines([ring for ring, *_ in walk_data()] + [ring for ring, _ in squares])))
    walk_bounds = _Once(lambda: [(*walk, _bounds(walk[0])) for walk in walk_data()])
    square_bounds = [(ring, holes, _bounds(ring)) for ring, holes in squares] if shops else ()
    mapped = [(False, item) for item in sorted((*shops, *waste), key=lambda item: item[0])]
    inferred = [(True, item) for item in sorted(homes, key=lambda item: item[0])]
    result, seen, accepted, home_count = [], set(), [], 0
    for home, (ident, point, (group, height, half), site) in (*mapped[:MAX_MAPPED_TRIALS], *inferred[:MAX_HOME_TRIALS]):
        if len(result) >= MAX_TOWN_PROPS:
            break
        if ident in seen or home and home_count >= MAX_HOME_BINS:
            continue
        shop = group in SHOP_GROUPS
        family = group if shop or site is not None else 'wheelie'
        gap = HOME_BIN_GAP_M if home else 4.
        if any(family == kind and dnp.norm(point-prev) < gap for kind, prev in accepted):
            continue
        if shop or home:
            hit = (home_lookup if home else closest)(*point)
            candidates = _frontage_mounts(point, hit, half, obstacles, service=home)
            shift = FRONTAGE_REACH_M
        elif site is not None:
            candidates = _skip_mounts(point, site, half, service_lookup)
            shift = float('inf')  # The mapped site boundary itself constrains relocation.
        else:
            candidates = _waste_mounts(point, closest(*point), half)
            shift = MAX_SHIFT_M
        radius = float(dnp.norm(np.asarray(half)))
        for q, yaw, axis, outward in candidates:
            if not geotiles.box_owns(box, *q) or dnp.norm(q-point) > shift:
                continue
            if any(dnp.norm(q-prev) < radius+PROP_REACH.get(kind, .85)
                   for kind, prev in used):
                continue
            footprint = _samples(q, axis, outward, half)
            perimeter = footprint[[0, 2, 8, 6]]
            if not surface().clear_polygon(perimeter, .16) or obstacles is not None and not obstacles.clear_polygon(perimeter, .16):
                continue
            if shop:
                probes = _samples(q, axis, outward, half, PASSAGE_M)
                lift = _walk_lift(q, probes, walk_bounds(), square_bounds)
                passage = probes[[0, 4, 14, 10]]
                if not surface().clear_polygon(passage, .12) or not obstacles.clear_polygon(passage, .09):
                    continue
                if lift is None:
                    # A shop can have an open recess where the map draws no slab. An existing narrow
                    # sidewalk or driveway interruption must still pass the real sidewalk test.
                    if not paved_walks().clear_polygon(passage, .20):
                        continue
                    lift = 0.
            else:
                lift = 0.
                if (not paved_walks().clear_polygon(perimeter, .12)
                        or site is not None and not _within_site(footprint, site)):
                    continue
            z = _ground_height(frame, elev, footprint)
            if z is None:
                continue
            lat, lon, _ = frame.enu_to_geodetic(footprint[:, 0], footprint[:, 1], np.zeros(len(footprint)))
            if any(code != 'FR' for code in countries_at(np.column_stack((lat, lon)))):
                continue
            seen.add(ident)
            accepted.append((family, point))
            home_count += home
            used.append((group, q))
            result.append([group, round(float(q[0]), 2), round(float(q[1]), 2), round(z+lift, 2),
                           round(yaw, 1) % 360., 1., height, .15])
            break
    return result


def _plaza_seating_edges(ring, holes):
    from plazas import _inside_many
    from signplacement import Context

    if np.ptp(ring, axis=0).max() > PLAZA_SEAT_MAX_SPAN_M:
        return
    ends = np.roll(ring, -1, axis=0)
    area = .5 * float(np.sum(ring[:, 0] * ends[:, 1] - ring[:, 1] * ends[:, 0]))
    if area < PLAZA_SEAT_MIN_AREA_M2:
        return
    edges = ends - ring
    lengths = dnp.norm(edges, axis=1)
    midpoints = (ring + ends) / 2.
    # Round the ranking so a change of ENU frame does not flip equal-length edges.
    order = sorted(np.flatnonzero(lengths >= 6.), key=lambda i: -round(float(lengths[i]), 1))
    cutouts = Context(holes)
    for i in order[:8]:
        along = edges[i] / lengths[i]
        inward = np.array([-along[1], along[0]])    # ring_of returns a counterclockwise boundary
        point = midpoints[i] + 1.25 * inward
        # Provide an open strip 2.6 m deep in front of the bench and bin. A
        # grid also rules out edge cut-ins between the rectangle's vertices.
        probes = np.array([point + along * a + inward * b for a in np.linspace(-2.2, 2.2, 12)
                           for b in np.linspace(-.6, 3.2, 11)])
        room = probes[[0, 10, -1, -11]]
        if _inside_many(ring, probes).all() and cutouts.clear_polygon(room, .18):
            yield point, along, inward, room


def _plaza_seating_rows(frame, box, md, elev, roads, obstacles, walks, access, used, squares, countries_at):
    import areaprops
    import frbenches
    import parking
    import plazas
    import revisit
    import signplacement

    sites = []
    for ident, (ring, holes) in sorted(squares.items()):
        edges = _plaza_seating_edges(ring, holes)
        first = next(edges, None)
        if first is not None and geotiles.box_owns(box, *first[0]):
            # The first geometrically suitable edge owns the whole square.
            # Its tile can try a different edge if a road or drive crosses it.
            sites.append((ring, [first, *(seat for seat in edges if geotiles.box_owns(box, *seat[0]))]))
    if not sites:
        return []

    # Query the original footprints and the mapped-furniture halo. A mapped
    # instance across the tile boundary counts even though its row is owned there.
    margin = max(areaprops.INFERRED_DROP['bench'], areaprops.INFERRED_DROP['bin'])
    x0, y0, x1, y1 = _bounds(np.vstack([ring for ring, _ in sites]))
    halo = (x0-margin, y0-margin, x1+margin, y1+margin)
    keys = areaprops._keys_of(frame, halo)
    if not keys:
        return []
    with revisit.scope() as infrastructure:
        mapped = areaprops._street_points(frame, md, keys, halo)
        parked = parking.lot_rings(frame, areaprops._layers(md, keys, 'infrastructure'))
    if not infrastructure.complete:
        return []
    lanes = [(spec.width / 2., points) for _, spec, points, _ in roads]
    lanes.extend((half, line) for line, half in access)
    travel = signplacement.pavement(lanes, [*parked, *(ring for ring, *_ in _walks(walks))])
    if countries_at is None:
        import countrybounds

        countries_at = countrybounds.bundled().codes_at

    rows, placed = [], 0
    for ring, seats in sites:
        if placed >= PLAZA_SEAT_TILE_LIMIT:
            break

        seat = next((seat for seat in seats if travel.clear_polygon(seat[3], .4)
                     and obstacles.clear_polygon(seat[3], .3)), None)
        if seat is None:
            continue
        point, axis, inward, room = seat
        neighbours = [(kind, q, .4 if kind == 'bin' else PROP_REACH.get(kind, .85)) for kind, q in used
                      if dnp.norm(q-point) < 5. + PROP_REACH.get(kind, .85)]
        if any(abs(float(dnp.dot(q-point, axis))) < 2.2 + radius
               and .6 - radius < float(dnp.dot(q-point, inward)) < 3.2 + radius for _, q, radius in neighbours):
            continue
        lat, lon, _ = frame.enu_to_geodetic(room[:, 0], room[:, 1], np.zeros(len(room)))
        if any(code != 'FR' for code in countries_at(np.column_stack((lat, lon)))):
            continue
        covered = {kind for kind, _, _, x, y, _ in mapped if kind in ('bench', 'bin')
                   and (dnp.norm(np.array([x, y]) - point) < areaprops.INFERRED_DROP[kind]
                        or signplacement.inside((x, y), ring))}
        count = len(rows)
        yaw = round(math.degrees(dmath.atan2(axis[1], axis[0])), 1) % 360.
        for group, offset, half in PLAZA_SEATS:
            if group in covered:
                continue
            q = point + offset * axis
            spacing = frbenches.INFERRED_GAP_M if group == 'bench' else 8.
            if any(kind == group and dnp.norm(q-other) < spacing for kind, other in used):
                continue
            if any(dnp.norm(q-other) < float(dnp.norm(half)) + radius for _, other, radius in neighbours):
                continue
            z = _ground_height(frame, elev, _samples(q, axis, inward, half))
            if z is not None:
                rows.append([group, round(float(q[0]), 2), round(float(q[1]), 2), round(z + plazas.LIFT_M, 2),
                             yaw, 1., areaprops.STREET_MODELS[group][2], .15])
                used.append((group, q))
        if len(rows) != count:
            placed += 1
    return rows


def rows(frame, box, md, elev, roads, obstacles=None, occupied=(), *, walks=(), access=(), countries_at=None):
    """Fit French public and service-side props to their existing sites."""
    from signplacement import Context, pavement as lane_pavement
    from worldprops import _Once

    streets = [row for row in roads if row[1].kind in ('paved', 'cobble') and row[1].cls not in ('motorway', 'trunk')]
    if not streets:
        return []
    nearby = []
    for ident, (lat, lon), style in REVIEWED:
        point = np.asarray(frame.geodetic_to_enu(lat, lon, 0.))[:2]
        nearby.append((ident, point, style, False, None))
    urban = any(row[1].urban for row in streets)
    service_roads = any(row[1].cls in SERVICE_STREETS for row in streets)
    home_streets = obstacles is not None and any(row[1].cls in HOME_STREETS for row in streets)
    venues, squares, shops, waste, homes, square_seats = (
        _mapped_sites(frame, md, box, urban, service_roads, bool(walks), home_streets)
        if md is not None else ((), (), (), (), (), {}))
    if obstacles is None:
        square_seats = {}
    refused = [point for _, point, state, _ in venues if state == 'no']
    nearby.extend((ident, point, CAFE, False, site) for ident, point, state, site in
                  sorted(venues, key=lambda item: item[3] is None) if state == 'yes')
    if squares or walks:
        nearby.extend((ident, point, CAFE, True, None) for ident, point, state, _ in venues
                      if not state and not any(dnp.norm(point-p) < 3.5 for p in refused))
    nearby = [item for item in nearby if _near(box, item[1])]
    shops = [item for item in shops if geotiles.box_owns(box, *item[1])]
    waste = [item for item in waste if geotiles.box_owns(box, *item[1])]
    if not (nearby or shops or waste or homes or square_seats):
        return []
    closest = _road_lookup(streets)
    surface = _Once(lambda: pavement(roads))
    cafe_roads = _Once(lambda: pavement(roads, all_surfaces=True))

    def cafe_approaches():
        from sidewalks import _slab_edges

        corners = []
        for walk in walks:
            if 'corner' in walk:
                curb, back = _slab_edges(walk)
                corners.append(np.vstack((curb, back[::-1])))
        return lane_pavement(((half, line) for line, half in access), corners)

    cafe_access = _Once(cafe_approaches)

    def cafe_paths():
        walk_data = [(*walk, _bounds(walk[0])) for walk in _walks(walks)]
        square_data = [(ring, holes, _bounds(ring)) for ring, holes in squares]
        return walk_data, square_data, Context([row[0] for row in (*walk_data, *square_data)])

    paths = _Once(cafe_paths)
    used = [(r[0], np.asarray(r[1:3])) for r in occupied if isinstance(r[0], str)]
    result, seen, terraces = [], set(), []
    # Exact reviewed sites take precedence, then mapped infrastructure, then
    # the OSM POI supplement. Compare site centres before relocating a model.
    inferred_count, cafe_count, cafe_trials = 0, 0, 0
    for ident, point, (group, height, pad, half), inferred, site in nearby:
        is_cafe = group == CAFE[0]
        if inferred and inferred_count >= MAX_INFERRED:
            continue
        if ident in seen or (is_cafe and (cafe_count >= MAX_CAFE_SETS or cafe_trials >= MAX_CAFE_TRIALS or
                                         any(dnp.norm(point-p) < 3.5 or footprint is not None and
                                             _within_site((point,), footprint) for p, footprint in terraces))):
            continue
        cafe_trials += is_cafe
        hit = closest(*point)
        if hit is None:
            if not is_cafe:
                continue
            # A mapped terrace can sit beyond the car park or forecourt.
            # Place at its source centre only, with no inferred road setback.
            yaw, candidates = 0., (point,)
            along, away = np.array([1., 0.]), np.array([0., 1.])
        else:
            cx, cy, tx, ty, half_road = hit
            along, cross = np.array([tx, ty]), np.array([-ty, tx])
            centre = np.array([cx, cy])
            local = point-centre
            lateral = float(dnp.matmul(local, cross))
            if abs(lateral) < .5 and site is None:
                continue
            away = cross * math.copysign(1., lateral)
            yaw = math.degrees(dmath.atan2(-away[1], -away[0]))+90.
            if is_cafe:
                # A square can extend past a road endpoint. Use the road for
                # orientation without pulling the terrace along to that end.
                centre += along*float(dnp.matmul(local, along))
            minimum = half_road+pad
            setback = max(minimum, abs(lateral))
            setbacks = (setback,)
            if is_cafe and setback > minimum:
                # An amenity point often sits inside the venue. Try its public
                # frontage on the same side of the road and close to the pin.
                setbacks += tuple(sorted({max(minimum, setback-d) for d in (1.1, 2.2, 3.4, 4.8, 6.1)}, reverse=True))
            candidates = (centre+away*offset+along*shift for offset in setbacks for shift in (0., -2.3, 2.3, -4.2, 4.2))
        if site is not None:
            candidates = _terrace_positions(point, along, away)
        street_positions = ((q, yaw, along, away, inferred) for q in candidates
                            if not inferred or _on_square(q, squares))
        if is_cafe and site is None and walks:
            frontages = ((*pos, True) for pos in _frontage_mounts(point, hit, half, obstacles))
            street_positions = chain(street_positions, frontages)
        placed = 0
        radius = float(dnp.norm(half)) + .10
        for q, heading, axis, outward, needs_paving in street_positions:
            if (dnp.norm(q-point) > MAX_SHIFT_M or any(dnp.norm(q-p) <
                    (radius + PROP_REACH.get(kind, .65) if is_cafe else 3.3 if kind == group else 1.55)
                    for kind, p in used)):
                continue
            z = (_cafe_fit(frame, elev, q, axis, outward, half, paths, cafe_roads(), cafe_access(), obstacles, used,
                           site=site, needs_paving=needs_paving)
                 if is_cafe else fits(frame, elev, q, heading, half, surface(), obstacles))
            if z is None:
                continue
            seen.add(ident)
            if is_cafe and placed == 0:
                terraces.append((point, site))
            used.append((group, q))
            placed += 1
            if geotiles.box_owns(box, *q):
                inferred_count += inferred
                cafe_count += is_cafe
                result.append([group, round(float(q[0]), 2), round(float(q[1]), 2), round(z, 2),
                               round(heading, 1) % 360., 1., height, .15])
            if site is None or placed >= MAX_TERRACE_SETS or cafe_count >= MAX_CAFE_SETS:
                break
    if shops or waste or homes:
        site_surface = (_Once(lambda: pavement(roads, all_surfaces=True))
                        if any(row[1].kind not in ('paved', 'cobble') for row in roads) else surface)
        result.extend(_site_rows(frame, box, elev, streets, closest, squares, walks, shops, waste, homes,
                                 site_surface, obstacles, used, countries_at))
    if square_seats:
        result.extend(_plaza_seating_rows(frame, box, md, elev, roads, obstacles, walks, access, used, square_seats,
                                          countries_at))
    return result

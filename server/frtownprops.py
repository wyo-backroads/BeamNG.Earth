"""Small French models on mapped furniture, terrace, shop and waste sites."""

import hashlib
import math

import numpy as np

import dmath
import dnp
import geotiles


SIGNATURE = 'fr-town-props-4'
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
MAX_INFERRED = 3
MAX_TOWN_PROPS = 8
SHOP_MODELS = {
    'bakery': ('fr_baguette_display', 1.22, (.41, .32)),
    'produce': ('fr_produce_crates', .80, (.54, .33)),
    'florist': ('fr_flower_buckets', 1.13, (.54, .33)),
}
SHOP_KINDS = {'bakery': 'bakery', 'greengrocer': 'produce', 'produce_market': 'produce',
              'fruit_and_vegetable_store': 'produce', 'fruit_and_vegetable_shop': 'produce',
              'florist': 'florist', 'flower_shop': 'florist'}
SHOP_GROUPS = frozenset(model[0] for model in SHOP_MODELS.values())
BIN_COLOURS = ('green', 'blue', 'yellow')
WASTE_SKIP = ('fr_rolloff_skip', 1.32, (1.96, .95))
WASTE_INDUSTRIES = {'waste_management', 'recycling', 'waste_transfer_station'}
WASTE_CLASSES = ('amenity', 'construction', 'industrial', 'works', 'service', 'recycling',
                 'waste_disposal', 'waste_transfer_station', 'waste_management')
PASSAGE_M = 1.45
PROP_REACH = {'container': 6.4, 'fr_cafe_set': 1.65, 'fr_rolloff_skip': 2.2}

# One bottle bank is visible in the Hénoville reference near the mapped stop.
# The two Calais cafés have verified outdoor seating.
REVIEWED = (
    ('henoville-glass-bank', (50.5233615, 1.9601315), MODELS['recyclebin']),
    # Café de la Tour's venue point is obstructed. Fit the set on its clear
    # Place d'Armes frontage, a few metres east.
    ('calais-cafe-de-la-tour', (50.9591852, 1.8488548), CAFE),
    ('calais-linnatendu-terrace', (50.9515767, 1.8537970), CAFE),
)


def pavement(roads):
    import signplacement

    return signplacement.pavement([(spec.width/2, line) for _, spec, line, _ in roads
                                  if spec.kind in ('paved', 'cobble')])


def fits(frame, elev, point, yaw, half, surface, obstacles):
    """Test both the model's footprint and the grade beneath its corners."""
    angle = math.radians(yaw)
    along = np.array([dmath.cos(angle), dmath.sin(angle)])*half[0]
    across = np.array([-dmath.sin(angle), dmath.cos(angle)])*half[1]
    x, y = np.asarray([point, point+along+across, point+along-across, point-along+across,
                       point-along-across, point+along, point-along, point+across, point-across]).T
    if any(not surface.clear((a, b), .16) or (obstacles is not None and not obstacles.clear((a, b), .16))
           for a, b in zip(x, y)):
        return None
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
            if kind == 'outdoor_seating' or tags.get('leisure') == 'outdoor_seating':
                state = 'no' if state == 'no' else 'yes'
            elif venue not in CAFE_KINDS and (venue not in OUTDOOR_VENUE_KINDS or state != 'yes'):
                continue
            if feats.kind[i] in (mapgeom.POINT, mapgeom.POLYGON):
                point = shelters._spot(feats, frame, int(i))
                if point is not None:
                    yield str(feats.ids[i]), np.asarray(point), state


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
        for i in np.flatnonzero(want):
            tags = _tags(feats, int(i))
            mat = str((materials[i] if materials is not None else None) or tags.get('surface', '')).lower()
            if (mat in plazas.UNPAVED or tags.get('access') in ('no', 'private')
                    or tags.get('motor_vehicle') in ('yes', 'designated')):
                continue
            for part in feats.parts(int(i)):
                rings = tuple(signplacement.ring_of(np.column_stack(mapgeom.enu_xy(feats, frame, p))) for p in part)
                if rings and rings[0] is not None:
                    yield rings[0], tuple(r for r in rings[1:] if r is not None)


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


def _walk_lift(point, probes, walks, squares):
    from furniture import _project
    from signplacement import inside

    x0, y0, x1, y1 = _bounds(probes)
    for ring, curb, crossings, height, (left, bottom, right, top) in walks:
        if x0 < left or y0 < bottom or x1 > right or y1 > top:
            continue
        if all(inside(q, ring) for q in probes):
            if crossings:
                station = float(_project(curb, point[None, :])[0])
                if any(a-1.1 < station < b+1.1 for a, b in crossings):
                    continue
            return height
    for ring, holes, (left, bottom, right, top) in squares:
        if x0 < left or y0 < bottom or x1 > right or y1 > top:
            continue
        if all(inside(q, ring) and not any(inside(q, h) for h in holes) for q in probes):
            import plazas

            return plazas.LIFT_M
    return None


def _shop_mounts(point, street, half, obstacles):
    """Put the display beside the shop entrance along a road-facing wall."""
    from signplacement import inside, distance

    if obstacles is None or street is None:
        return
    road = np.asarray(street[:2])
    faces = []
    for i in obstacles._near(point-2., point+2.):
        ring = obstacles.rings[i]
        if not inside(point, ring) and distance(point, ring) > 1.8:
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
            if dnp.dot(toward, normal) < .65*dnp.norm(toward) or dnp.norm(front-point) > 6.5:
                continue
            if not obstacles.visible(front+normal*.18, road):
                continue
            yaw = math.degrees(dmath.atan2(u[1], u[0]))
            for shift in (1.38+half[0], -1.38-half[0], 2.25+half[0], -2.25-half[0]):
                station = anchor+shift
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
            if (tags.get('indoor') == 'yes' or tags.get('disused') == 'yes'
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
            variant = int.from_bytes(hashlib.blake2s(ident.encode(), digest_size=2).digest(), 'little') % len(BIN_COLOURS)
            yield ident, np.asarray(point), ('fr_wheelie_dumpster_'+BIN_COLOURS[variant], 1.24, (.73, .47)), None


def _mapped_sites(frame, md, box, urban, service_roads, walk_cover):
    import areaprops
    from shelters import _spot

    keys = areaprops._keys_of(frame, box)
    has_sites = urban or service_roads
    infra = areaprops._layers(md, keys, 'infrastructure') if has_sites else ()
    land = areaprops._layers(md, keys, 'land_use') if has_sites else ()
    batches = [infra] if urban else []
    ready = getattr(getattr(md, 'picnic_osm', None), 'terrace_cells', None)
    if ready is not None:
        # Use the same POI columns and requests already made by the picnic
        # scenery pass. Explicit outdoor seating also exists beside rural roads.
        batches.append(ready(keys))
    venues = [record for layers in batches for record in sorted(_terraces(frame, box, layers), key=lambda r: r[0])]
    squares = tuple(_squares(frame, box, land)) if urban else ()
    shops = []
    if urban and (squares or walk_cover):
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
            if squares:
                for i, state in place_candidates(feats):
                    point = _spot(feats, frame, i)
                    if point is not None and _near(box, point):
                        venues.append((str(feats.ids[i]), np.asarray(point), state))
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
    return venues, squares, shops, list(_waste_sites(frame, box, (*infra, *land)))


def _within_site(probes, site):
    from signplacement import inside

    ring, holes = site
    return all(inside(p, ring) and not any(inside(p, h) for h in holes) for p in probes)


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


def _site_rows(frame, box, elev, streets, closest, squares, walks, shops, waste, surface, obstacles, used, countries_at):
    from signplacement import Context
    from worldprops import _Once

    if not shops and not waste:
        return []
    if countries_at is None:
        import countrybounds

        countries_at = countrybounds.bundled().codes_at
    service_lookup = _road_lookup(row for row in streets
                                  if row[1].cls in ('service', 'living_street', 'residential', 'unclassified')) if waste else None
    # Bins belong in a servicing recess, clear of the footway or plaza.
    walk_data = _Once(lambda: tuple(_walks(walks)))
    paved_walks = _Once(lambda: Context([ring for ring, *_ in walk_data()] + [ring for ring, _ in squares]))
    walk_bounds = _Once(lambda: [(*walk, _bounds(walk[0])) for walk in walk_data()])
    square_bounds = [(ring, holes, _bounds(ring)) for ring, holes in squares] if shops else ()
    result, seen, accepted = [], set(), []
    for ident, point, (group, height, half), site in sorted((*shops, *waste), key=lambda item: item[0]):
        if len(result) >= MAX_TOWN_PROPS:
            break
        if ident in seen:
            continue
        shop = group in SHOP_GROUPS
        family = group if shop or site is not None else 'wheelie'
        if any(family == kind and dnp.norm(point-prev) < 4. for kind, prev in accepted):
            continue
        street = (closest if shop or site is None else service_lookup)(*point)
        candidates = (_shop_mounts(point, street, half, obstacles) if shop else _waste_mounts(point, street, half))
        radius = float(dnp.norm(np.asarray(half)))
        for q, yaw, axis, outward in candidates:
            if not geotiles.box_owns(box, *q) or dnp.norm(q-point) > MAX_SHIFT_M:
                continue
            if any(dnp.norm(q-prev) < radius+PROP_REACH.get(kind, .85)
                   for kind, prev in used):
                continue
            probes = _samples(q, axis, outward, half, PASSAGE_M if shop else 0.)
            if shop:
                lift = _walk_lift(q, probes, walk_bounds(), square_bounds)
                if lift is None or any(not surface().clear(p, .12) or not obstacles.clear(p, .09) for p in probes):
                    continue
            else:
                lift = 0.
                if any(not paved_walks().clear(p, .12) for p in probes) or site is not None and not _within_site(probes, site):
                    continue
            z = fits(frame, elev, q, yaw, half, surface(), obstacles)
            if z is None:
                continue
            footprint = _samples(q, axis, outward, half) if shop else probes
            lat, lon, _ = frame.enu_to_geodetic(footprint[:, 0], footprint[:, 1], np.zeros(len(footprint)))
            if any(code != 'FR' for code in countries_at(np.column_stack((lat, lon)))):
                continue
            seen.add(ident)
            accepted.append((family, point))
            used.append((group, q))
            result.append([group, round(float(q[0]), 2), round(float(q[1]), 2), round(z+lift, 2),
                           round(yaw, 1) % 360., 1., height, .15])
            break
    return result


def rows(frame, box, md, elev, roads, obstacles=None, occupied=(), *, walks=(), countries_at=None):
    """One small set per terrace and the photographed bottle bank, on clear ground."""
    from worldprops import _Once

    streets = [row for row in roads if row[1].kind in ('paved', 'cobble') and row[1].cls not in ('motorway', 'trunk')]
    if not streets:
        return []
    nearby = []
    for ident, (lat, lon), style in REVIEWED:
        point = np.asarray(frame.geodetic_to_enu(lat, lon, 0.))[:2]
        nearby.append((ident, point, style, False))
    urban = any(row[1].urban for row in streets)
    service_roads = any(row[1].cls == 'service' for row in streets)
    venues, squares, shops, waste = (_mapped_sites(frame, md, box, urban, service_roads, bool(walks))
                                    if md is not None else ((), (), (), ()))
    refused = [point for _, point, state in venues if state == 'no']
    nearby.extend((ident, point, CAFE, False) for ident, point, state in venues if state == 'yes')
    if squares:
        nearby.extend((ident, point, CAFE, True) for ident, point, state in venues
                      if not state and not any(dnp.norm(point-p) < 3.5 for p in refused))
    nearby = [item for item in nearby if _near(box, item[1])]
    shops = [item for item in shops if geotiles.box_owns(box, *item[1])]
    waste = [item for item in waste if geotiles.box_owns(box, *item[1])]
    if not (nearby or shops or waste):
        return []
    closest = _road_lookup(streets)
    surface = _Once(lambda: pavement(roads))
    used = [(r[0], np.asarray(r[1:3])) for r in occupied if isinstance(r[0], str)]
    result, seen, terraces = [], set(), []
    # Exact reviewed sites take precedence, then mapped infrastructure, then
    # the OSM POI supplement. Compare site centres before relocating a model.
    inferred_count = 0
    for ident, point, (group, height, pad, half), inferred in nearby:
        if inferred and inferred_count >= MAX_INFERRED:
            continue
        if ident in seen or (group == CAFE[0] and any(dnp.norm(point-p) < 3.5 for p in terraces)):
            continue
        hit = closest(*point)
        if hit is None:
            if group != CAFE[0]:
                continue
            # A mapped terrace can sit beyond the car park or forecourt.
            # Place at its source centre only, with no inferred road setback.
            yaw, candidates = 0., (point,)
        else:
            cx, cy, tx, ty, half_road = hit
            along, cross = np.array([tx, ty]), np.array([-ty, tx])
            centre = np.array([cx, cy])
            local = point-centre
            lateral = float(dnp.matmul(local, cross))
            if abs(lateral) < .5:
                continue
            away = cross * math.copysign(1., lateral)
            yaw = math.degrees(dmath.atan2(-away[1], -away[0]))+90.
            if group == CAFE[0]:
                # A square can extend past a road endpoint. Use the road for
                # orientation without pulling the terrace along to that end.
                centre += along*float(dnp.matmul(local, along))
            minimum = half_road+pad
            setback = max(minimum, abs(lateral))
            setbacks = (setback,)
            if group == CAFE[0] and setback > minimum:
                # An amenity point often sits inside the venue. Try its public
                # frontage on the same side of the road and close to the pin.
                setbacks += tuple(sorted({max(minimum, setback-d) for d in (1.1, 2.2, 3.4, 4.8, 6.1)}, reverse=True))
            candidates = (centre+away*offset+along*shift for offset in setbacks for shift in (0., -2.3, 2.3, -4.2, 4.2))
        for q in candidates:
            if (dnp.norm(q-point) > MAX_SHIFT_M or (inferred and not _on_square(q, squares))
                    or any(dnp.norm(q-p) < (3.3 if kind == group else 1.55) for kind, p in used)):
                continue
            z = fits(frame, elev, q, yaw, half, surface(), obstacles)
            if z is None:
                continue
            seen.add(ident)
            if group == CAFE[0]:
                terraces.append(point)
            used.append((group, q))
            if geotiles.box_owns(box, *q):
                inferred_count += inferred
                result.append([group, round(float(q[0]), 2), round(float(q[1]), 2), round(z, 2),
                               round(yaw, 1) % 360., 1., height, .15])
            break
    if shops or waste:
        result.extend(_site_rows(frame, box, elev, streets, closest, squares, walks, shops, waste,
                                 surface, obstacles, used, countries_at))
    return result

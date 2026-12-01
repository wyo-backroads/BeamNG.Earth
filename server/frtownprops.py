"""Small French town models on mapped furniture sites and verified terraces."""

import math

import numpy as np

import dmath
import dnp
import geotiles


SIGNATURE = 'fr-town-props-2'
MODELS = {
    'recyclebin': ('fr_bottle_bank', 1.72, 1.28, (.90, .82)),
    'bikestand': ('fr_cycle_rack', 1.18, .92, (1.04, .45)),
}
CAFE = ('fr_cafe_set', 2.48, 2.62, (1.16, 1.16))

# One bottle bank is visible in the Hénoville reference near the mapped stop.
# The two Calais cafés have verified outdoor seating.
REVIEWED = (
    ('henoville-glass-bank', (50.5233615, 1.9601315), MODELS['recyclebin']),
    ('calais-cafe-de-la-tour', (50.9591717, 1.8487765), CAFE),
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


def _terraces(frame, box, layers):
    """Read only explicit outdoor seating from the supplied map layers."""
    import shelters
    import mapgeom

    for feats in layers:
        classes = feats.attrs.get('class')
        if classes is None:
            continue
        candidates = np.flatnonzero(np.isin(classes, ('outdoor_seating', 'cafe', 'restaurant', 'pub', 'amenity')))
        if not len(candidates):
            continue
        bounds = feats.boxes(frame)[candidates]
        nearby = (np.all(bounds[:, :2] <= np.asarray(box[2:])+10., axis=1)
                  & np.all(bounds[:, 2:] >= np.asarray(box[:2])-10., axis=1))
        for i in candidates[nearby]:
            kind = str(classes[i])
            tags = shelters._tags(feats, int(i))
            if (kind == 'outdoor_seating' or tags.get('leisure') == 'outdoor_seating'
                    or tags.get('outdoor_seating') == 'yes' and (kind in ('cafe', 'restaurant', 'pub')
                       or tags.get('amenity') in ('cafe', 'restaurant', 'pub'))):
                if (tags.get('access') in ('no', 'private') or tags.get('indoor') == 'yes'
                        or feats.kind[i] not in (mapgeom.POINT, mapgeom.POLYGON)):
                    continue
                point = shelters._spot(feats, frame, int(i))
                if point is not None:
                    yield str(feats.ids[i]), np.asarray(point), CAFE


def _mapped_terraces(frame, md, box, urban):
    import areaprops

    keys = areaprops._keys_of(frame, box)
    batches = []
    if urban:
        batches.append(areaprops._layers(md, keys, 'infrastructure'))
    ready = getattr(getattr(md, 'picnic_osm', None), 'terrace_cells', None)
    if ready is not None:
        # Use the same POI columns and requests already made by the picnic
        # scenery pass. Explicit outdoor seating also exists beside rural roads.
        batches.append(ready(keys))
    for layers in batches:
        yield from sorted(_terraces(frame, box, layers), key=lambda item: item[0])


def rows(frame, box, md, elev, roads, obstacles=None, occupied=()):
    """One small set per terrace and the photographed bottle bank, on clear ground."""
    from shelters import _closest

    streets = [row for row in roads if row[1].kind in ('paved', 'cobble') and row[1].cls not in ('motorway', 'trunk')]
    if not streets:
        return []
    x0, y0, x1, y1 = box
    nearby = []
    reviewed = {site[0] for site in REVIEWED}
    for ident, (lat, lon), style in REVIEWED:
        point = np.asarray(frame.geodetic_to_enu(lat, lon, 0.))[:2]
        nearby.append((ident, point, style))
    if md is not None:
        nearby.extend(_mapped_terraces(frame, md, box, any(row[1].urban for row in streets)))
    nearby = [item for item in nearby if x0-10. <= item[1][0] < x1+10. and y0-10. <= item[1][1] < y1+10.]
    if not nearby:
        return []
    surface = pavement(roads)
    used = [(r[0], np.asarray(r[1:3])) for r in occupied if isinstance(r[0], str)]
    result, seen, terraces = [], set(), []
    # Exact reviewed sites take precedence, then mapped infrastructure, then
    # the OSM POI supplement. Compare site centres before relocating a model.
    for ident, point, (group, height, pad, half) in nearby:
        if ident in seen or (group == CAFE[0] and any(dnp.norm(point-p) < 3.5 for p in terraces)):
            continue
        seen.add(ident)
        if group == CAFE[0]:
            terraces.append(point)
        hit = _closest(streets, *point)
        if hit is None:
            if ident in reviewed or group != CAFE[0]:
                continue
            # A mapped terrace can sit beyond the car park or forecourt.
            # Place at its source centre only, with no inferred road setback.
            yaw, candidates = 0., (point,)
        else:
            cx, cy, tx, ty, half_road = hit
            along, cross = np.array([tx, ty]), np.array([-ty, tx])
            centre = np.array([cx, cy])
            lateral = float(dnp.matmul(point-centre, cross))
            if abs(lateral) < .5:
                continue
            away = cross * math.copysign(1., lateral)
            yaw = math.degrees(dmath.atan2(-away[1], -away[0]))+90.
            setback = max(half_road+pad, abs(lateral))
            candidates = (centre+away*setback+along*shift for shift in (0., -2.3, 2.3, -4.2, 4.2))
        for q in candidates:
            if dnp.norm(q-point) > 7. or any(dnp.norm(q-p) < (3.3 if kind == group else 1.55)
                                             for kind, p in used):
                continue
            z = fits(frame, elev, q, yaw, half, surface, obstacles)
            if z is None:
                continue
            used.append((group, q))
            if geotiles.box_owns(box, *q):
                result.append([group, round(float(q[0]), 2), round(float(q[1]), 2), round(z, 2),
                               round(yaw, 1) % 360., 1., height, .15])
            break
    return result

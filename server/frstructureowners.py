"""French specialized structures. Resolve ownership before the building mesh and collision split.

Use the same footprint tests on all building streams. A claim identifies what replaces a
shell, not authority to remove anything else nearby. Keep a compact audit record only on
request. Geometry tests use buildings' native oriented boxes and point-in-ring predicates.
"""
from dataclasses import dataclass
import numpy as np

import dnp
import mapgeom


@dataclass(frozen=True)
class Claim:
    kind: str
    generator: str
    xy: tuple
    aliases: tuple
    replaced: tuple
    support: tuple
    seat: str
    collision: str
    lods: tuple = ('near', 'far', 'skyline')


def linked_parts(layers, ids):
    """The same index used by _PartsOf. Do not suppress siblings of a matched *part*."""
    import buildings
    if not ids:
        return frozenset()
    related = set(ids)
    for layer in layers:
        if layer is None or 'building_id' not in layer.attrs:
            continue
        index = buildings._parts_index(layer)
        for ident in ids:
            related.update(str(layer.ids[i]) for i in index.get(ident, ()))
    return frozenset(related)


def _attr(f, i, name, default=''):
    col = f.attrs.get(name)
    if col is None or col[i] is None:
        return default
    return col[i]


def number(f, i, name):
    try:
        return float(_attr(f, i, name, np.nan))
    except (ValueError, TypeError):
        return np.nan


def _box(ring):
    import buildings
    if len(ring) < 3 or not np.isfinite(ring).all() or abs(buildings._area2(ring)) < 1.:
        return None
    return buildings.oriented_box(ring)


GENERIC = ('', 'building', 'yes', 'unknown')


def water_match(layer, i, tags, point, height, ring, outline):
    """Tower centre already inside. A round cadastral shell can have *no* height,
    or storeys inferred from a survey. An ordinary box still needs stronger evidence."""
    import buildings
    cls = str(_attr(layer, i, 'class'))
    if _attr(layer, i, '_bdtopo_business', False):
        cls = ''
    if (cls == 'water_tower' or tags.get('man_made') == 'water_tower'
            or tags.get('building') == 'water_tower'):
        return True
    if cls not in GENERIC + ('tower', 'service') or any(
            tags.get(k) for k in ('amenity', 'shop', 'office', 'pump', 'pumping_station', 'power')):
        return False
    if tags.get('man_made') not in ('', None, 'tower'):
        return False
    bounds = _box(ring)
    if bounds is None:
        return False
    centre, _, a, b = bounds
    if not 1. <= b <= a <= 14. or dnp.hypot(*(centre - point)) > min(2., .40 * b):
        return False
    if outline is not None:
        # A second polygon trace of the same tank, even with a different source height.
        twin = _box(outline)
        if twin is not None and .8 <= a/twin[2] <= 1.25 and .8 <= b/twin[3] <= 1.25:
            return True
    if len(ring) >= 8 and b >= .78 * a and .65 <= abs(buildings._area2(ring))/(8*a*b) <= .89:
        radii = dnp.hypot(*(ring - centre).T)
        return float(np.ptp(radii)) <= .30 * a
    return (not tags and cls in GENERIC and height >= 15.
            and abs(number(layer, i, 'height') - height) <= .1
            and not np.isfinite(number(layer, i, 'num_floors')))


def toll_aliases(layers, roofs, candidates, verified, claims):
    """Check aligned copies and elevated cross-lane shells against a confirmed canopy.
    Offices, customer facilities, genuine bridges and unrelated adjoining wings remain."""
    import buildings
    ids = set()
    for ident, roof in roofs:
        bounds = _box(roof)
        if bounds is None:
            continue
        c, axis, a, b = bounds
        pts = [p for p in verified if buildings._inside(roof, p)]
        aliases = {ident}
        for key, ring, elevated in candidates:
            if key == ident:
                continue
            box = _box(ring)
            if box is None:
                continue
            q, along, length, width = box
            if abs(dnp.dot(axis, along)) < .92 and a > 1.3*b:
                continue
            delta = q - c
            same = (abs(dnp.dot(delta, axis)) < .22*a and abs(dnp.dot(delta, [-axis[1], axis[0]])) < .25*b
                    and .8*a <= length <= 1.2*a and .7*b <= width <= 1.3*b)
            cross = [dnp.dot(np.subtract(p, c), axis) for p in pts if buildings._inside(ring, p)]
            if same or (elevated and length >= .75*a and len(cross) > 1 and max(cross) - min(cross) > 4.):
                aliases.add(key)
        ids.update(aliases)
        if claims is not None:
            claims.append(Claim('toll_canopy', 'frtollsites', tuple(c), (ident,),
                                tuple(sorted(linked_parts(layers, aliases))), tuple(map(tuple, roof)),
                                'toll lane surface', 'specialized site or supported open canopy'))
    return linked_parts(layers, ids)


def _pylon_axes(frame, infrastructure):
    """A *point* support on the mapped centreline of a suspension or stayed span.
    Polygon supports can be the actual cable saddles (bridgetypes.mapped_towers)
    and are deliberately not inferred duplicates."""
    import worldprops as wp
    points, routes = {}, {}
    for f in infrastructure:
        if f is None or 'class' not in f.attrs or 'tags' not in f.attrs:
            continue
        cls = wp._cls(f)
        for i in np.flatnonzero((cls == 'bridge_support') & (f.kind == mapgeom.POINT)):
            if wp._tags_of(f, i).get('bridge:support') != 'pylon':
                continue
            xy = wp._ring_xy(f, i, frame)
            if xy is not None and wp._french_water(*wp._ll(frame, *xy[0])):
                points[str(f.ids[i])] = xy[0]
    if not points:
        return
    for f in infrastructure:
        if f is None or 'class' not in f.attrs or 'tags' not in f.attrs:
            continue
        for i in np.flatnonzero((wp._cls(f) == 'bridge') & (f.kind == mapgeom.LINE)):
            if wp._tags_of(f, i).get('bridge:structure') not in ('cable-stayed', 'suspension'):
                continue
            xy = wp._ring_xy(f, i, frame)
            if xy is not None and len(xy) > 1:
                routes[str(f.ids[i])] = xy
    for ident, point in sorted(points.items()):
        for route, xy in sorted(routes.items()):
            d = dnp.hypot(*(xy - point).T)
            j = int(np.argmin(d))
            if d[j] > 1.:
                continue
            vec = xy[min(j + 1, len(xy) - 1)] - xy[max(j - 1, 0)]
            length = dnp.hypot(*vec)
            if length > 1.:
                yield ident, route, point, vec / length
                break


def pylons(frame, layers, infrastructure, claims):
    """Only matching tall twin footings flanking the same mapped pylon station."""
    import worldprops as wp
    ids = set()
    for station, route, point, axis in _pylon_axes(frame, infrastructure):
        x, y = point
        legs = {}
        for f in layers:
            if f is None or 'height' not in f.attrs:
                continue
            bounds = f.boxes(frame)
            for i in np.flatnonzero((f.kind == mapgeom.POLYGON) & (bounds[:, 0] <= x+38.) & (bounds[:, 2] >= x-38.)
                                    & (bounds[:, 1] <= y+38.) & (bounds[:, 3] >= y-38.)):
                h = number(f, i, 'height')
                if (not h >= 35. or np.isfinite(number(f, i, 'num_floors'))
                        or str(_attr(f, i, 'class')) not in GENERIC + ('service', 'tower', 'bridge_support')):
                    continue
                ring = wp._ring_xy(f, i, frame)
                box = _box(ring) if ring is not None else None
                if box is None:
                    continue
                c, _, a, b = box
                if not 1. <= b <= a <= min(18., h / 6.) or abs(dnp.dot(c - point, axis)) > max(3., .65*a):
                    continue
                side = dnp.dot(c - point, [-axis[1], axis[0]])
                if 3. <= abs(side) <= 38.:
                    legs[str(f.ids[i])] = (side, h, a, b, ring)
        for left, (l, h, a, b, ring) in sorted(legs.items()):
            for right, (r, h2, a2, b2, other) in sorted(legs.items()):
                if (l < 0. < r and abs(l+r) <= 12. and abs(h-h2) < h*.10
                        and abs(a-a2) < a*.30 and abs(b-b2) < b*.30):
                    if claims is not None and not {left, right} <= ids:
                        claims.append(Claim('bridge_pylon', 'bridgetypes', tuple(point), (station, route),
                                            tuple(sorted(linked_parts(layers, {left, right}))),
                                            tuple(map(tuple, np.vstack((ring, other)))),
                                            'bridge support', 'bridge structure'))
                    ids.update((left, right))
    return linked_parts(layers, ids)


def tank_match(frame, origin, ring, other):
    """A mapped tank can be classed as a tank by *both* inventories. Consume the
    matching infrastructure record only for the same French vessel footprint."""
    import worldprops
    a, b = _box(ring), _box(other)
    if a is None or b is None or not (.8 <= a[2]/b[2] <= 1.25 and .8 <= a[3]/b[3] <= 1.25):
        return False
    if dnp.hypot(*(a[0] - b[0])) > min(2., .25*b[3]):
        return False
    return worldprops._french_water(*worldprops._ll(frame, *(a[0] + origin)))


def emitted_claims(frame, box, cells, items):
    """Audit adapters for specialists which transform their footprint in place.
    These already own collision and LOD selection in tile_buildings. This avoids
    re-running the landmark, gallery and tank planners or masking their own input."""
    import buildings
    import worldprops as wp
    for spec, _, _ in items:
        if spec.cls in ('tank', 'cooling_tower'):
            kind, generator, seat = 'industrial_tank', 'buildings', 'industrial pad'
        elif spec.fr_arques or spec.fr_fourviere or spec.fr_landmark or spec.fr_historic:
            kind, generator, seat = 'landmark', 'buildings', 'landmark foundation'
        elif spec.fr_service and set(spec.fr_service.uses) & {'gallery', 'lobby'}:
            kind, generator, seat = 'service_gallery', 'frairepont', 'motorway clearance'
        else:
            continue
        ring = spec.ring + np.asarray(box[:2])
        point = ring.mean(0)
        aliases = set()
        for cell in cells:
            for layer in ('buildings', 'building_parts', 'infrastructure'):
                f = cell.layers.get(layer)
                if f is None:
                    continue
                bb = f.boxes(frame)
                for i in np.flatnonzero((f.kind == mapgeom.POLYGON) & (bb[:, :2] <= point).all(1)
                                        & (bb[:, 2:] >= point).all(1)):
                    if layer == 'infrastructure' and _attr(f, i, 'class') not in buildings.TANK_INFRA:
                        continue
                    xy = wp._ring_xy(f, i, frame)
                    if xy is not None and len(xy) >= 3 and buildings._inside(xy, point):
                        aliases.update(wp._water_ids(f, i))
        yield Claim(kind, generator, tuple(point), tuple(sorted(aliases)), (), tuple(map(tuple, ring)), seat,
                    'specialized building mesh')


class TollGround:
    """Guard anonymous, unmeasured shells around a mapped toll. The exact same
    ownership and support checks run before both detailed and distant meshes.
    A building retained here stays in its measured position, never on a roof."""

    def __init__(self, frame, origin, crossings, roofs, carriageways, bridges, decks, water):
        import signplacement

        self.frame = frame
        self.origin = np.asarray(origin, float)
        self.crossings = np.asarray(crossings, float).reshape(-1, 2) - self.origin
        self.water = water or ()
        lines = [(3.5, xy) for xy in bridges or ()]
        lines.extend((max(3.5, float(d[2])/2.) if len(d) > 2 else 3.5, d[0]) for d in decks or ())
        if carriageways is not None:
            seg, half = carriageways
            lines.extend((w, line.reshape(2, 2)) for line, w in zip(seg, half))
        self.blocked = signplacement.pavement(lines, roofs)

    def rejects(self, ring, layer, i, attrs, elev):
        import buildings
        import fast
        import signplacement

        if (str(attrs.get('class') or '') not in GENERIC or attrs.get('name')
                or attrs.get('_fr_aire') or attrs.get('_parts_drawn') or attrs.get('has_parts')
                or number(layer, i, 'min_height') > .5 or number(layer, i, 'level') > 0.
                or number(layer, i, 'min_floor') > 0. or np.isfinite(number(layer, i, 'num_floors'))
                or np.isfinite(number(layer, i, 'height')) or _attr(layer, i, 'is_underground', False)):
            return False
        lo, hi = ring.min(0), ring.max(0)
        if not np.any(((self.crossings >= lo - 85.) & (self.crossings <= hi + 85.)).all(axis=1)):
            return False
        if not self.blocked.clear_polygon(ring, .45):
            return True
        for shore, holes in self.water:
            if signplacement.Context([shore]).clear_polygon(ring, .25):
                continue
            # A dry island inside a water polygon can support its own building.
            if not any(all(signplacement.inside(p, hole) for p in ring) for hole in holes):
                return True
        probes = fast._ef.ground_probes(ring, 1.)
        if not len(probes):
            return True
        z, = buildings._ground_up(self.frame, *self.origin, elev, [probes])
        if not np.isfinite(z).all():
            return True
        # A long service building can legitimately follow a smooth grade.
        # Reject abrupt retaining steps and pits independently of total rise.
        plane = np.column_stack((probes - probes.mean(0), np.ones(len(z))))
        coeff, _, rank, _ = dnp.lstsq(plane, z)
        return (rank != 3 or dnp.hypot(*coeff[:2]) > .35
                or np.max(np.abs(z - dnp.matmul(plane, coeff))) > 1.6)


def toll_ground(frame, box, layers, skip, carriageways, bridges, decks, water):
    """Build only on tiles with verified toll members. Skip all typed and
    intentionally elevated buildings in the caller, including service bridges."""
    import buildings

    points, _ = buildings._stock_toll_points(frame, box)
    crossings = [p for p, member in points if member]
    if not crossings:
        return None
    roofs = []
    for layer in layers:
        if layer is None or not skip:
            continue
        for i, ident in enumerate(layer.ids):
            if ident in skip or str(ident) in skip:
                for part in layer.parts(i):
                    if part and len(part[0]) >= 3:
                        roofs.append(np.column_stack(mapgeom.enu_xy(layer, frame, part[0])) - box[:2])
    return TollGround(frame, box[:2], crossings, roofs, carriageways, bridges, decks, water)

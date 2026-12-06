"""Outdoor sports surfaces and equipment fitted to mapped playing areas."""
from dataclasses import dataclass

import numpy as np

import mapgeom
import polygon


TURF = 'bne_sports_turf'
TURF_DARK = 'bne_sports_turf_dark'
COURT = 'bne_sports_court'
PAVED = 'bne_sports_paved'
CLAY = 'bne_sports_clay'
TRACK = 'bne_sports_track'
SAND = 'bne_sports_sand'
PAINT = 'bne_sports_line'
SURFACE_STEP = 4.
MARK_STEP = 2.


@dataclass
class Field:
    sport: str
    tags: dict
    outer: np.ndarray
    holes: tuple
    centre: np.ndarray
    axis: np.ndarray
    layout: object
    material: str
    circuit: tuple | None = None

    def world(self, points):
        axis = self.axis
        return np.asarray(points) @ np.array((axis, (-axis[1], axis[0]))) + self.centre


def _surface(sport, surface):
    tokens = str(surface or '').casefold().split(';')
    for token in tokens:
        if token in {'grass', 'artificial_turf', 'artificial_grass', 'turf'}:
            return TURF
        if token in {'sand', 'fine_gravel'}:
            return SAND
        if token in {'clay', 'cinder', 'dirt', 'earth'}:
            return CLAY
        if token in {'asphalt', 'concrete', 'paved', 'paving_stones'}:
            return PAVED
        if token in {'tartan', 'rubber'} and sport == 'athletics':
            return TRACK
    if sport == 'athletics':
        return TRACK
    if sport == 'beachvolleyball':
        return SAND
    if sport in {'tennis', 'basketball', 'futsal', 'volleyball', 'handball', 'pickleball', 'padel'}:
        return COURT
    return TURF


def _inside(field, points):
    valid = polygon.contains_points(field.outer, points)
    for hole in field.holes:
        valid &= ~polygon.contains_points(hole, points)
    return valid


def _field(sport, surface, tags, part, is_line):
    import buildings
    import sportlayouts
    import sportssource

    source = np.asarray(part[0], np.float64)
    if len(source) < 2 or not np.isfinite(source).all():
        return None
    if len(source) == 2 and is_line:
        delta = source[1] - source[0]
        length = np.linalg.norm(delta)
        if length < 18.:
            return None
        centre, axis, a, b = source.mean(0), delta / length, length / 2., 0.
    else:
        centre, axis, a, b = buildings.oriented_box(source)
    if axis[0] < -1.e-7 or (abs(axis[0]) < 1.e-7 and axis[1] < 0.):
        axis = -axis
    length, width = 2. * a, 2. * b
    straight = sport == 'athletics' and width < 18. and length > 2.7 * width
    if is_line:
        if sport != 'athletics' or length < 18.:
            return None
        track_width = sportssource.line_width(tags)
        endpoint_gap = np.linalg.norm(source[-1] - source[0])
        if endpoint_gap < 3. and width > 18.:
            return _circuit_field(sport, surface, tags, source, centre, axis, track_width)
        elif width <= max(3., length * .10):
            width = track_width
            straight = True
            outer = np.array([[-a, -width / 2.], [a, -width / 2.], [a, width / 2.], [-a, width / 2.]])
        else:
            return None
        outline = outer @ np.array((axis, (-axis[1], axis[0]))) + centre
        holes = ()
    else:
        if len(source) < 3 or width < 3.:
            return None
        outline = source
        holes = tuple(np.asarray(r, np.float64) for r in part[1:] if len(r) >= 3)
    field = Field(sport, tags, outline, holes, centre, axis, None, _surface(sport, surface))
    for scale in (1., .92, .82, .72):
        inset = min(.45, width * .12) if sport == 'athletics' else .75
        layout = sportlayouts.layout(sport, (length - inset) * scale, (width - inset) * scale, straight=straight)
        if layout is None:
            break
        marks = [p.points for p in layout.lines]
        if not marks or _inside(field, field.world(np.concatenate(marks))).mean() >= .94:
            field.layout = layout
            break
    return field


def _offset(points, distance):
    from roads import offset_polyline

    if len(points) > 3 and np.linalg.norm(points[0] - points[-1]) < 1.e-6:
        buffer = np.vstack((points[-2], points, points[1]))
        return offset_polyline(buffer, distance)[1:-1]
    return offset_polyline(points, distance)


def _circuit_field(sport, surface, tags, source, centre, axis, width):
    from buildings import clean_ring
    from sportlayouts import Marking

    ring = clean_ring(source)
    if ring is None:
        return None
    ring = np.vstack((ring, ring[:1]))
    count = max(1, int(round(width / 1.22)))
    lanes = [_offset(ring, shift) for shift in np.linspace(-width / 2., width / 2., count + 1)]
    longest = np.linalg.norm(np.diff(ring, axis=0), axis=1).argmax()
    start = np.stack([(lane[longest] + lane[longest + 1]) / 2. for lane in (lanes[0], lanes[-1])])
    paint = [Marking(line, .07) for line in lanes] + [Marking(start, .09)]
    return Field(sport, tags, lanes[0], (lanes[-1],), centre, axis, None, _surface(sport, surface),
                 (lanes[-1], paint))


def fields(sites):
    """Fit each constituent pitch, without treating a whole sports complex as a court."""
    out = []
    for site in sites:
        for part in site.parts:
            field = _field(site.sport, site.surface, site.tags, part, site.geometry == mapgeom.LINE)
            if field is not None:
                out.append(field)
    return out


def _strip(left, right):
    index = np.arange(len(left) - 1)
    count = len(left)
    return np.vstack((left, right)), np.vstack((np.c_[index, index + count, index + 1],
                                              np.c_[index + 1, index + count, index + count + 1]))


def _mark(line):
    from roads import densify

    points = np.asarray(line.points, np.float64)
    if len(points) < 2:
        return None
    points = densify(points, spacing=1.25)
    left, right = _offset(points, line.width / 2.), _offset(points, -line.width / 2.)
    return _strip(left, right)


def track_infield(field):
    """The modeled infield's inner boundary, used for terrain material under a track."""
    import sportlayouts

    if field.circuit is not None:
        return field.circuit[0]
    layout = field.layout
    if layout is None or layout.shape != 'stadium' or layout.track_width <= 0.:
        return None
    diameter = layout.width - 2. * layout.track_width
    if diameter <= 2.:
        return None
    return field.world(sportlayouts.stadium(layout.length - 2. * layout.track_width, diameter))


def _bbox_overlap(points, box):
    return (points.max(0) >= box[:2]).all() and (points.min(0) <= box[2:]).all()


def _clip(points, tris, quad):
    import fast
    points, _, tris, _ = fast._ef.clip_tris_convex(
        np.ascontiguousarray(np.c_[points, np.zeros(len(points))]), np.ascontiguousarray(points),
        np.ascontiguousarray(tris, np.int64), np.ascontiguousarray(quad, np.float64))
    return points[:, :2], tris


def _piece(field, points, tris, box, material, height, step, *, width_test=False):
    import plazas

    if not len(tris) or not _bbox_overlap(points, box):
        return None
    points, tris = _clip(points, tris, _box_quad(box))
    if not len(tris):
        return None
    points, tris = plazas._subdivide(points, tris, step)
    if width_test or field.holes:
        tris = tris[_inside(field, points[tris].mean(1))]
    if not len(tris):
        return None
    used = np.unique(tris)
    remap = np.full(len(points), -1, np.int64)
    remap[used] = np.arange(len(used))
    points, tris = points[used], remap[tris]
    cross = np.diff(points[tris], axis=1)
    flip = cross[:, 0, 0] * cross[:, 1, 1] - cross[:, 0, 1] * cross[:, 1, 0] < 0.
    tris[flip] = tris[flip, ::-1]
    uv = (points - field.centre) / (3.5 if material in (TURF, TURF_DARK, CLAY) else 6.)
    return np.c_[points, np.full(len(points), height)], tris, uv, [material], np.zeros(len(tris), np.int64)


def _box_quad(box):
    x0, y0, x1, y1 = box
    return np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def _mown(field, points, tris, box, lift):
    points, tris = _clip(points, tris, _box_quad(box))
    if not len(tris):
        return
    distance = (points - field.centre) @ field.axis
    across = (points - field.centre) @ np.array((-field.axis[1], field.axis[0]))
    step = 5.5
    for strip in range(int(np.floor(distance.min() / step)), int(np.ceil(distance.max() / step))):
        border = _box_quad((strip * step, across.min() - .1, (strip + 1) * step, across.max() + .1))
        p, t = _clip(points, tris, field.world(border))
        yield _piece(field, p, t, box, TURF_DARK if strip % 2 else TURF, lift, SURFACE_STEP)


def planar(fields_in_tile, box):
    """Make an anchor-independent surface, with z storing the lift over terrain."""
    import buildings
    import plazas
    import sportlayouts

    pieces = []
    box = np.asarray(box, np.float64) + (-.5, -.5, .5, .5)
    for field in fields_in_tile:
        if not _bbox_overlap(field.outer, box):
            continue
        layout = field.layout
        inner = track_infield(field)
        track = inner is not None
        if track:
            outer = field.outer if field.circuit is not None else field.world(sportlayouts.stadium(layout.length,
                                                                                                     layout.width))
            points, tris = _strip(inner, outer)
        else:
            points = buildings.clean_ring(field.outer)
            if points is None:
                continue
            tris = buildings.triangulate(points).reshape(-1, 3)
        lift = .052 if track else .035
        if field.material == TURF and field.sport in {'soccer', 'american_football', 'rugby'}:
            pieces.extend(_mown(field, points, tris, box, lift))
        else:
            pieces.append(_piece(field, points, tris, box, field.material, lift, SURFACE_STEP, width_test=track))
        marks = field.circuit[1] if field.circuit is not None else layout.lines if layout is not None else ()
        for mark in marks:
            shape = _mark(mark)
            if shape is not None:
                points, tris = shape
                if field.circuit is None:
                    points = field.world(points)
                pieces.append(_piece(field, points, tris, box, PAINT, lift + .025,
                                     MARK_STEP, width_test=True))
    return plazas.merge_many(pieces)


def equipment(fields_in_tile, box, ground, origin, roads=(), *, collider_boxes=None):
    """Own each fixed prop by the anchor shown in its input layout."""
    import plazas
    import sportequipment
    from roads import _Segs, box_owns

    blocked = _Segs({str(i): (p, spec.width / 2.) for i, (_, spec, p, _) in enumerate(roads) if spec.width > 0.})
    meshes = []
    for field in fields_in_tile:
        if field.layout is None or not field.layout.equipment:
            continue
        items = field.layout.equipment
        points = field.world([(e['x'], e['y']) for e in items])
        owned = np.array([box_owns(box, float(p[0]), float(p[1])) for p in points])
        keep = owned & _inside(field, points) & ~blocked.near(points, 1.)
        picked = [e for e, yes in zip(items, keep) if yes]
        if picked:
            meshes.append(sportequipment.build(picked, field.world, ground, origin, collider_boxes=collider_boxes))
    return plazas.merge_many(meshes)


def draw(plan, src, frame, origin, quad, ground, cover=None):
    """Project a tile's paint onto the anchor's exact visible terrain and border."""
    import fast
    import plazas

    if plan is None:
        return None
    points, tris, uv, materials, ids = plan
    if src is not frame:
        lat, lon, _ = src.enu_to_geodetic(*points[:, :2].T, 0.)
        x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
        points = np.column_stack((x, y, points[:, 2]))
    points, uv, tris, index = fast._ef.clip_tris_convex(np.ascontiguousarray(points), np.ascontiguousarray(uv),
                                                       np.ascontiguousarray(tris), np.ascontiguousarray(quad))
    if not len(tris):
        return None
    if cover is not None and len(cover[1]):
        xyz, faces = cover[:2]
        xy = (xyz[faces, :2] + np.asarray(origin)[:2]).reshape(-1, 6)
        exposed = ~plazas._covered(xy, points[tris, :2].mean(1))
        tris, index = tris[exposed], index[exposed]
    if not len(tris):
        return None
    used = np.unique(tris)
    remap = np.full(len(points), -1, np.int64)
    remap[used] = np.arange(len(used))
    points = points[used].copy()
    points[:, 2] += ground(points[:, :2])
    return points - np.asarray(origin), remap[tris], uv[used], materials, ids[index]

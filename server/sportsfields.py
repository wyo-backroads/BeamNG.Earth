"""Outdoor sports surfaces and equipment fitted to mapped playing areas."""
from dataclasses import dataclass, replace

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
SHARED_PAINT = 'bne_sports_line_secondary'
SURFACE_STEP = 4.
MARK_STEP = 2.
COURTS = {'basketball', 'futsal', 'handball', 'volleyball', 'pickleball', 'tennis', 'padel', 'netball'}
SHARED_COURTS = COURTS - {'padel'}
SAME_GROUND_FRACTION = .55
SHARED_LAYOUT_FRACTION = .72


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
    if sport in COURTS:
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
    if sport == 'athletics' and len(holes) == 1:
        field.circuit = _mapped_circuit(outline, holes[0], tags)
        if field.circuit is not None:
            return field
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


def _open_ring(ring):
    if np.linalg.norm(ring[0] - ring[-1]) < 1.e-6:
        return ring[:-1]
    return ring


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _track_widths(inner, normal, outer):
    """Usable track width from each point on the infield's kerb to the outside edge."""
    edge = np.roll(outer, -1, axis=0) - outer
    delta = outer - inner[:, None]
    denominator = _cross(normal[:, None], edge)
    with np.errstate(divide='ignore', invalid='ignore'):
        width = _cross(delta, edge) / denominator
        along = _cross(delta, normal[:, None]) / denominator
    return np.min(np.where((width > 0.) & (along >= 0.) & (along <= 1.), width, np.inf), axis=1)


def _lane_count(tags, key, default):
    try:
        count = int(tags.get(key, default))
    except (TypeError, ValueError):
        count = default
    return min(10, max(1, count))


def _sprint_marks(closed, kerb, normal, widths, lanes, sprint, lane_width, inset):
    from sportlayouts import Marking

    edges = np.diff(closed, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    for i in np.argsort(-lengths):
        if lengths[i] < 15.:
            break
        # A source-cell seam may split a straight into collinear edges.
        axis = edges[i] / lengths[i]
        straight = np.abs(_cross(kerb - closed[i], axis)) < .15
        available = np.flatnonzero(straight & (widths > .95 * sprint * lane_width))
        groups = np.split(available, np.flatnonzero(np.diff(available) != 1) + 1)
        run = max(groups, key=len)
        if len(run) < 8:
            continue
        marks = []
        for lane in range(lanes + 1, sprint + 1):
            depth = np.minimum(widths[run] - inset, inset + lane * lane_width)
            marks.append(Marking(kerb[run] + normal[run] * depth[:, None], .065))
        return marks, int(run[-2])
    return [], None


def _mapped_circuit(outer, inner, tags):
    """Paint an athletics ring from its mapped infield instead of fitting a new oval."""
    from buildings import _area2
    from roads import densify
    from sportlayouts import Marking

    outer, inner = _open_ring(outer), _open_ring(inner)
    if len(inner) < 3 or not polygon.contains_points(outer, inner).all():
        return None
    if _area2(inner - inner[0]) < 0.:
        inner = inner[::-1]
    closed = np.vstack((inner, inner[:1]))
    kerb = densify(closed, spacing=1.5)
    outward = _offset(kerb, -1.) - kerb
    normal = outward / np.maximum(np.linalg.norm(outward, axis=1)[:, None], 1.e-9)
    widths = _track_widths(kerb, normal, outer)
    if not np.isfinite(widths).all() or np.min(widths) < .5:
        return inner, ()
    try:
        lane_width = float(tags.get('lanes:width', 1.22))
    except (TypeError, ValueError):
        lane_width = 1.22
    if not .8 <= lane_width <= 2.:
        lane_width = 1.22
    lanes = _lane_count(tags, 'lanes', round(float(np.percentile(widths, 20)) / lane_width))
    inset = .12
    usable = np.minimum(widths - 2. * inset, lanes * lane_width)
    lines = [kerb + normal * (inset + usable * (i / lanes))[:, None] for i in range(lanes + 1)]
    paint = [Marking(p, .065) for p in lines]

    # The start/finish belongs on a straight. Use the wider sprint straight
    # when the map specifies extra lanes and there's room for them.
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    station = np.r_[0., np.cumsum(np.linalg.norm(np.diff(kerb, axis=0), axis=1))]
    ends = np.r_[0., np.cumsum(lengths)]
    i = int(lengths.argmax())
    finish = int(np.argmin(np.abs(station - (ends[i] + .8 * lengths[i]))))
    sprint = _lane_count(tags, 'lanes:sprint', lanes)
    if sprint > lanes:
        extra, finish_sprint = _sprint_marks(closed, kerb, normal, widths, lanes, sprint, lane_width, inset)
        if extra:
            paint.extend(extra)
            paint.append(Marking(np.stack((lines[0][finish_sprint], extra[-1].points[-2])), .085))
            return inner, paint
    paint.append(Marking(np.stack((lines[0][finish], lines[-1][finish])), .085))
    return inner, paint


def _court_area(ring):
    from buildings import _area2

    return abs(_area2(ring - ring[0])) * .5


def _court_overlap(left, right):
    from frontage_geometry import Coverage

    lo, hi = left.min(0), left.max(0)
    if (np.minimum(hi, right.max(0)) - np.maximum(lo, right.min(0)) <= .01).any():
        return 0.
    ground = Coverage((*lo, *hi))
    ground.reserve(left)
    return sum(_court_area(piece) for piece in ground.overlaps(right))


def _shared_court(parent, child, share):
    """Fit compatible sport layouts onto their shared platform, including their fixtures."""
    from sportlayouts import Marking

    material_mismatch = parent.material != child.material and {parent.material, child.material} != {COURT, PAVED}
    if (share < SHARED_LAYOUT_FRACTION or parent.layout is None or child.layout is None
            or parent.sport not in SHARED_COURTS or child.sport not in SHARED_COURTS or material_mismatch):
        return None
    align = abs(float(parent.axis @ child.axis))
    if .14 < align < .99:
        return None

    axes = np.array((parent.axis, (-parent.axis[1], parent.axis[0])))

    def local(points):
        return (points - parent.centre) @ axes.T

    base = local(parent.outer)
    low, high = base.min(0), base.max(0)
    other = local(child.outer)
    bottom, top = np.minimum(low, other.min(0)), np.maximum(high, other.max(0))
    area = _court_area(parent.outer)
    if (np.prod(high - low) > 1.03 * area or np.prod(top - bottom) > 1.4 * area
            or np.max(np.r_[low - bottom, top - high]) > 4.):
        return None

    marks = parent.layout.lines + tuple(Marking(local(child.world(mark.points)), mark.width, SHARED_PAINT)
                                        for mark in child.layout.lines)
    gear = list(parent.layout.equipment)
    yaw = np.arctan2(child.axis[1], child.axis[0]) - np.arctan2(parent.axis[1], parent.axis[0])
    for item in child.layout.equipment:
        if not item['kind'].endswith(('_goal', '_hoop')):
            continue
        x, y = local(child.world((item['x'], item['y'])))
        if any((x - e['x']) ** 2 + (y - e['y']) ** 2 < 1.5 ** 2 for e in gear):
            continue
        gear.append(dict(item, x=float(x), y=float(y), yaw=float(item.get('yaw', 0.) + yaw)))
    outer = parent.world(_box_quad((*bottom, *top)))
    return replace(parent, outer=outer, layout=replace(parent.layout, lines=marks, equipment=tuple(gear)))


def fields(sites):
    """Select one playing surface and enclosure for each mapped hard court."""
    out, courts = [], []
    for site in sites:
        sports = (site.sport,)
        if site.sport in SHARED_COURTS:
            sports += tuple(sport for sport in getattr(site, 'sports', ()) if sport in SHARED_COURTS
                            and sport != site.sport)
        for index, part in enumerate(site.parts):
            for sport in sports:
                field = _field(sport, site.surface, site.tags, part, site.geometry == mapgeom.LINE)
                if field is None:
                    continue
                if field.sport in COURTS and not field.holes:
                    courts.append((field, _court_area(field.outer), getattr(site, 'key', ''), index))
                elif sport == site.sport:
                    out.append(field)

    # Large marked courts own a shared slab. The mapped key keeps equal candidates in the same order across anchors.
    picked = []
    for field, area, key, index in sorted(courts, key=lambda c: (c[0].layout is None, -round(c[1], 1), c[2], c[3])):
        overlaps = [(_court_overlap(parent.outer, field.outer) / max(.01, min(area, _court_area(parent.outer))), i)
                    for i, (parent, _) in enumerate(picked)]
        share, match = max(overlaps, default=(0., -1), key=lambda item: item[0])
        if share < SAME_GROUND_FRACTION:
            picked.append((field, [field]))
            continue
        parent, layouts = picked[match]
        duplicate = any(f.sport == field.sport and
                        _court_overlap(f.outer, field.outer) >= SAME_GROUND_FRACTION * min(area, _court_area(f.outer))
                        for f in layouts)
        if not duplicate and (combined := _shared_court(parent, field, share)) is not None:
            picked[match] = combined, [*layouts, field]
    return out + [field for field, _ in picked]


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
    if width_test:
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


def _surface_polygon(field):
    import buildings
    import fast

    if field.holes:
        fast.require(177, 'triangulate_holes')
        outer = np.ascontiguousarray(_open_ring(field.outer))
        holes = [np.ascontiguousarray(_open_ring(hole)) for hole in field.holes]
        points, tris = fast._ef.triangulate_holes(outer, holes)
        edges = np.diff(points[tris], axis=1)
        area = abs(buildings._area2(outer - outer[0]))
        cutouts = sum(abs(buildings._area2(hole - outer[0])) for hole in holes)
        if not np.isclose(abs(_cross(edges[:, 0], edges[:, 1]).sum()), area - cutouts, rtol=1.e-4):
            return None, None
        return points, tris
    points = buildings.clean_ring(field.outer)
    return (points, buildings.triangulate(points).reshape(-1, 3)) if points is not None else (None, None)


def planar(fields_in_tile, box):
    """Make an anchor-independent surface, with z storing the lift over terrain."""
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
        inferred = track and field.circuit is None
        if inferred:
            outer = field.world(sportlayouts.stadium(layout.length, layout.width))
            points, tris = _strip(inner, outer)
        else:
            points, tris = _surface_polygon(field)
            if points is None:
                continue
        lift = .052 if track else .035
        if field.material == TURF and field.sport in {'soccer', 'american_football', 'rugby'}:
            pieces.extend(_mown(field, points, tris, box, lift))
        else:
            pieces.append(_piece(field, points, tris, box, field.material, lift, SURFACE_STEP, width_test=inferred))
        marks = field.circuit[1] if field.circuit is not None else layout.lines if layout is not None else ()
        for mark in marks:
            shape = _mark(mark)
            if shape is not None:
                points, tris = shape
                if field.circuit is None:
                    points = field.world(points)
                pieces.append(_piece(field, points, tris, box, mark.material or PAINT,
                                     lift + (.028 if mark.material else .025),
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

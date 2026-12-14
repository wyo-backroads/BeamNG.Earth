"""French toll plaza scenery assembled from surveyed lane centres and island pads."""
from dataclasses import dataclass
import math

import numpy as np

import buildings
import dmath
import dnp
import fast
import frroadmesh
import signmesh as sm


SIGNATURE = 'fr-tolls-art-7'
READER_GAP_M = .16
FLOW_WIDTHS = {'c65a': 2.60, 'c65b': 2.60, 'c65c': 2.76, 'video': 3.16}
ROOF_CLEARANCE = 5.72
PANEL_CLEARANCE = 5.14
TOLL_OPENING_M = 4.
SLOW_TOLL_OPENING_M = 3.50
SUPPORT_HALF_M = .32
ROADSIDE_WIDTH_M = 1.72
ROADSIDE_CLEARANCE_M = 2.65
PLATE_FACE = -.017
PLATE_BACK = .008
LETTER_FACE = PLATE_FACE - sm.PRINT_GAP_M
DISTANCE_HEIGHT = .30
TITLE_HEIGHT = .38
PLATE_GAP = .035
TOLL_ISLAND_GREEN = 'bne_fr_j14_green'
TOLL_MATERIALS = {
    'roof': 'bne_fr_toll_roof',
    'fascia': 'bne_fr_toll_fascia',
    'booth': 'bne_fr_toll_booth',
    'glass': 'bne_fr_toll_glass',
    'concrete': 'bne_fr_toll_concrete',
    'orange': 'bne_fr_road_orange',
    'amber': 'bne_fr_toll_amber',
    'green': 'bne_fr_toll_green',
    'red': 'bne_fr_toll_red',
    'white_mark': 'bne_fr_toll_white_mark',
    'black_mark': 'bne_fr_toll_black_mark',
}
_MESH_FAILED = object()


@dataclass(frozen=True)
class Lane:
    x: float
    width: float
    direction: int = 1
    options: tuple = ()
    front_x: float | None = None
    passage: tuple[float, float] | None = None


@dataclass(frozen=True)
class Pad:
    x: float
    y: float
    z: float
    length: float
    width: float
    booth: bool = True
    direction: int = 1
    side: int = 0
    divider: bool = False
    opening: float = TOLL_OPENING_M


@dataclass(frozen=True)
class Foot:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class ApproachProfile:
    mode: str
    route: str = ''
    legend: str = ''
    side: str = ''
    vehicles: tuple = ()


def profile_width(profile):
    if profile.mode in FLOW_WIDTHS:
        return FLOW_WIDTHS[profile.mode]
    return 2.42 if profile.mode == 'split' else 2.25


def _palette(mesh):
    materials = list(getattr(mesh, 'materials', sm.MATERIALS))
    for name in TOLL_MATERIALS.values():
        if name not in materials:
            materials.append(name)
    mesh.materials = materials
    return {key: materials.index(name) for key, name in TOLL_MATERIALS.items()}


def mesh_detail(layer, mesh, build, *args, fallback=None, **kwargs):
    """Append one optional part, undoing partial writes if its builder raises."""
    import roadrecovery

    buffers = (mesh.p, mesh.uv, mesh.t, mesh.tm)
    sizes = tuple(map(len, buffers))
    materials = getattr(mesh, 'materials', _MESH_FAILED)
    num_materials = len(materials) if materials is not _MESH_FAILED else 0
    offset, axes = mesh.offset, mesh.axes
    result = _MESH_FAILED
    try:
        result = roadrecovery.detail(layer, build, mesh, *args, fallback=_MESH_FAILED, **kwargs)
    finally:
        if result is _MESH_FAILED:
            for buf, size in zip(buffers, sizes):
                del buf[size:]
            mesh.offset, mesh.axes = offset, axes
            if materials is _MESH_FAILED:
                if hasattr(mesh, 'materials'):
                    del mesh.materials
            else:
                if len(materials) > num_materials:
                    del materials[num_materials:]
                mesh.materials = materials
    return fallback if result is _MESH_FAILED else result


def _island_beacon(mesh, x, y, z, direction, radius):
    """A compact green J14a-style separator, baked into the existing island mesh."""
    palette = mesh.materials
    if TOLL_ISLAND_GREEN not in palette:
        palette.append(TOLL_ISLAND_GREEN)
    green = palette.index(TOLL_ISLAND_GREEN)
    white = sm.print_ink(sm.WHITE)
    peak = radius * 2.40
    top = lambda v: peak - 1.08 * abs(v)
    pose = lambda u, v, w: (x+direction*u, y+direction*v, z+w)
    angles = np.linspace(math.pi, math.tau, 13)
    rim = [(radius*dmath.cos(a), radius*dmath.sin(a)) for a in angles]
    for (a, b), (c, d) in zip(rim, rim[1:]):
        mesh.face(green, (pose(a,b,0.), pose(c,d,0.), pose(c,d,top(c)), pose(a,b,top(a))))
        pts = (pose(a,b,top(a)), pose(c,d,top(c)), pose(c,0.,top(c)), pose(a,0.,top(a)))
        if abs(b) < 1e-8:
            pts = pts[:3]
        elif abs(d) < 1e-8:
            pts = (pts[0], pts[1], pts[3])
        mesh.face(green, pts)
    mesh.face(green, [pose(u,v,0.) for u,v in rim[::-1]])
    mesh.face(green, [pose(u,0.,h) for u,h in ((radius,0.),(-radius,0.),(-radius,top(radius)),
                                              (0.,peak),(radius,top(radius)))])
    for side in (-1., 1.):
        edge = np.linspace(.16, .86, 8)
        for a, b in zip(edge, edge[1:]):
            tips = []
            for v, high in ((a,False),(b,False),(b,True),(a,True)):
                f = (v-.16)/.70
                w = radius*((1.91 if high else .55)*(1.-f)+1.30*f)
                tips.append(pose(side*radius*v, -radius*math.sqrt(1.-v*v)-.003, w))
            mesh.face(white, tips if side > 0. else tips[::-1])
    return True


def _pose(centre, travel):
    axis = np.asarray(travel, float)[:2]
    length = dnp.norm(axis)
    if length < 1e-9:
        raise ValueError('A toll plaza needs a travel direction')
    axis = axis / length
    return np.asarray(centre, float), axis, np.array([axis[1], -axis[0], 0.]), np.r_[axis, 0.]


def _extent(lanes, supports, width, *, canopy=False):
    envelopes = [(min(l.x, l.front_x), max(l.x, l.front_x)) if canopy and l.front_x is not None else (l.x, l.x)
                 for l in lanes]
    left = min(span[0] - lane.width / 2 for span, lane in zip(envelopes, lanes))
    right = max(span[1] + lane.width / 2 for span, lane in zip(envelopes, lanes))
    overhang = .23 if width else 1.05
    left = min((left - overhang, *(f.x - .36 for f in supports)))
    right = max((right + overhang, *(f.x + .36 for f in supports)))
    return (min(left, -width / 2), max(right, width / 2)) if width else (left, right)


def _across_clear(x, half, lanes, opening=float('inf')):
    return all(abs(x - lane.x) >= half + min(lane.width, opening) / 2 for lane in lanes)


def _pad_usable(pad, lanes):
    if pad.width < .40 or pad.length < 1.4:
        return False
    opening = max(SLOW_TOLL_OPENING_M, pad.opening) if pad.divider else float('inf')
    corridors = (lane.passage or (lane.x, min(lane.width, opening)) for lane in lanes)
    return all(abs(x - pad.x) >= (pad.width + width) / 2. for x, width in corridors)


def _feet(lanes, supports, datum, max_y):
    safe = [f for f in supports if abs(f.y) <= max_y and _across_clear(f.x, SUPPORT_HALF_M, lanes)
            and np.isfinite((f.x, f.y, f.z)).all() and -2. <= f.z - datum <= 2.]
    if not safe or max(f.x for f in safe) - min(f.x for f in safe) < 1.:
        return ()
    return safe


def _roof(mesh, colors, left, right, depth, style):
    """A shallow raised roof and fascia. The underside clears the widest vehicle."""
    count = max(4 if style == 'wave' else 1, min(24, int((right - left) / 2.35)))
    y = depth / 2
    # The shallow crown rises across the middle of the canopy.
    samples = []
    for i, x in enumerate(np.linspace(left, right, count + 1)):
        wave = .39 * (1. - dmath.cos(math.tau * i / count)) if style == 'wave' else 0.
        underside = ROOF_CLEARANCE + .14 * wave
        samples.append((float(x), underside, underside + .87 + wave))
    for i, ((a, za, ta), (b, zb, tb)) in enumerate(zip(samples, samples[1:])):
        if i:
            # Sheet joints divide the existing roof surface without raising its silhouette.
            seam = min(.038, (b-a)*.12)
            tz = ta + (tb-ta) * (seam/(b-a))
            mesh.face(colors['fascia'], [(a, -y, ta), (a+seam, -y, tz), (a+seam, y, tz), (a, y, ta)])
            ar, tar = a+seam, tz
        else:
            ar, tar = a, ta
        mesh.face(colors['roof'], [(ar, -y, tar), (b, -y, tb), (b, y, tb), (ar, y, tar)])
        mesh.face(colors['booth'], [(a, y, za), (b, y, zb), (b, -y, zb), (a, -y, za)])
        for side in (-1, 1):
            edge = y * side
            bands = ((za, zb, za + .16, zb + .16, 'booth'),
                     (za + .16, zb + .16, za + .32, zb + .32, 'fascia'),
                     (za + .32, zb + .32, za + .365, zb + .365, 'roof'),
                     (za + .365, zb + .365, ta - .14, tb - .14, 'fascia'),
                     (ta - .14, tb - .14, ta, tb, 'booth'))
            for low_a, low_b, high_a, high_b, color in bands:
                strip = [(a, edge, low_a), (b, edge, low_b), (b, edge, high_b), (a, edge, high_a)]
                mesh.face(colors[color], strip if side < 0 else strip[::-1])
    for side, (x, bottom, top) in enumerate((samples[0], samples[-1])):
        cap = [(x, -y, bottom), (x, -y, top), (x, y, top), (x, y, bottom)]
        mesh.face(colors['fascia'], cap[::-1] if side else cap)
    return np.asarray(samples)


def _roof_frame(mesh, colors, roof, feet, depth):
    """Paired transverse portals hold the roof, tied by longitudinal purlins."""
    for y in sorted({foot.y for foot in feet}):
        posts = sorted(foot.x for foot in feet if foot.y == y)
        if len(posts) >= 2:
            left, right = posts[0] - .19, posts[-1] + .19
            mesh.box(colors['roof'], ((left + right) / 2, y, ROOF_CLEARANCE - .09),
                     ((right - left) / 2, .16, .12))
    for x in sorted({foot.x for foot in feet}):
        soffit = float(dnp.interp(x, roof[:, 0], roof[:, 1]))
        mesh.box(colors['roof'], (x, 0., soffit - .085), (.12, depth / 2 - .08, .105))


def _column(mesh, colors, x, y, ground_z, ceiling):
    if ground_z + 1.0 < ceiling:
        # The footing crosses the terrain datum, including the graded tile's small offsets.
        mesh.box(colors['concrete'], (x, y, ground_z - .29), (SUPPORT_HALF_M, .36, .49))
        beam_base = ground_z + .10
        mesh.box(colors['roof'], (x, y, beam_base + .025), (.22, .25, .035))
        mesh.box(colors['booth'], (x, y, (beam_base + ceiling) / 2), (.16, .18, (ceiling - beam_base) / 2))
        mesh.box(colors['fascia'], (x, y, beam_base + .13), (.18, .20, .10))
        mesh.box(colors['fascia'], (x, y, ceiling - .13), (.23, .24, .11))
        mesh.box(colors['roof'], (x+.075, y+.203, (beam_base+ceiling)/2.), (.039, .041, (ceiling-beam_base)/2.-.07))


def _booth_details(mesh, colors, x, y, base, bw, bl, direction, side):
    """Frame the booth's service window and rear maintenance door within the pad."""
    # A shelf and two split-window rails sit flush against the tinted booth glazing.
    service = x + side*(bw-.025)
    mesh.box(colors['fascia'], (service, y-.26*bl, base+1.365), (.041, bl*.52, .022))
    mesh.box(colors['booth'], (service-side*.009, y, base+1.562), (.017, bl-.075, .017))
    mesh.box(colors['booth'], (service-side*.009, y-.62*bl, base+1.731), (.017, .020, .172))
    access = y + direction*(bl-.009)
    door = min(.29, bw*.77)
    # The shadow line outlines the lower door leaf. The upper inset stays on
    # the glazing plane and the slim jamb ties the two portions together.
    mesh.box(colors['fascia'], (x, access, base+.76), (door, .012, .35))
    mesh.box(colors['booth'], (x, access+direction*.013, base+.76), (door-.021, .010, .318))
    for side in (-1., 1.):
        mesh.box(colors['fascia'], (x+side*(door-.014), access, base+1.52), (.014, .013, .365))
    mesh.box(colors['fascia'], (x+door*.63, access+direction*.027, base+.99), (.048, .012, .016))


def _island(mesh, colors, pad, datum):
    """Chamfered concrete island, compact glazed booth, and payment terminal."""
    x, y, base = pad.x, pad.y, pad.z - datum
    hw, hl = pad.width / 2, pad.length / 2
    chamfer = min(.62, hl * .23)
    outline = [(-hw * .55, -hl), (hw * .55, -hl), (hw, -hl + chamfer), (hw, hl - chamfer),
               (hw * .55, hl), (-hw * .55, hl), (-hw, hl - chamfer), (-hw, -hl + chamfer)]
    top = [(x + dx, y + dy, base + .18) for dx, dy in outline]
    bottom = [(px, py, base - .09) for px, py, _ in top]
    mesh.face(colors['concrete'], top)
    mesh.face(colors['concrete'], bottom[::-1])
    for i, a in enumerate(top):
        j = (i + 1) % len(top)
        mesh.face(colors['concrete'], [bottom[i], bottom[j], top[j], a])

    marker = pad.divider and pad.booth and pad.width >= .90 and pad.length >= 3.6
    for dy in (-hl + chamfer, hl - chamfer):
        if marker and dy*pad.direction < 0.:
            if mesh_detail('toll island beacon', mesh, _island_beacon, x, y-pad.direction*(hl-.40),
                           base+.176, pad.direction, min(.24, hw*.49)):
                continue
        mesh.box(colors['fascia'], (x, y + dy, base + .49), (.08, .085, .31))
        mesh.box(sm.YELLOW, (x, y + dy, base + .68), (.082, .087, .040))
    if not pad.booth or pad.width < .90 or pad.length < 3.6:
        return

    bw, bl = min(hw - .065, .76), min(hl - .85, 1.52)
    mesh.box(colors['fascia'], (x, y, base + .29), (bw, bl, .12))
    mesh.box(colors['booth'], (x, y, base + .76), (bw - .012, bl - .018, .39))
    mesh.box(colors['glass'], (x, y, base + 1.63), (bw - .039, bl - .034, .495))
    for sx in (-1, 1):
        for offset in (-bl + .030, bl - .030):
            mesh.box(colors['booth'], (x + sx * (bw - .029), y + offset, base + 1.61), (.043, .045, .53))
        mesh.box(colors['booth'], (x + sx * (bw - .023), y + .34 * bl, base + 1.61), (.028, .033, .51))
    mesh.box(colors['fascia'], (x, y, base + 1.145), (bw + .012, bl + .025, .039))
    mesh.box(colors['fascia'], (x, y, base + 2.12), (min(hw, bw + .055), bl + .075, .044))
    mesh.box(colors['booth'], (x, y, base + 2.221), (min(hw, bw + .10), bl + .13, .065))
    terminal_y = y - pad.direction * (bl + min(.28, (hl - bl) * .32))
    side = pad.side or pad.direction
    _booth_details(mesh, colors, x, y, base, bw, bl, pad.direction, side)
    terminal_x = x + side * (hw - .26)
    mesh.box(colors['fascia'], (terminal_x, terminal_y, base + .62), (.10, .13, .47))
    mesh.box(colors['booth'], (terminal_x, terminal_y, base + 1.13), (.17, .19, .21))
    mesh.box(colors['fascia'], (terminal_x + side * .166, terminal_y, base + 1.19), (.016, .135, .118))
    mesh.box(colors['glass'], (terminal_x + side * .179, terminal_y, base + 1.22), (.009, .082, .049))
    mesh.box(colors['white_mark'], (terminal_x+side*.179, terminal_y, base+1.126), (.006, .040, .008))


# Each pictogram is a flat colour region in the plane of the plate.
TELEPEAGE = [(-.66, .19), (-.30, .19), (-.30, .71), (.04, .71), (.04, .19), (.62, .19), (.62, -.09),
             (.04, -.09), (.04, -.37), (.17, -.48), (.55, -.48), (.55, -.71),
             (.07, -.71), (-.18, -.59), (-.30, -.39), (-.30, -.09), (-.66, -.09)]
ARROW = [(-.74, -.03), (-.24, -.03), (-.24, .71), (.24, .71), (.24, -.03), (.74, -.03), (0., -.75)]
CROSS = [(-.72, -.46), (-.46, -.72), (0., -.26), (.46, -.72), (.72, -.46), (.26, 0.),
         (.72, .46), (.46, .72), (0., .26), (-.46, .72), (-.72, .46), (-.26, 0.)]
CAR = [(-.81, -.37), (.80, -.37), (.80, -.03), (.62, .15), (.43, .49), (-.28, .49),
       (-.56, .14), (-.74, .03), (-.81, -.09)]
TRUCK = [(-.85, -.36), (.87, -.36), (.87, .04), (.68, .36), (.32, .36), (.32, .60), (-.85, .60)]


@dataclass(frozen=True)
class _Paint:
    material: int
    ring: np.ndarray
    fills: tuple = ()


def _shape(outline, x, z, radius, angle=0.):
    c, s = dmath.cos(angle), dmath.sin(angle)
    return np.array([(x + radius * (c*u - s*v), z + radius * (s*u + c*v)) for u, v in outline])


def _rect(x, z, half_w, half_h):
    return np.array([(x - half_w, z - half_h), (x + half_w, z - half_h),
                     (x + half_w, z + half_h), (x - half_w, z + half_h)])


def _disc(x, z, radius):
    return np.array([(x + radius * dmath.cos(a), z + radius * dmath.sin(a))
                     for a in np.linspace(0., math.tau, 16, endpoint=False)])


def _paint(mesh, layer):
    ring = np.ascontiguousarray(layer.ring, dtype=np.float64)
    if layer.fills:
        fast.require(177, 'triangulate_holes')
        points, triangles = fast._ef.triangulate_holes(ring, [p.ring for p in layer.fills])
    else:
        points = ring if buildings._area2(ring) > 0 else ring[::-1]
        triangles = buildings.triangulate(points)
    for tri in triangles:
        mesh.face(layer.material, [(x, PLATE_FACE, z) for x, z in points[tri]])
    for part in layer.fills:
        _paint(mesh, part)


def _plate(mesh, width, height, centre, field, artwork=()):
    """One thin shell and a single partitioned, opaque artwork plane."""
    r = .037
    mesh.panel_body(width, height, centre, r, face_y=PLATE_FACE, back_y=PLATE_BACK, close_front=False)
    outside, trim, inside = [frroadmesh._outline(width - 2 * gap, height - 2 * gap, centre, max(.004, r - gap))
                             for gap in (0., .013, .029)]
    edge = sm.BLACK if field == sm.WHITE else sm.WHITE
    for outer, inner, material in ((outside, trim, field), (trim, inside, edge)):
        for i, a in enumerate(outer):
            j = (i + 1) % len(outer)
            mesh.face(material, [(x, PLATE_FACE, z) for x, z in (a, outer[j], inner[j], inner[i])])
    _paint(mesh, _Paint(field, np.asarray(inside), tuple(artwork)))


def _lane_signal(mesh, colors, x, z):
    outer = _rect(x, z, .21, .24)
    front = [(px, PLATE_FACE, pz) for px, pz in outer]
    back = [(px, .122, pz) for px, pz in outer]
    mesh.face(colors['fascia'], back[::-1])
    for i, point in enumerate(front):
        j = (i + 1) % len(front)
        mesh.face(colors['fascia'], (point, back[i], back[j], front[j]))
    arrow = _symbol(colors, 'arrow', x, z, .175, sm.BLACK)
    _paint(mesh, _Paint(sm.BLACK, outer, arrow))
    mesh.box(colors['fascia'], (x / 2, .085, z), (x / 2, .022, .045))


def _card(white, field, x, z, radius):
    # The background cutout inside the card leaves its outer frame and fills in its chip and stripe.
    outer = _rect(x, z, radius * .74, radius * .51)
    slot = _rect(x, z, radius * .65, radius * .42)
    band = _Paint(white, _rect(x, z + radius * .14, radius * .58, radius * .085))
    chip = _Paint(white, _rect(x - radius * .34, z - radius * .15, radius * .12, radius * .093))
    return _Paint(white, outer, (_Paint(field, slot, (band, chip)),))


def _symbol(colors, key, x, z, radius, field, *, advance=False):
    white, black = colors['white_mark'], colors['black_mark']
    if key == 'telepeage':
        ink = black if field == colors['orange'] else colors['amber']
        return (_Paint(ink, _shape(TELEPEAGE, x, z, radius)),)
    if key in ('arrow', 'down', 'left', 'right'):
        angle = {'left': -math.pi / 4, 'right': math.pi / 4}.get(key, 0.)
        return (_Paint(white if advance else colors['green'], _shape(ARROW, x, z, radius, angle)),)
    if key == 'closed':
        return (_Paint(colors['red'], _shape(CROSS, x, z, radius)),)
    if key == 'card':
        return (_card(white, field, x, z, radius),)
    if key == 'cash':
        note = _rect(x - radius * .28, z + radius * .16, radius * .57, radius * .36)
        mark = _Paint(black, _disc(x - radius * .26, z + radius * .16, radius * .15))
        coin = _disc(x + radius * .63, z - radius * .28, radius * .29)
        return _Paint(white, note, (mark,)), _Paint(white, coin)
    if key in ('car', 'truck'):
        body = _Paint(white, _shape(CAR if key == 'car' else TRUCK, x, z, radius))
        wheels = [_Paint(white, _disc(x + side * radius * .50, z - radius * .55, radius * .15)) for side in (-1, 1)]
        return (body, *wheels)
    if key == '30':
        white_disc = _Paint(white, _disc(x, z, radius * .62))
        return (_Paint(colors['red'], _disc(x, z, radius * .80), (white_disc,)),)
    return ()


def _sign(mesh, colors, lane, *, advance=False):
    options = tuple(dict.fromkeys(lane.options))
    if not options:
        return False
    if advance:
        width = min(lane.width - .24, max(1.18, len(options) * .60))
        height, bottom, field = 1.21, PANEL_CLEARANCE + .10, sm.BLUE
        title = None
    else:
        width = min(lane.width - .24, max(1.15, len(options) * .64))
        height, bottom, field = .97, PANEL_CLEARANCE, sm.BLACK
        title = {('telepeage',): ('RÉSERVÉE', None), ('card',): ('Cartes', 'Cards'),
                 ('cash',): ('Espèces', 'Cash')}.get(options)
        if title:
            field = colors['orange'] if options == ('telepeage',) else sm.BLUE
    if width < .6:
        return False
    centre = bottom + height / 2
    space = (width - .12) / len(options)
    radius = min(.26 if title else .36, space * .46)
    z = centre - (.13 if title and not title[1] else .22 if title else 0.)
    symbols = [((i + .5) * space - (width - .12) / 2, key) for i, key in enumerate(options)]
    artwork = [part for x, key in symbols for part in _symbol(colors, key, x, z, radius, field, advance=advance)]
    _plate(mesh, width, height, centre, field, artwork)
    if not advance:
        mesh.box(colors['fascia'], (0., .065, centre), (width / 2 - .025, .060, height / 2 - .025))
        # A payment-only panel can share its housing with a separate illuminated open-lane arrow.
        if set(options) <= {'telepeage', 'card', 'cash', 'car', 'truck', '30'}:
            x = width / 2 + .28
            if x + .21 < lane.width / 2 - .08:
                _lane_signal(mesh, colors, x, centre)
    if title and title[1]:
        frroadmesh.lettering(mesh, title[0], centre + .24, .18, width - .16, white=True, mixed=True, face_y=PLATE_FACE)
        frroadmesh.lettering(mesh, title[1], centre + .05, .125, width - .14, white=True, mixed=True, face_y=PLATE_FACE)
    elif title:
        frroadmesh.lettering(mesh, title[0], centre + .23, .15, width - .15, face_y=PLATE_FACE)
    for x, key in symbols:
        if key == '30':
            frroadmesh.lettering(mesh, '30', z, radius * .66, radius * 1.02, x=x, face_y=PLATE_FACE)
    return True


# A solid PÉAGE legend prevents even the two-millimetre text offset on the most common plaque.
_E = [(0, 0), (.69, 0), (.69, .17), (.19, .17), (.19, .43), (.58, .43), (.58, .60), (.19, .60),
      (.19, .83), (.69, .83), (.69, 1), (0, 1)]
_P = [(0, 0), (.19, 0), (.19, .40), (.50, .40), (.69, .51), (.75, .65), (.75, .81), (.68, .93),
      (.53, 1), (0, 1)]
_A = [(0, 0), (.19, 0), (.269, .24), (.54, .24), (.62, 0), (.82, 0), (.51, 1), (.31, 1)]
_G = [(0, .19), (.17, 0), (.61, 0), (.76, .17), (.76, .52), (.43, .52), (.43, .35), (.58, .35),
      (.58, .23), (.52, .17), (.25, .17), (.18, .24), (.18, .76), (.25, .83), (.52, .83), (.61, .73),
      (.75, .82), (.61, 1), (.17, 1), (0, .81)]


def _peage(z, width, ink, background):
    start = -2.10
    h = min(.205, width / 5.)
    outlines = [(_P, .75, _rect(.37, .70, .17, .112)),
                (_E, .69, None), (_A, .82, np.array([[.32, .41], [.49, .41], [.406, .72]])),
                (_G, .76, None), (_E, .69, None)]
    for i, (ring, advance, hole) in enumerate(outlines):
        x, bottom = start * h, z - .59 * h
        inset = (_Paint(background, _shape(hole, x, bottom, h)),) if hole is not None else ()
        yield _Paint(ink, _shape(ring, x, bottom, h), inset)
        if i == 1:
            yield _Paint(ink, _shape([(.26, 1.065), (.42, 1.065), (.61, 1.22), (.38, 1.22)], x, bottom, h))
        start += advance + .13


def _name_plate(mesh, colors, name, z, width):
    marks = tuple(_peage(z, width, colors['white_mark'], sm.BLUE)) if name.strip().upper() == 'PÉAGE' else ()
    _plate(mesh, width, TITLE_HEIGHT, z, sm.BLUE, marks)
    if not marks:
        frroadmesh.lettering(mesh, name, z, .194, width - .20, white=True, face_y=PLATE_FACE)


def _distance_plate(mesh, z, width, distance_m):
    text = f'{distance_m:,}'.replace(',', ' ') + ' m'
    width = min(1.30, width * .88)
    _plate(mesh, width, DISTANCE_HEIGHT, z, sm.WHITE)
    frroadmesh.lettering(mesh, text, z, .17, width - .14, mixed=True, face_y=PLATE_FACE)


def _payment_profile(mesh, colors, profile, z, width, height):
    white = colors['white_mark']
    symbols = ('telepeage', *profile.vehicles)
    marks = []
    for i, key in enumerate(symbols):
        x, block_z = (i-(len(symbols)-1)/2)*.50, z-height/2+.27
        field = sm.BLACK if key == 'telepeage' else sm.BLUE
        icon = _symbol(colors, key, x, block_z, .19, field, advance=True)
        tile = _Paint(field, _rect(x, block_z, .196, .194), icon)
        marks.append(_Paint(white, _rect(x, block_z, .213, .210), (tile,)))
    _plate(mesh, width, height, z, sm.BLUE, marks)
    start = z+height/2-.23
    frroadmesh.lettering(mesh, 'Télépéage', start, .255, width-.24, white=True, mixed=True, face_y=PLATE_FACE)
    if profile.mode == 'stopless':
        frroadmesh.lettering(mesh, 'sans arrêt', start-.32, .235, width-.24,
                            white=True, mixed=True, face_y=PLATE_FACE)


def _split_profile(mesh, colors, profile, z, width):
    # Both paths lead to the same toll plaza; the fork is the division round its island.
    path = ((-.057,-.70),(.057,-.70),(.057,-.49),(.55,-.26),(.55,.01),(.43,.01),
            (.43,-.19),(0.,-.39),(-.43,-.19),(-.43,.01),(-.55,.01),(-.55,-.26),(-.057,-.49))
    marks = [_Paint(colors['white_mark'], np.asarray([(x,z+h) for x,h in path]))]
    for x in (-.49, .49):
        arrow = _symbol(colors, 'arrow', x, z+.13, .078, sm.BLACK)
        marks.append(_Paint(sm.BLACK, _rect(x, z+.13, .133, .086), arrow))
    if profile.route:
        marks.append(_Paint(sm.RED, _rect(0., z+.72, .30, .124)))
    _plate(mesh, width, 1.82, z, sm.BLUE, marks)
    if profile.route:
        frroadmesh.lettering(mesh, profile.route, z+.72, .15, .50, white=True, face_y=PLATE_FACE)
    frroadmesh.lettering(mesh, profile.legend, z+.43, .19, width-.22, white=True, face_y=PLATE_FACE)


def _flow_profile(mesh, colors, profile, width):
    """IISR 5, art. 74-1 and annex (C65). Operator identities are plain type, not logos."""
    base = ROADSIDE_CLEARANCE_M

    def text(label, up, height, *, white=True, x=0., limit=None):
        frroadmesh.lettering(mesh, label, base + up, height, limit or width - .26,
                             white=white, mixed=True, x=x, face_y=PLATE_FACE)

    if profile.mode == 'video':
        field = _Paint(sm.WHITE, _rect(1.13, base + .46, .38, .40))
        _plate(mesh, width, .92, base + .46, sm.BLUE, (field,))
        for line, up in zip(('pour votre sécurité', 'autoroute sous', 'vidéo-surveillance'), (.72, .46, .20)):
            text(line, up, .175, x=-.40, limit=2.05)
        text(profile.legend, .46, .155, white=False, x=1.13, limit=.65)
        return [base + .46]
    if profile.mode == 'c65c':
        _plate(mesh, width, 1.12, base + .56, sm.BLUE)
        text('pensez à payer', .79, .30)
        text('votre péage', .35, .30)
        return [base + .56]

    first = profile.mode == 'c65a'
    site, local = (1.85, 1.14) if first else (1.14, .43)
    panels = [_Paint(sm.WHITE, _rect(0., base + up, width * .39, .30)) for up in (site, local)]
    if first:
        badge = _symbol(colors, 'telepeage', 0., base + .43, .26, sm.BLACK)
        tile = _Paint(sm.BLACK, _rect(0., base + .43, .285, .285), badge)
        panels.append(_Paint(sm.WHITE, _rect(0., base + .43, width * .39, .30), (tile,)))
    height = site + 1.35
    # Feed vertically aligned holes bottom-up so the polygon bridges do
    # not cross intermediate registers during native triangulation.
    _plate(mesh, width, height, base + height / 2., sm.BLUE, panels[::-1])
    text('paiement' if first else 'payez le péage', site + 1., .247)
    text('péage flux libre' if first else 'sous 72 heures', site + .60, .247)
    text(profile.legend, site, .265, white=False, limit=width * .73)
    text('nirio', local, .30, white=False)
    return [base + .43, base + height - .46]


def _roadside_profile(mesh, colors, profile, width, distance_m):
    """Draw the source-qualified registers and return their attachment heights."""
    if profile.mode in FLOW_WIDTHS:
        return _flow_profile(mesh, colors, profile, width)
    z, heights = ROADSIDE_CLEARANCE_M, []
    if distance_m is not None:
        at = z+DISTANCE_HEIGHT/2
        _distance_plate(mesh, at, width, distance_m)
        heights.append(at)
        z += DISTANCE_HEIGHT + PLATE_GAP
    if profile.mode == 'split' or profile.side:
        at = z+TITLE_HEIGHT/2
        if profile.mode == 'split':
            _name_plate(mesh, colors, 'PÉAGE', at, width)
        else:
            _plate(mesh, width, TITLE_HEIGHT, at, sm.BLUE)
            direction = 'Voies de gauche' if profile.side == 'left' else 'Voies de droite'
            frroadmesh.lettering(mesh, direction, at, .20, width-.18, white=True, mixed=True, face_y=PLATE_FACE)
        heights.append(at)
        z += TITLE_HEIGHT + PLATE_GAP
    height = {'split': 1.82, 'stopless': 1.20, 'telepeage': .90}[profile.mode]
    at = z+height/2
    if profile.mode == 'split':
        _split_profile(mesh, colors, profile, at, width)
    else:
        _payment_profile(mesh, colors, profile, at, width, height)
    heights.append(at)
    return heights


def _roadside_advance(mesh, centre, travel, supports, width, name, distance_m, profile):
    if len(supports) != 1 or not name:
        return False
    foot, = supports
    if not np.isfinite((foot.x, foot.y, foot.z)).all():
        return False
    position, axis, right, forward = _pose(centre, travel)
    position = position + right * foot.x + forward * foot.y
    position[2] = max(position[2], foot.z)
    ground = foot.z - position[2]
    colors = _palette(mesh)
    mesh.transform(position, axis)
    if profile is not None:
        heights = _roadside_profile(mesh, colors, profile, width, distance_m)
    else:
        distance_z = ROADSIDE_CLEARANCE_M + DISTANCE_HEIGHT / 2
        title_z = ROADSIDE_CLEARANCE_M + TITLE_HEIGHT / 2
        if distance_m is not None:
            title_z += DISTANCE_HEIGHT + PLATE_GAP
            _distance_plate(mesh, distance_z, width, distance_m)
        _name_plate(mesh, colors, name, title_z, width)
        heights = (distance_z, title_z) if distance_m is not None else (title_z,)
    # The post and clamps stop at the plates' rear skins.
    bottom, top = ground-.22, max(heights)+.06
    mesh.box(sm.METAL, (0., .090, (bottom+top)/2), (.067, .065, (top-bottom)/2))
    for z in heights:
        mesh.box(sm.METAL, (0., .044, z), (.09, .037, .066))
    mesh.box(colors['concrete'], (0., .090, ground-.08), (.22, .22, .19))
    return True


def _canopy_lane(mesh, colors, lane, front, axis):
    mesh.transform(front, axis * lane.direction)
    if _sign(mesh, colors, lane):
        mesh.box(colors['fascia'], (0., .025, ROOF_CLEARANCE + .235), (.072, .023, .112))


def draw(mesh, centre, travel, lanes, pads=(), *, width=None, depth=9., style='wave', name='', supports=(),
         existing_roof=False):
    """Draw a toll canopy with lane signs and booths on verified pads (absolute z).

    `lanes` and `pads` use local x right of travel and y along travel. Centre z
    is the highest road height under the roof. Supports are verified planting
    points. An existing mapped roof of unknown height keeps only the independent
    islands. Return False when there is no usable structure.
    """
    lanes = tuple(lanes)
    if not lanes:
        return False
    position, axis, right, forward = _pose(centre, travel)
    depth = max(5., float(depth))
    feet = _feet(lanes, supports, position[2], depth / 2 - .24)
    islands = [p for p in pads if _pad_usable(p, lanes)]
    if not (islands if existing_roof else feet):
        return False
    colors = _palette(mesh)
    mesh.transform(position, axis)
    for pad in islands:
        _island(mesh, colors, pad, position[2])
    if existing_roof:
        return True

    left, right_x = _extent(lanes, feet, width, canopy=True)
    roof = _roof(mesh, colors, left, right_x, depth, style)
    _roof_frame(mesh, colors, roof, feet, depth)
    for foot in feet:
        underside = float(dnp.interp(foot.x, roof[:, 0], roof[:, 1]))
        _column(mesh, colors, foot.x, foot.y, foot.z - position[2], underside + .038)
    for lane in lanes:
        soffit = float(dnp.interp(lane.x, roof[:, 0], roof[:, 1]))
        mesh.box(colors['fascia'], (lane.x, 0., soffit - .027), (.15, .52, .045))
        mesh.box(colors['white_mark'], (lane.x, 0., soffit - .073), (.11, .45, .011))
    # A surveyed roof may survive an unsafe fit. Do not advertise an
    # operational lane through a shelter with no usable collection equipment.
    if not any(p.booth and p.width >= .90 and p.length >= 3.6 for p in islands):
        return True
    if name:
        def titles(mesh):
            title_z = ROOF_CLEARANCE + .55
            w = min(right_x - left - .40, max(1.46, sm.measure(name, 'l1')[0] * .24 + .30))
            for direction in sorted({lane.direction for lane in lanes}):
                fascia = position - direction * forward * (depth / 2 + PLATE_BACK - .002)
                mesh.transform(fascia, axis * direction)
                _name_plate(mesh, colors, name, title_z, w)

        mesh_detail('toll canopy nameplates', mesh, titles)
    for lane in lanes:
        x = lane.x if lane.front_x is None else lane.front_x
        front = position + right * x - lane.direction * forward * (depth / 2 + .031)
        mesh_detail('toll canopy lane sign', mesh, _canopy_lane, colors, lane, front, axis)
    return True


def draw_free_flow(mesh, centre, travel, lanes, supports, payment):
    """Keep all readers below their sign and above the highest pavement under the span."""
    position, axis, right, forward = _pose(centre, travel)
    lanes = tuple(lanes)
    feet = _feet(lanes, supports, position[2], .55)
    if len(feet) != 2 or not lanes:
        return False
    left, end = sorted(f.x for f in feet)
    if any(l.direction not in (-1, 1) or not left < l.x < end for l in lanes):
        return False
    colors = _palette(mesh)
    mesh.transform(position, axis)
    # Keep the original 5.94 m underside even for a two-line payment board.
    # Both sensor heads sit under the same full-height plate envelope. The
    # hanger is behind the plate, entirely clear of the printed front plane.
    height = 1.05 if payment else .61
    half_head = .13
    reader_z = ROOF_CLEARANCE + .22 + half_head
    head_top = reader_z + half_head
    z = head_top + READER_GAP_M + height / 2.
    mesh.box(sm.METAL, ((left + end) / 2., 0., z), ((end - left) / 2. + .25, .32, .26))
    for foot in feet:
        _column(mesh, colors, foot.x, 0., foot.z - position[2], z + .03)
    for lane in lanes:
        mesh.transform(position + right * lane.x, axis * lane.direction)
        hanger = z - .26 - head_top
        mesh.box(sm.METAL, (0., -.11, head_top + hanger / 2.), (.055, .07, hanger / 2.))
        mesh.box(colors['roof'], (0., -.11, reader_z), (.26, .28, half_head))
        mesh.box(colors['glass'], (0., -.40, reader_z), (.17, .015, .08))
        mesh.box(sm.METAL, (.31, -.09, reader_z), (.05, .04, .04))
        mesh.box(sm.METAL, (.46, -.09, head_top - .10), (.10, .17, .10))
    for direction in (1, -1):
        facing = [lane.x for lane in lanes if lane.direction == direction]
        if not facing:
            continue
        x = (min(facing) + max(facing)) / 2.
        width = min(5.7, 2. * min(x - left, end - x) - .35)
        mesh.transform(position + right * x - forward * (.37 * direction), axis * direction)
        for side in (-1., 1.):
            mesh.box(sm.METAL, (side * width * .28, .029, z), (.065, .021, .07))
        _plate(mesh, width, height, z, sm.BLUE)
        frroadmesh.lettering(mesh, 'PÉAGE FLUX LIBRE', z + (.21 if payment else 0.), .29,
                             width - .28, white=True, face_y=PLATE_FACE)
        if payment:
            frroadmesh.lettering(mesh, payment, z - .22, .235, width - .28, white=True, face_y=PLATE_FACE)
    return True


def draw_advance(mesh, centre, travel, lanes, *, width=None, supports=(), name='', roadside=False, distance_m=None,
                 profile=None):
    """Blue payment and vehicle-class boards on an independently placed advance gantry."""
    if roadside:
        return _roadside_advance(mesh, centre, travel, supports, width or ROADSIDE_WIDTH_M, name, distance_m, profile)
    lanes = tuple(lanes)
    if not lanes or not (name or any(l.options for l in lanes)):
        return False
    position, axis, right, forward = _pose(centre, travel)
    feet = _feet(lanes, supports, position[2], .55)
    if not feet:
        return False
    colors = _palette(mesh)
    left, right_x = _extent(lanes, feet, width)
    mesh.transform(position, axis)
    beam_z = PANEL_CLEARANCE + 1.32
    mesh.box(sm.METAL, ((left + right_x) / 2, 0., beam_z), ((right_x - left) / 2, .14, .14))
    for foot in feet:
        _column(mesh, colors, foot.x, foot.y, foot.z - position[2], beam_z + .045)
        if abs(foot.y) > .075:
            mesh.box(sm.METAL, (foot.x, foot.y / 2, beam_z), (.125, abs(foot.y) / 2 + .105, .105))
    for lane in lanes:
        mesh.transform(position + right * lane.x - .166 * lane.direction * forward, axis * lane.direction)
        if _sign(mesh, colors, lane, advance=True):
            mesh.box(sm.METAL, (0., .024, beam_z - .068), (.066, .021, .050))
    if name:
        w = min(right_x - left - .40, max(1.4, sm.measure(name, 'l1')[0] * .24 + .30))
        distance_z = beam_z + .024 + DISTANCE_HEIGHT / 2
        title_z = (beam_z + .214 if distance_m is None
                   else distance_z + (TITLE_HEIGHT + DISTANCE_HEIGHT) / 2 + PLATE_GAP)
        support_top = title_z + .02
        support_base = beam_z + .024
        for direction in sorted({lane.direction for lane in lanes}):
            point = position + right * ((left + right_x) / 2) - .166 * direction * forward
            mesh.transform(point, axis * direction)
            _name_plate(mesh, colors, name, title_z, w)
            if distance_m is not None:
                _distance_plate(mesh, distance_z, w, distance_m)
            for x in (-w * .31, w * .31):
                mesh.box(sm.METAL, (x, .024, (support_base + support_top) / 2),
                         (.063, .021, (support_top - support_base) / 2))
    return True

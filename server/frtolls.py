"""French toll plaza scenery assembled from surveyed lane centres and island pads."""
from dataclasses import dataclass
import math

import numpy as np

import buildings
import dmath
import dnp
import frroadmesh
import signmesh as sm


SIGNATURE = 'fr-tolls-art-1'
ROOF_CLEARANCE = 5.72
PANEL_CLEARANCE = 5.14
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


@dataclass(frozen=True)
class Lane:
    x: float
    width: float
    direction: int = 1
    options: tuple = ()


@dataclass(frozen=True)
class Pad:
    x: float
    y: float
    z: float
    length: float
    width: float
    booth: bool = True


@dataclass(frozen=True)
class Foot:
    x: float
    y: float
    z: float


def _palette(mesh):
    materials = list(getattr(mesh, 'materials', sm.MATERIALS))
    for name in TOLL_MATERIALS.values():
        if name not in materials:
            materials.append(name)
    mesh.materials = materials
    return {key: materials.index(name) for key, name in TOLL_MATERIALS.items()}


def _pose(centre, travel):
    axis = np.asarray(travel, float)[:2]
    length = dnp.norm(axis)
    if length < 1e-9:
        raise ValueError('A toll plaza needs a travel direction')
    axis = axis / length
    return np.asarray(centre, float), axis, np.array([axis[1], -axis[0], 0.]), np.r_[axis, 0.]


def _extent(lanes, supports, width):
    left = min(l.x - l.width / 2 for l in lanes)
    right = max(l.x + l.width / 2 for l in lanes)
    overhang = .23 if width else 1.05
    left = min((left - overhang, *(f.x - .36 for f in supports)))
    right = max((right + overhang, *(f.x + .36 for f in supports)))
    return (min(left, -width / 2), max(right, width / 2)) if width else (left, right)


def _across_clear(x, half, lanes):
    return all(abs(x - lane.x) >= half + lane.width / 2 for lane in lanes)


def _feet(lanes, supports, datum, max_y):
    safe = [f for f in supports if abs(f.y) <= max_y and _across_clear(f.x, .32, lanes)
            and np.isfinite((f.x, f.y, f.z)).all() and -2. <= f.z - datum <= 2.]
    if not safe or max(f.x for f in safe) - min(f.x for f in safe) < 1.:
        return ()
    return safe


def _roof(mesh, colors, left, right, depth, style):
    """A shallow raised roof and fascia. The underside clears the widest vehicle."""
    count = max(4, min(24, int((right - left) / 2.35))) if style == 'wave' else 1
    y = depth / 2
    # The shallow crown rises across the middle of the canopy.
    samples = []
    for i, x in enumerate(np.linspace(left, right, count + 1)):
        wave = .39 * (1. - dmath.cos(math.tau * i / count)) if style == 'wave' else 0.
        underside = ROOF_CLEARANCE + .14 * wave
        samples.append((float(x), underside, underside + .61 + wave))
    for (a, za, ta), (b, zb, tb) in zip(samples, samples[1:]):
        mesh.face(colors['roof'], [(a, -y, ta), (b, -y, tb), (b, y, tb), (a, y, ta)])
        mesh.face(colors['booth'], [(a, y, za), (b, y, zb), (b, -y, zb), (a, -y, za)])
        for side in (-1, 1):
            edge = y * side
            front = [(a, edge, za + .13), (b, edge, zb + .13), (b, edge, tb), (a, edge, ta)]
            strip = [(a, edge, za), (b, edge, zb), (b, edge, zb + .13), (a, edge, za + .13)]
            mesh.face(colors['fascia'], front if side < 0 else front[::-1])
            mesh.face(colors['booth'], strip if side < 0 else strip[::-1])
    for side, (x, bottom, top) in enumerate((samples[0], samples[-1])):
        cap = [(x, -y, bottom), (x, -y, top), (x, y, top), (x, y, bottom)]
        mesh.face(colors['fascia'], cap[::-1] if side else cap)


def _column(mesh, colors, x, y, ground_z, ceiling=ROOF_CLEARANCE + .22):
    if ground_z + 1.0 < ceiling:
        mesh.box(colors['concrete'], (x, y, ground_z + .09), (.32, .36, .15))
        mesh.box(colors['booth'], (x, y, (ground_z + ceiling) / 2), (.16, .19, (ceiling - ground_z) / 2))
        mesh.box(colors['fascia'], (x, y, ceiling - .31), (.23, .28, .30))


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

    for dy in (-hl + chamfer, hl - chamfer):
        mesh.box(colors['fascia'], (x, y + dy, base + .49), (.08, .085, .31))
        mesh.box(sm.YELLOW, (x, y + dy, base + .68), (.082, .087, .040))
    if not pad.booth or pad.width < .90 or pad.length < 3.6:
        return

    bw, bl = min(.84 * hw, .73), min(hl - .85, 1.52)
    mesh.box(colors['booth'], (x, y, base + .66), (bw, bl, .48))
    mesh.box(colors['glass'], (x, y, base + 1.64), (bw - .016, bl - .016, .50))
    for sx in (-1, 1):
        for offset in (-bl + .022, bl - .022):
            mesh.box(colors['booth'], (x + sx * (bw - .022), y + offset, base + 1.59), (.035, .035, .58))
        mesh.box(colors['fascia'], (x + sx * (bw - .013), y + .42 * bl, base + 1.61), (.020, .028, .50))
    mesh.box(colors['booth'], (x, y, base + 2.21), (min(hw, bw + .12), bl + .14, .15))
    mesh.box(colors['fascia'], (x, y, base + .98), (bw + .01, bl + .018, .043))
    terminal_y = y - bl - min(.28, (hl - bl) * .32)
    mesh.box(colors['fascia'], (x, terminal_y, base + .62), (.15, .16, .47))
    mesh.box(colors['booth'], (x, terminal_y, base + 1.11), (.21, .22, .20))


# Each pictogram has its own opaque front face slightly ahead of its enclosure.
TELEPEAGE = [(-.66, .19), (-.30, .19), (-.30, .71), (.04, .71), (.04, .19), (.62, .19), (.62, -.09),
             (.04, -.09), (.04, -.37), (.17, -.48), (.55, -.48), (.55, -.71),
             (.07, -.71), (-.18, -.59), (-.30, -.39), (-.30, -.09), (-.66, -.09)]
ARROW = [(-.74, -.03), (-.24, -.03), (-.24, .71), (.24, .71), (.24, -.03), (.74, -.03), (0., -.75)]
CROSS = [(-.72, -.46), (-.46, -.72), (0., -.26), (.46, -.72), (.72, -.46), (.26, 0.),
         (.72, .46), (.46, .72), (0., .26), (-.46, .72), (-.72, .46), (-.26, 0.)]
CAR = [(-.81, -.37), (.80, -.37), (.80, -.03), (.62, .15), (.43, .49), (-.28, .49),
       (-.56, .14), (-.74, .03), (-.81, -.09)]
TRUCK = [(-.85, -.36), (.87, -.36), (.87, .04), (.68, .36), (.32, .36), (.32, .60), (-.85, .60)]


def _face(mesh, material, outline, x, z, radius, y, angle=0.):
    c, s = dmath.cos(angle), dmath.sin(angle)
    points = np.array([(x + radius * (c*u - s*v), z + radius * (s*u + c*v)) for u, v in outline])
    if buildings._area2(points) < 0:
        points = points[::-1]
    for tri in buildings.triangulate(points):
        mesh.face(material, [(px, y, pz) for px, pz in points[tri]])


def _quad(mesh, material, x, z, half_w, half_h, y):
    mesh.face(material, [(x - half_w, y, z - half_h), (x + half_w, y, z - half_h),
                         (x + half_w, y, z + half_h), (x - half_w, y, z + half_h)])


def _disc(mesh, material, x, z, radius, y):
    mesh.face(material, [(x + radius * dmath.cos(a), y, z + radius * dmath.sin(a))
                         for a in np.linspace(0., math.tau, 20, endpoint=False)])


def _card(mesh, material, x, z, radius, y):
    """Bank-card outline, magnetic band and chip, with the field showing through."""
    for side in (-1, 1):
        _quad(mesh, material, x, z + side * radius * .43, radius * .73, radius * .065, y)
        _quad(mesh, material, x + side * radius * .675, z, radius * .055, radius * .365, y)
    _quad(mesh, material, x, z + radius * .135, radius * .64, radius * .071, y)
    _quad(mesh, material, x - radius * .34, z - radius * .13, radius * .12, radius * .09, y)


def _symbol(mesh, colors, key, x, z, radius, y, *, advance=False):
    white, black = colors['white_mark'], colors['black_mark']
    if key == 'telepeage':
        _face(mesh, colors['amber'], TELEPEAGE, x, z, radius, y)
    elif key in ('arrow', 'down', 'left', 'right'):
        angle = {'left': -math.pi / 4, 'right': math.pi / 4}.get(key, 0.)
        _face(mesh, white if advance else colors['green'], ARROW, x, z, radius, y, angle)
    elif key == 'closed':
        _face(mesh, colors['red'], CROSS, x, z, radius, y)
    elif key == 'card':
        _card(mesh, white, x, z, radius, y)
    elif key == 'cash':
        _quad(mesh, white, x - radius * .17, z + radius * .16, radius * .62, radius * .36, y)
        _disc(mesh, black, x - radius * .16, z + radius * .16, radius * .15, y - .013)
        _disc(mesh, white, x + radius * .57, z - radius * .29, radius * .30, y - .026)
    elif key in ('car', 'truck'):
        _face(mesh, white, CAR if key == 'car' else TRUCK, x, z, radius, y)
        for side in (-1, 1):
            _disc(mesh, white, x + side * radius * .50, z - radius * .55, radius * .15, y)
    elif key == '30':
        _disc(mesh, colors['red'], x, z, radius * .80, y)
        _disc(mesh, white, x, z, radius * .62, y - .02)
        mesh.text('30', z, y - .05, radius * .66, radius * 1.02, x_offset=x, font_key='l1', centre_ink=True)


def _sign(mesh, colors, lane, *, advance=False):
    options = tuple(dict.fromkeys(lane.options))
    if not options:
        return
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
        return
    centre = bottom + height / 2
    frroadmesh.board(mesh, width, height, centre, field, edge=sm.WHITE, r=.037)
    if title and title[1]:
        mesh.text(title[0], centre + .24, -.11, .18, width - .16, white=True, uppercase=False,
                  font_key='din', centre_ink=True)
        mesh.text(title[1], centre + .05, -.11, .125, width - .14, white=True, uppercase=False,
                  font_key='din', centre_ink=True)
    elif title:
        mesh.text(title[0], centre + .23, -.11, .15, width - .15, font_key='l1', centre_ink=True)
        _face(mesh, colors['black_mark'], TELEPEAGE, 0., centre - .13, .26, -.11)
        return
    space = (width - .12) / len(options)
    for i, key in enumerate(options):
        x = (i + .5) * space - (width - .12) / 2
        _symbol(mesh, colors, key, x, centre - (.22 if title else 0.),
                min(.26 if title else .36, space * .46), -.11, advance=advance)


def draw(mesh, centre, travel, lanes, pads=(), *, width=None, depth=9., style='wave', name='', supports=(),
         existing_roof=False):
    """Draw a toll canopy with lane signs and booths on verified pads (absolute z).

    `lanes` and `pads` use local x right of travel and y along travel. Centre z
    is the highest road height under the roof. Supports are verified planting
    points. An existing mapped roof supplies the canopy and columns. Return
    False if there is no usable span or no lanes.
    """
    lanes = tuple(lanes)
    if not lanes:
        return False
    position, axis, right, forward = _pose(centre, travel)
    depth = max(5., float(depth))
    feet = _feet(lanes, supports, position[2], depth / 2 - .24)
    if not feet and not existing_roof:
        return False
    colors = _palette(mesh)
    left, right_x = _extent(lanes, feet, width)
    mesh.transform(position, axis)
    if not existing_roof:
        _roof(mesh, colors, left, right_x, depth, style)
        for foot in feet:
            _column(mesh, colors, foot.x, foot.y, foot.z - position[2])
    if name:
        title_z = buildings.CANOPY_H['roof'] - .17 if existing_roof else ROOF_CLEARANCE + .50
        for direction in (-1, 1):
            mesh.transform(position - direction * forward * (depth / 2 + .075), axis * direction)
            mesh.text(name, title_z, 0., .155, min(12., right_x - left - 1.),
                      white=True, font_key='l1', centre_ink=True)
    mesh.transform(position, axis)
    for pad in pads:
        if pad.width >= .40 and pad.length >= 1.4 and _across_clear(pad.x, pad.width / 2, lanes):
            _island(mesh, colors, pad, position[2])
    for lane in lanes:
        front = position + right * lane.x - lane.direction * forward * (depth / 2 + .07)
        mesh.transform(front, axis * lane.direction)
        _sign(mesh, colors, lane)
        if lane.options:
            anchor = buildings.CANOPY_H['roof'] - .16 if existing_roof else ROOF_CLEARANCE + .18
            top = ROOF_CLEARANCE + .40
            mesh.box(colors['fascia'], (0., .105, (anchor + top) / 2), (.092, .088, (top - anchor) / 2))
    return True


def draw_advance(mesh, centre, travel, lanes, *, width=None, supports=(), name=''):
    """Blue payment and vehicle-class boards on an independently placed advance gantry."""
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
    mesh.box(sm.METAL, ((left + right_x) / 2, 0., beam_z), ((right_x - left) / 2, .18, .18))
    for foot in feet:
        _column(mesh, colors, foot.x, foot.y, foot.z - position[2], beam_z + .12)
        mesh.box(sm.METAL, (foot.x, foot.y / 2, beam_z), (.23, abs(foot.y) / 2 + .18, .16))
    for lane in lanes:
        mesh.transform(position + right * lane.x - .26 * lane.direction * forward, axis * lane.direction)
        _sign(mesh, colors, lane, advance=True)
        if lane.options:
            mesh.box(sm.METAL, (0., .115, beam_z - .06), (.10, .095, .085))
    if name:
        w = min(right_x - left - .40, max(1.4, sm.measure(name, 'l1')[0] * .24 + .30))
        for direction in sorted({lane.direction for lane in lanes}):
            point = position + right * ((left + right_x) / 2) - .26 * direction * forward
            mesh.transform(point, axis * direction)
            frroadmesh.board(mesh, w, .48, beam_z + .24, sm.BLUE, edge=sm.WHITE, r=.025)
            mesh.text(name, beam_z + .24, -.11, .24, w - .18, white=True, font_key='l1', centre_ink=True)
            mesh.box(sm.METAL, (0., .115, beam_z + .12), (.13, .095, .14))
    return True

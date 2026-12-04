"""Low-poly alpine ropeway scenery in metres, using the regional mesh builder."""

import numpy as np

import dnp


ROPE_OFFSET_M = 2.05
STATION_ROPE_M = 6.10
PYLON_FOOT_M = .91
PORTAL_MIN_ROPE_M = 3.8
PORTAL_MAX_ROPE_M = 12.0

_COLOURS = ('concrete', 'slate', 'steel', 'timber', 'glass', 'shade', 'cream', 'red', 'teal', 'cable')
MATERIALS = tuple(f'bne_fr_gondola_{name}' for name in _COLOURS)
CONCRETE, SLATE, STEEL, TIMBER, GLASS, SHADE, CREAM, RED, TEAL, CABLE = range(len(MATERIALS))


def station_bounds(upper=False):
    """Outer station footprint in across/forward coordinates, measured from its mapped anchor."""
    return (-4.46, -8.3, 4.46, 1.6) if upper else (-5.86, -12.3, 5.86, 1.6)


def portal_bounds():
    """Footprint of the rope-entry frame used beside a supplied station building."""
    return (-3.50, 1.50, 3.50, 3.50)


def _box(mesh, material, x0, x1, y0, y1, z0, z1):
    mesh.box(material, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
             ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2))


def _join(mesh, material, a, b):
    for i in range(len(a)):
        j = (i + 1) % len(a)
        mesh.face(material, (a[i], a[j], b[j], b[i]))


def _span_roof(mesh, half_width, rear, front, rise):
    # Extrude a convex gable in y. The bottom of the slab closes the station at the roofline.
    top = STATION_ROPE_M + .58
    profile = ((-half_width, top - .26), (half_width, top - .26),
               (half_width, top), (0., top + rise), (-half_width, top))
    a = [(x, rear, z) for x, z in profile]
    b = [(x, front, z) for x, z in profile]
    mesh.face(SHADE, a)
    mesh.face(SHADE, b[::-1])
    for i, material in enumerate((SHADE, STEEL, SLATE, SLATE, STEEL)):
        j = (i + 1) % len(a)
        mesh.face(material, (a[i], b[i], b[j], a[j]),
                  ((0., 0.), (0., (front - rear) / 2),
                   (half_width / 2, (front - rear) / 2), (half_width / 2, 0.)))


def station(mesh, xyz, toward_line, upper=False, *, through=False):
    """Draw a terminal whose open nose faces its ascending or descending line."""
    mesh.transform(xyz, toward_line)
    _, rear_eave, half_width, front_eave = station_bounds(upper)
    wall = TIMBER if upper else CREAM
    wing = half_width - .32
    rear, front = rear_eave + .30, front_eave - .30
    lintel = STATION_ROPE_M + .24
    _box(mesh, CONCRETE, -wing, wing, rear, front, -2.40, .53)
    _box(mesh, CONCRETE, -wing, wing, rear, front, .53, 1.15)
    for left in (True, False):
        # Two narrow boarding galleries flank the rope lanes. The glass is opaque PBR.
        edge = -wing if left else wing
        x0, x1 = (edge, edge + .24) if left else (edge - .24, edge)
        _box(mesh, wall, x0, x1, rear, front, 1.15, 1.95)
        _box(mesh, wall, x0, x1, rear, front, 4.35, lintel)
        _box(mesh, GLASS, x0 + .034, x1 - .034, rear, front, 1.95, 4.35)
        # Framing interrupts the glazing at regular bays. Upper buildings use heavier timber piers.
        for t in (0.06, .31, .55, .78, .95):
            y = rear + (front - rear) * t
            post = .13 if upper else .09
            _box(mesh, wall if upper else STEEL, x0 - .045, x1 + .045, y - post, y + post, 1.82, 4.47)
    for y in (front, rear):
        y0, y1 = (y - .24, y) if y == front else (y, y + .24)
        if y == rear and not through:
            _box(mesh, wall, -wing, wing, y0, y1, 1.15, lintel)
            continue
        edge = ROPE_OFFSET_M + 1.38
        for x0, x1 in ((-wing, -edge), (-.46, .46), (edge, wing)):
            _box(mesh, wall, x0, x1, y0, y1, 1.15, lintel)
        for x in (-edge, -.46, .46, edge):
            _box(mesh, STEEL, x - .075, x + .075, y0 - .045, y1 + .045, 1.12, lintel)
        _box(mesh, SHADE, -wing, wing, y0 - .08, y1 + .08, lintel, STATION_ROPE_M + .59)
    # Guide beams run into the open terminal nose above the parked cabins.
    for x in (-ROPE_OFFSET_M, ROPE_OFFSET_M):
        _box(mesh, STEEL, x - .12, x + .12, rear + .26, front, STATION_ROPE_M + .07, lintel)
    _span_roof(mesh, half_width, rear_eave, front_eave, 1.5 if upper else .64)


def portal(mesh, xyz, toward_line, *, head_z=None):
    """Draw a compact cable-entry frame clear of a mapped station shell."""
    h = STATION_ROPE_M if head_z is None else head_z - xyz[2]
    if not PORTAL_MIN_ROPE_M <= h <= PORTAL_MAX_ROPE_M:
        return False
    mesh.transform(xyz, toward_line)
    left, rear, right, front = portal_bounds()
    for x in (left + .29, 0., right - .29):
        _box(mesh, CONCRETE, x - .29, x + .29, 2.03, 2.93, -1.9, .32)
        _box(mesh, STEEL, x - .14, x + .14, 2.26, 2.70, .31, h + .25)
    _box(mesh, SHADE, left, right, rear, front, h + .20, h + .59)
    for x in (-ROPE_OFFSET_M, ROPE_OFFSET_M):
        _box(mesh, STEEL, x - .13, x + .13, rear + .19, front - .21, h + .06, h + .26)
    return True


def _deck_ring(x, y, z, bevel):
    return [(-x + bevel, -y, z), (x - bevel, -y, z), (x, -y + bevel, z),
            (x, y - bevel, z), (x - bevel, y, z), (-x + bevel, y, z),
            (-x, y - bevel, z), (-x, -y + bevel, z)]


def cabin(mesh, rope_xyz, forward, *, variant=0):
    """Draw a two-tone cabin hanging below the rope with an opaque glazed belt and closed frame."""
    mesh.transform(rope_xyz, forward)
    colour = TEAL if variant else RED
    floor = _deck_ring(.76, .89, -3.28, .21)
    sill = _deck_ring(.94, 1.08, -2.77, .22)
    glass_top = _deck_ring(.92, 1.06, -1.51, .22)
    roof = _deck_ring(.78, .87, -1.26, .20)
    mesh.face(SHADE, floor[::-1])
    _join(mesh, colour, floor, sill)
    _join(mesh, GLASS, sill, glass_top)
    _join(mesh, CREAM, glass_top, roof)
    mesh.face(CREAM, roof)
    for x in (-.65, .65):
        for y in (-1.07, 1.07):
            _box(mesh, SHADE, x - .024, x + .024, y - .019, y + .019, -2.74, -1.54)
    for x in (-.93, .93):
        _box(mesh, SHADE, x - .017, x + .017, -.025, .025, -2.75, -1.52)
    _box(mesh, STEEL, -.17, .17, -.45, .45, -1.28, -.99)
    _box(mesh, STEEL, -.079, .079, -.10, .10, -1.00, .13)
    _box(mesh, SHADE, -.13, .13, -.31, .31, -.015, .14)


_HEXAGON = np.array(((1., 0.), (.5, .8660254037844386), (-.5, .8660254037844386),
                     (-1., 0.), (-.5, -.8660254037844386), (.5, -.8660254037844386)))


def pylon(mesh, base_xyz, head_z, forward):
    """Draw a tapered support and the two sheave assemblies immediately below the absolute rope height."""
    mesh.transform(base_xyz, forward)
    h = head_z - base_xyz[2]
    if h < 2.5:
        return
    _box(mesh, CONCRETE, -PYLON_FOOT_M, PYLON_FOOT_M, -PYLON_FOOT_M, PYLON_FOOT_M, -1.65, .24)
    a = [(x * .66, y * .66, .18) for x, y in _HEXAGON]
    b = [(x * .26, y * .26, h - .46) for x, y in _HEXAGON]
    _join(mesh, STEEL, a, b)
    mesh.face(STEEL, a[::-1])
    mesh.face(STEEL, b)
    _box(mesh, STEEL, -2.51, 2.51, -.17, .17, h - .63, h - .37)
    for x in (-ROPE_OFFSET_M, ROPE_OFFSET_M):
        _box(mesh, STEEL, x - .12, x + .12, -1.48, 1.48, h - .42, h - .31)
        for y in (-.95, 0., .95):
            a = [(x - .115, y + u * .20, h - .22 + v * .20) for u, v in _HEXAGON]
            b = [(x + .115, p, z) for _, p, z in a]
            _join(mesh, SHADE, a, b)
            mesh.face(SHADE, a[::-1])
            mesh.face(SHADE, b)
    _box(mesh, STEEL, -.28, .28, -.93, .93, h - .92, h - .78)


def cable(mesh, positions, radius):
    """Draw a closed cable tube along precomputed sag samples in world coordinates."""
    points = np.asarray(positions, np.float64)
    if len(points) < 2:
        return
    directions = np.diff(points, axis=0)
    keep = dnp.norm(directions, axis=1) > 1e-6
    if not keep.any():
        return
    points = points[np.r_[True, keep]]
    directions = np.diff(points, axis=0)
    directions /= dnp.norm(directions, axis=1)[:, None]
    tangent = np.vstack((directions[0], directions[:-1] + directions[1:], directions[-1]))
    length = dnp.norm(tangent, axis=1)
    if (length < 1.e-6).any():
        return
    tangent /= length[:, None]
    across = np.column_stack((-tangent[:, 1], tangent[:, 0], np.zeros(len(tangent))))
    vertical = dnp.norm(across, axis=1) < 1.e-8
    across[vertical] = (1., 0., 0.)
    across /= dnp.norm(across, axis=1)[:, None]
    up = np.cross(tangent, across)
    rings = points[:, None, :] + radius * (_HEXAGON[None, :, :1] * across[:, None, :]
                                          + _HEXAGON[None, :, 1:] * up[:, None, :])
    mesh.transform((0., 0., 0.), (0., 1.))
    mesh.face(CABLE, rings[0, ::-1])
    for a, b in zip(rings[:-1], rings[1:]):
        _join(mesh, CABLE, a, b)
    mesh.face(CABLE, rings[-1])

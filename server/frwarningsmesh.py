"""Additional French warning and information faces, in local metres.

The sign types follow Articles 3, 3-1, 4 and 5 of the French road sign order
of 24 November 1967. Pictograms are drawn into the shared sign mesh.
"""

from functools import lru_cache
import math

import numpy as np

import dmath
import frroadmesh as fr
import frwarningart
import signmesh as sm
from frscenery_signs import _paint, _triangle_outline


TRIANGLES = frwarningart.BENDS | frozenset(('AB1', 'AB2', 'AB25', 'A3', 'A3A', 'A3B', 'A4', 'A13A', 'A13B',
                                           'A14', 'A15A1', 'A15A2', 'A15B', 'A17', 'A18'))
INFORMATION = frozenset(('C1A', 'C4A', 'C4B', 'C12', 'C13A'))
PEDESTRIAN_ZONE = 'B54'
PEDESTRIAN_ZONE_END = 'B55'
PEDESTRIAN_ZONES = frozenset((PEDESTRIAN_ZONE, PEDESTRIAN_ZONE_END))
WINTER_ZONES = frozenset(('B58', 'B59'))
CODES = TRIANGLES | INFORMATION | WINTER_ZONES | PEDESTRIAN_ZONES
ADVISORY_SPEED = frozenset(('C4A', 'C4B'))
TRIANGLE_RATIO = .8660254037844386
WINTER_ZONE_RATIO = 1.5
M9C_WIDTH = .50 / .90
M9C_HEIGHT = .24 / .90
M9C_GAP = .08 / .90


def _code(code):
    return str(code).strip().upper()


def dimensions(code, size=.70):
    """Nominal (width, height) for a plate of the given horizontal size."""
    code = _code(code)
    if code not in CODES or not math.isfinite(size) or size < .10:
        return None
    ratio = TRIANGLE_RATIO if code in TRIANGLES else WINTER_ZONE_RATIO if code in WINTER_ZONES else 1.
    return size, size * ratio


def advisory_speed(speed):
    """Return an explicit whole km/h legend, or None when it cannot be read."""
    try:
        value = float(speed)
    except (TypeError, ValueError, OverflowError):
        return None
    if 5 <= value <= 130 and value.is_integer():
        return int(value)
    return None


@lru_cache(maxsize=2)
def _triangle_rings(inverted=False):
    outer = np.asarray(list(_triangle_outline(1., TRIANGLE_RATIO, 0.)))
    if inverted:
        outer[:, 1] *= -1.
        outer = outer[::-1]
    pivot = np.array((0., TRIANGLE_RATIO / 6 if inverted else -TRIANGLE_RATIO / 6))
    return outer, *(pivot + (outer - pivot) * scale for scale in (.97, .74))


def _ring_panel(mesh, size, z, rings, fill):
    face_y = fr.BOARD_FACE_Y
    outer = rings[0][0]
    front = [(x * size, face_y, z + h * size) for x, h in outer]
    back = [(x * size, .025, z + h * size) for x, h in outer]
    mesh.face(sm.METAL, back[::-1])
    for i, point in enumerate(front):
        j = (i + 1) % len(front)
        mesh.face(sm.METAL, (point, back[i], back[j], front[j]))
    for a, b, colour in rings:
        for i, point in enumerate(a):
            j = (i + 1) % len(a)
            mesh.face(colour, [(x * size, face_y, z + h * size) for x, h in (point, a[j], b[j], b[i])])
    mesh.face(fill, [(x * size, face_y, z + h * size) for x, h in rings[-1][1]])


def _triangle(mesh, size, z, inverted=False):
    outer, trim, inner = _triangle_rings(inverted)
    _ring_panel(mesh, size, z, ((outer, trim, sm.WHITE), (trim, inner, sm.RED)), sm.WHITE)


def yield_height(size, plaque=False):
    return size * (TRIANGLE_RATIO + (M9C_HEIGHT + M9C_GAP if plaque else 0.))


def draw_yield(mesh, size, centre_z, plaque=False):
    """AB3a. The centre of the triangle is independent of its optional M9c."""
    _triangle(mesh, size, centre_z, inverted=True)
    if plaque:
        z = centre_z - size * (TRIANGLE_RATIO / 2 + M9C_GAP + M9C_HEIGHT / 2)
        outer, trim, inner = (fr._outline(M9C_WIDTH - 2*m, M9C_HEIGHT - 2*m, 0., .040 - m)
                              for m in (0., .011, .020))
        _ring_panel(mesh, size, z, ((outer, trim, sm.WHITE), (trim, inner, sm.BLACK)), sm.WHITE)
        for label, offset in (('CÉDEZ LE', .053), ('PASSAGE', -.053)):
            fr.lettering(mesh, label, z + size * offset, size * .064, size * M9C_WIDTH * .79)


def draw_stop(mesh, size, centre_z):
    """AB4, using reflective white lettering on the common red sign sheet."""
    cut = (math.sqrt(2.) - 1.) / 2.
    outer = ((-cut, -.5), (cut, -.5), (.5, -cut), (.5, cut),
             (cut, .5), (-cut, .5), (-.5, cut), (-.5, -cut))
    inner = tuple((x * .94, z * .94) for x, z in outer)
    _ring_panel(mesh, size, centre_z, ((outer, inner, sm.WHITE),), sm.RED)
    fr.lettering(mesh, 'STOP', centre_z, size * .282, size * .79, white=True)


class _Ink:
    """Convex pictogram pieces in units of one sign width."""

    def __init__(self, mesh, size, z):
        self.mesh, self.size, self.z = mesh, size, z

    def polygon(self, points, colour=sm.BLACK, layer=0):
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, (*points[1:], points[0])))
        if area < 0.:
            points = points[::-1]
        y = fr.LETTERING_Y - layer * sm.PRINT_GAP_M
        material = colour if colour == sm.WINTER_GREY_INK else sm.print_ink(colour)
        self.mesh.face(material, [(x * self.size, y, self.z + h * self.size) for x, h in points])

    def rect(self, left, bottom, right, top, colour=sm.BLACK):
        self.polygon(((left, bottom), (right, bottom), (right, top), (left, top)), colour)

    def stroke(self, points, width, colour=sm.BLACK, layer=0):
        for (x, z), (xx, zz) in zip(points, points[1:]):
            dx, dz = xx - x, zz - z
            scale = .5 * width / dmath.sqrt(dx * dx + dz * dz)
            ox, oz = -dz * scale, dx * scale
            self.polygon(((x - ox, z - oz), (xx - ox, zz - oz), (xx + ox, zz + oz), (x + ox, z + oz)),
                         colour, layer)

    def disc(self, x, z, radius, colour=sm.BLACK, layer=0):
        self.ellipse(x, z, radius, radius, colour, layer)

    def ellipse(self, x, z, rx, rz, colour=sm.BLACK, layer=0):
        self.polygon(tuple((x + rx * dx, z + rz * dz) for dx, dz in _circle()), colour, layer)

    def arrow(self, x, bottom, top, width, head, colour=sm.BLACK):
        stem_end = top - (head if top > bottom else -head)
        self.rect(x - width / 2, min(bottom, stem_end), x + width / 2, max(bottom, stem_end), colour)
        self.polygon(((x - head, stem_end), (x + head, stem_end), (x, top)), colour)


@lru_cache(maxsize=1)
def _circle():
    return tuple((dmath.cos(a), dmath.sin(a)) for a in (i * math.tau / 12 for i in range(12)))


def _roundabout(ink):
    for start in (0., math.tau / 3, math.tau * 2 / 3):
        angles = [start + i * .22 for i in range(7)]
        points = [(.133 * dmath.cos(a), -.091 + .133 * dmath.sin(a)) for a in angles]
        ink.stroke(points, .034)
        x, z = points[-1]
        dx, dz = dmath.cos(angles[-1]), dmath.sin(angles[-1])
        ink.polygon(((x - .044 * dx, z - .044 * dz), (x + .044 * dx, z + .044 * dz),
                     (x - .065 * dz, z + .065 * dx)))


def _narrowing(ink, code):
    for side, narrows in ((-1, code != 'A3A'), (1, code != 'A3B')):
        x = side * (.072 if narrows else .101)
        ink.stroke(((side * .101, -.272), (side * .101, -.120), (x, -.029), (x, .071)), .035)


def _slippery_road(ink):
    # Rear of a slewing car and two separate skid marks, on the A4 triangle.
    def tilted(points):
        return tuple((.80*x-.291*z, .291*x+.80*z-.040) for x, z in points)

    ink.polygon(tilted(((-.134, -.054), (.134, -.054), (.134, .046), (.089, .148),
                        (-.089, .148), (-.134, .046))))
    ink.polygon(tilted(((-.091, .050), (.091, .050), (.063, .117), (-.063, .117))), sm.WHITE, layer=1)
    for side in (-1, 1):
        low, high = sorted((side*.076, side*.127))
        ink.polygon(tilted(((low, -.091), (high, -.091), (high, -.041), (low, -.041))))
    ink.stroke(((-.077, -.101), (-.031, -.145), (-.043, -.185), (-.134, -.214), (-.151, -.255)), .027)
    ink.stroke(((.079, -.064), (.139, -.104), (.123, -.144), (.055, -.193), (.115, -.228), (.129, -.273)), .027)


def _person(ink, x, z, scale):
    def limb(points, width):
        ink.stroke(tuple((x + a * scale, z + b * scale) for a, b in points), width * scale)

    ink.disc(x + .018 * scale, z + .149 * scale, .040 * scale)
    limb(((-.012, -.033), (.021, .092)), .064)
    limb(((.013, .066), (-.049, .037), (-.098, -.021)), .029)
    limb(((.018, .070), (.074, .017), (.115, .020)), .029)
    limb(((-.018, -.022), (-.045, -.100), (-.100, -.175)), .038)
    limb(((-.006, -.030), (.063, -.084), (.088, -.175)), .038)


def _pedestrians(ink, code):
    if code == 'A13A':
        _person(ink, -.085, -.129, 1.)
        _person(ink, .106, -.170, .70)
    else:
        _person(ink, 0., -.061, .90)
        for x in (-.148, -.074, 0., .074, .148):
            ink.polygon(((x - .029, -.274), (x + .016, -.274),
                         (x + .028, -.247), (x - .017, -.247)))


def _livestock(ink, sheep):
    # The cow's low head and horns separate it from the woolly sheep face.
    if sheep:
        for x in (-.114, -.060, -.004, .049):
            ink.disc(x, -.101, .069)
    else:
        ink.polygon(((-.180, -.046), (.051, -.052), (.104, -.093), (.083, -.166),
                     (-.132, -.167), (-.185, -.115)))
    ink.stroke(((.056, -.084), (.107, -.128), (.164, -.127)), .061 if sheep else .055)
    for x in (-.140, -.087, .019, .071):
        ink.stroke(((x, -.149), (x - .010, -.248)), .025)
    if not sheep:
        ink.stroke(((-.170, -.067), (-.209, -.133), (-.204, -.192)), .018)
        ink.stroke(((.144, -.112), (.175, -.076), (.170, -.054)), .016)
        ink.stroke(((.134, -.111), (.127, -.080), (.111, -.067)), .015)


def _deer(ink):
    ink.polygon(((-.154, -.143), (-.033, -.087), (.064, -.087), (.108, -.115),
                 (.041, -.156), (-.099, -.182)))
    ink.stroke(((.052, -.119), (.105, -.042), (.157, -.050)), .047)
    ink.stroke(((.115, -.043), (.101, .025), (.061, .084)), .016)
    ink.stroke(((.099, .004), (.124, .027), (.117, .053)), .014)
    ink.stroke(((.083, .050), (.054, .054)), .014)
    for points in (((-.125, -.153), (-.144, -.205), (-.210, -.240)),
                   ((-.108, -.151), (-.157, -.174), (-.208, -.192)),
                   ((.026, -.136), (.107, -.170), (.192, -.234)),
                   ((.038, -.124), (.121, -.139), (.190, -.173))):
        ink.stroke(points, .023)
    ink.stroke(((-.140, -.149), (-.193, -.126)), .018)


def _warning(ink, code):
    if outline := frwarningart.outline(code):
        _paint(ink.mesh, sm.print_ink(sm.BLACK), [(x*ink.size, ink.z+z*ink.size) for x, z in outline],
               y=fr.LETTERING_Y)
    elif code == 'AB25':
        _roundabout(ink)
    elif code in ('A3', 'A3A', 'A3B'):
        _narrowing(ink, code)
    elif code == 'A4':
        _slippery_road(ink)
    elif code in ('A13A', 'A13B'):
        _pedestrians(ink, code)
    elif code == 'A14':
        ink.polygon(((-.029, -.133), (.029, -.133), (.044, .100), (-.044, .100)))
        ink.disc(0., -.214, .041)
    elif code in ('A15A1', 'A15A2'):
        _livestock(ink, code == 'A15A2')
    elif code == 'A15B':
        _deer(ink)
    elif code == 'A17':
        ink.rect(-.071, -.265, .071, .117)
        for z, colour in ((.048, sm.RED), (-.073, sm.YELLOW), (-.194, sm.GREEN)):
            ink.disc(0., z, .047, colour, layer=1)
    elif code == 'A18':
        ink.arrow(-.077, .081, -.263, .035, .063)
        ink.arrow(.077, -.263, .081, .035, .063)


def _information(ink, code, speed):
    if code == 'C12':
        ink.arrow(0., -.302, .310, .112, .196, sm.WHITE)
    elif code == 'C13A':
        ink.rect(-.060, -.304, .060, .165, sm.WHITE)
        ink.rect(-.186, .165, .186, .303, sm.RED)
    else:
        legend = 'P' if code == 'C1A' else str(speed)
        fr.lettering(ink.mesh, legend, ink.z, ink.size * .58, ink.size * .74, white=True)
        if code == 'C4B':
            ink.stroke(((-.381, -.381), (.381, .381)), .116, sm.RED, layer=1)


def _pedestrian_zone(ink):
    # Arrêté du 7 novembre 2008, art. 1 and annex 1: a white adult and
    # child on a square blue field. Coordinates are relative to board width.
    white = sm.WHITE
    ink.disc(-.140, .300, .051, white)
    ink.rect(-.158, .218, -.120, .261, white)
    ink.polygon(((-.215, -.025), (-.073, -.025), (-.070, .190), (-.116, .229),
                 (-.157, .229), (-.204, .197)), white)
    ink.rect(-.252, -.025, -.218, .138, white)
    ink.stroke(((-.235, .123), (-.194, .200)), .038, white)
    ink.stroke(((-.083, .200), (-.015, .027)), .040, white)
    ink.rect(-.201, -.325, -.154, .007, white)
    ink.polygon(((-.119, .005), (-.073, .005), (-.067, -.269), (-.054, -.371),
                 (-.101, -.376), (-.114, -.281)), white)

    ink.disc(.141, .024, .033, white)
    ink.rect(.129, -.044, .154, -.003, white)
    ink.polygon(((.076, -.172), (.212, -.172), (.169, -.036), (.115, -.036)), white)
    ink.stroke(((.119, -.045), (.090, -.077), (.059, -.132)), .023, white)
    ink.stroke(((.163, -.045), (.202, -.073), (.237, -.121)), .023, white)
    ink.stroke(((.113, -.164), (.113, -.284)), .027, white)
    ink.stroke(((.162, -.164), (.170, -.265)), .027, white)


def _winter_zone(ink, code):
    # Legifrance JORFARTI000043775746 and the DSR illustrated winter equipment leaflet.
    end = code == 'B59'
    w, h = ink.size, ink.size * WINTER_ZONE_RATIO
    fr.board(ink.mesh, w, h, ink.z, sm.WHITE, sm.BLACK if end else sm.RED, r=.040)
    ink.stroke(((-.315, .410), (-.133, .532), (-.035, .513), (.054, .587), (.143, .521), (.319, .410)), .026)
    ink.stroke(((-.179, .430), (-.040, .524), (.072, .441)), .020)
    ink.stroke(((.070, .569), (.229, .462)), .017)
    fr.lettering(ink.mesh, 'FIN DE ZONE' if end else 'ZONE', ink.z + .244*w, .143*w, .75*w)

    # Chain case with a short handle and an inset chain-link motif.
    grey = sm.WINTER_GREY_INK
    ink.stroke(((-.241, -.089), (-.241, -.044), (-.165, -.044), (-.165, -.089)), .030)
    ink.polygon(((-.358, -.475), (-.321, -.514), (-.089, -.514), (-.058, -.472),
                 (-.058, -.111), (-.091, -.078), (-.326, -.078), (-.358, -.112)))
    ink.polygon(((-.306, -.440), (-.281, -.469), (-.101, -.469), (-.088, -.434),
                 (-.088, -.138), (-.113, -.114), (-.282, -.114), (-.306, -.140)), grey, layer=1)
    for z in (-.214, -.282, -.350):
        ink.ellipse(-.193, z, .056, .053, sm.WHITE, layer=2)
        ink.ellipse(-.193, z, .024, .024, sm.BLACK, layer=3)

    # A separately drawn winter tyre carries a small alpine/snowflake mark.
    ink.ellipse(.158, -.285, .149, .238)
    ink.ellipse(.244, -.285, .125, .232, grey, layer=1)
    ink.ellipse(.244, -.285, .084, .171, sm.WHITE, layer=2)
    for n in range(5):
        z = -.15 - n * .067
        ink.stroke(((.046, z), (.106, z+.022)), .019, sm.WHITE, layer=2)
    ink.stroke(((.177, -.321), (.221, -.231), (.242, -.248), (.266, -.220), (.312, -.320)), .012, layer=3)
    for angle in (0., math.tau/6, math.tau/3):
        dx, dz = .027*dmath.cos(angle), .027*dmath.sin(angle)
        ink.stroke(((.248-dx, -.294-dz), (.248+dx, -.294+dz)), .009, layer=3)
    if end:
        ink.stroke(((-.382, -.572), (.382, .572)), .072, layer=4)


def draw(mesh, code, *, size=.70, centre_z=2.20, speed=None, body=True):
    """Draw the panel in the active frame; opposite square faces can share one shell."""
    code = _code(code)
    speed = advisory_speed(speed) if code in ADVISORY_SPEED else None
    if dimensions(code, size) is None or (code in ADVISORY_SPEED and speed is None):
        return False
    ink = _Ink(mesh, size, centre_z)
    if code in TRIANGLES:
        _triangle(mesh, size, centre_z)
        _warning(ink, code)
    elif code in WINTER_ZONES:
        _winter_zone(ink, code)
    else:
        fr.board(mesh, size, size, centre_z, sm.BLUE, r=min(.055, size / 8.), body=body)
        if code in PEDESTRIAN_ZONES:
            _pedestrian_zone(ink)
            if code == PEDESTRIAN_ZONE_END:
                ink.stroke(((-.380, -.380), (.380, .380)), .126, sm.RED, layer=1)
        else:
            _information(ink, code, speed)
    return True

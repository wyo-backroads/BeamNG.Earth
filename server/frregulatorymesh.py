"""Native French priority, restriction and obligation faces.

Models follow articles 3 and 4 of the arrêté du 24 novembre 1967 and the
illustrated IISR annexes. The caller supplies the verified code, size and
speed, and mounts the board in the local sign frame (front toward -Y).
"""
from functools import lru_cache
import math

import numpy as np

import dmath
import fast
import signmesh as sm


_DIRECTIONS = frozenset(('B21-1', 'B21-2', 'B21A1', 'B21A2', 'B21B', 'B21C1', 'B21C2',
                        'B21D1', 'B21D2', 'B21E'))
_NO_TURNS = frozenset(('B2A', 'B2B', 'B2C'))
_DATES = {'B6A2': (('1.15', .30, .28),),
          'B6A3': (('16.31', -.30, -.28),),
          'B6B2': (('1.15', .30, .28), ('16.31', -.30, -.28))}
CODES = _DIRECTIONS | _NO_TURNS | frozenset(_DATES) | frozenset((
    'AB6', 'AB7', 'B0', 'B6A1', 'B6D', 'B7A', 'B7B', 'B8', 'B9A', 'B9B', 'B9D', 'B9F', 'B9G', 'B9H',
    'B15', 'B16', 'B22A', 'B22B', 'B25', 'B26', 'B31', 'B33', 'B34', 'B34A', 'B40', 'B41', 'B43', 'B44',
    'C113', 'C114', 'CE22'))
SPEED_CODES = frozenset(('B25', 'B33', 'B43'))
PARKING_EXTENTS = {
    'M8A': (0., 1.), 'M8B': (0., -1.), 'M8C': (0., 1.),
    'M8D': (1., 0.), 'M8E': (-1., 0.), 'M8F': (1., 0.),
}
FACE_Y = -.028
BACK_Y = .023
INK_Y = FACE_Y-sm.PRINT_GAP_M
STRIPE_Y = INK_Y-sm.PRINT_GAP_M

_CYCLE_INFORMATION = frozenset(('C113', 'C114'))
_BLUE = _DIRECTIONS | _CYCLE_INFORMATION | {'B6A1', 'B6D', 'B22A', 'B22B', 'B25', 'B26', 'B40', 'B41', 'B43', 'B44'}
_NO_PARKING = frozenset(('B6A1', 'B6A2', 'B6A3', 'B6D'))
_END_OBLIGATION = frozenset(('B40', 'B41', 'B43', 'B44'))
_MOTOR_RESTRICTION = frozenset(('B7A', 'B7B'))
_END_OVERTAKING = frozenset(('B34', 'B34A'))
_BLACK_SLASH = _END_OVERTAKING | {'B33'}
_SLASH_ART = _MOTOR_RESTRICTION | _END_OBLIGATION | _BLACK_SLASH | _NO_TURNS | {'B16'}


def _circle(radius=1., x=0., z=0., count=24):
    return tuple((x+radius*dmath.cos(2.*math.pi*i/count), z+radius*dmath.sin(2.*math.pi*i/count))
                 for i in range(count))


_CIRCLE = _circle()
_SQUARE = ((.95, -1.), (1., -.95), (1., .95), (.95, 1.),
           (-.95, 1.), (-1., .95), (-1., -.95), (-.95, -1.))
# Small corner radii are approximated at the four tips of the rotated square.
_DIAMOND = ((1., 0.), (.991, .023), (.023, .991), (0., 1.), (-.023, .991), (-.991, .023),
            (-1., 0.), (-.991, -.023), (-.023, -.991), (0., -1.), (.023, -.991), (.991, -.023))


def _scale(points, radius, x=0., z=0.):
    return tuple((x+radius*u, z+radius*v) for u, v in points)


def _clip(points, axis, level, sign):
    """Clip one convex face piece against a diagonal boundary."""
    nx, nz = axis
    out = []
    for p, q in zip(points, points[1:]+points[:1]):
        dp = sign*(nx*p[0]+nz*p[1]-level)
        dq = sign*(nx*q[0]+nz*q[1]-level)
        if dp >= 0.:
            out.append(p)
        if dp*dq < -1e-14:
            k = dp/(dp-dq)
            out.append((p[0]+k*(q[0]-p[0]), p[1]+k*(q[1]-p[1])))
    return tuple(out)


def _split(points, axis, width):
    return (_clip(points, axis, -width, -1.),
            _clip(_clip(points, axis, -width, 1.), axis, width, -1.),
            _clip(points, axis, width, 1.))


_RISING = (1., -1.)
_FALLING = (1., 1.)


def _face_colours(code, outer):
    if code.startswith('AB'):
        fields = ((1., sm.BLACK), (.968, sm.WHITE), (.654, sm.BLACK), (.628, sm.YELLOW))
    elif code in _NO_PARKING:
        fields = ((1., sm.WHITE), (.947, sm.RED), (.777, sm.BLUE))
    elif code in _BLUE:
        fields = ((1., sm.WHITE), (.947, sm.BLUE))
    elif code in _BLACK_SLASH | {'B31'}:
        fields = ((1., sm.BLACK), (.944, sm.WHITE))
    else:
        fields = ((1., sm.WHITE), (.947, sm.RED), (.777, sm.WHITE))

    rings = [_scale(outer, radius) for radius, _ in fields]
    for ring, inner, (_, color) in zip(rings, rings[1:], fields):
        for i in range(len(ring)):
            j = (i+1) % len(ring)
            planar = (ring[i], ring[j], inner[j], inner[i])
            if code == 'AB7':
                a, band, b = _split(planar, _RISING, .126)
                yield color, a
                yield sm.BLACK, band
                yield color, b
            else:
                yield color, planar

    field = rings[-1]
    fill = fields[-1][1]
    if code in _NO_PARKING | {'AB7', 'B31'}:
        rising = code in ('AB7', 'B31')
        a, band, b = _split(field, _RISING if rising else _FALLING, .158 if code == 'B31' else .126)
        yield sm.BLACK if rising else sm.RED, band
        for piece in (a, b):
            if code == 'B6D':
                left, cross, right = _split(piece, _RISING, .126)
                yield sm.BLUE, left
                yield sm.RED, cross
                yield sm.BLUE, right
            else:
                yield fill, piece
    else:
        yield fill, field


def _line(a, b, width):
    dx, dz = b[0]-a[0], b[1]-a[1]
    scale = width/(2.*math.hypot(dx, dz))
    x, z = -dz*scale, dx*scale
    return ((a[0]-x, a[1]-z), (b[0]-x, b[1]-z), (b[0]+x, b[1]+z), (a[0]+x, a[1]+z))


def _arrow(dx, dz, reach, stem, head, x=0., z=0.):
    """Single arrow pointing along a unit vector in the plate plane."""
    shoulder = reach-.30
    return tuple((x+dx*u+dz*v, z+dz*u-dx*v) for u, v in (
        (-reach, -stem), (shoulder, -stem), (shoulder, -head), (reach, 0.),
        (shoulder, head), (shoulder, stem), (-reach, stem)))


def _triangulated(poly, holes=()):
    import buildings as b

    points = np.asarray(poly, np.float64)
    if b._area2(points) < 0.:
        points = points[::-1].copy()
    if holes:
        fast.require(177, 'triangulate_holes')
        vertices, triangles = fast._ef.triangulate_holes(points, [np.asarray(h, np.float64) for h in holes])
    else:
        vertices, triangles = points, b.triangulate(points)
    return tuple(tuple(tuple(map(float, pt)) for pt in vertices[t]) for t in triangles)


_CAR = ((-.56, -.19), (-.56, .015), (-.47, .13), (-.40, .34), (-.32, .42), (.32, .42),
        (.40, .34), (.47, .13), (.56, .015), (.56, -.19), (.47, -.19), (.47, -.32),
        (.29, -.32), (.29, -.19), (-.29, -.19), (-.29, -.32), (-.47, -.32), (-.47, -.19))
_WINDSCREEN = ((-.355, .12), (.355, .12), (.304, .325), (-.304, .325))
_TRUCK = ((-.60, -.20), (-.60, .42), (.14, .42), (.14, .28), (.31, .28), (.46, .11),
          (.59, .025), (.59, -.20))
_TRUCK_WINDOW = ((.215, .064), (.215, .217), (.294, .217), (.415, .064))
_RIDER = ((-.41, -.065), (-.33, .04), (-.14, .04), (-.05, .18), (.09, .35), (.15, .36),
          (.245, .20), (.38, .20), (.40, .115), (.25, .105), (.36, -.056), (.27, -.09),
          (.138, .06), (.05, -.035), (.12, -.166), (-.065, -.166), (-.13, -.05), (-.24, -.12),
          (-.34, -.12))
_MOPED = ((-.38, -.072), (-.32, .112), (-.23, .142), (-.21, .335), (-.10, .344),
          (-.021, .203), (.222, .229), (.264, .275), (.337, .251), (.301, .188), (.38, -.091),
          (.285, -.103), (.181, .106), (.145, -.141), (-.182, -.149), (-.267, -.101))
_WALKER = ((-.41, -.54), (-.19, -.20), (-.10, .029), (-.20, .065), (-.343, -.105),
           (-.439, -.043), (-.265, .196), (-.07, .36), (.06, .37), (.21, .24), (.30, .082),
           (.438, .109), (.452, .004), (.242, -.035), (.099, .124), (.079, -.085),
           (.244, -.309), (.299, -.566), (.150, -.596), (.091, -.365), (-.036, -.205),
           (-.076, -.367), (-.278, -.620))
_HORN = ((-.46, -.14), (-.37, -.20), (-.275, -.195), (-.19, -.11), (-.085, -.085), (.085, -.085),
         (.48, -.29), (.57, -.29), (.57, .29), (.48, .29), (.085, .085), (-.085, .085),
         (-.19, .11), (-.275, .195), (-.37, .20), (-.46, .14), (-.50, .065), (-.50, -.065))
_TRACTOR = ((-.51, -.10), (-.51, .18), (-.33, .285), (-.03, .285), (-.03, .407), (.048, .407),
            (.048, .14), (.183, .14), (.183, .30), (.235, .30), (.235, .14), (.555, .14),
            (.558, -.126), (.386, -.126), (.263, -.212), (-.078, -.212), (-.15, -.10))
_BUS = ((-.64, -.24), (-.64, .30), (-.57, .40), (.48, .40), (.60, .30), (.63, .03),
        (.63, -.24))
_TURN = ((-.256, -.666), (-.044, -.666), (-.044, .084), (.343, .084), (.343, -.028),
         (.68, .19), (.343, .408), (.343, .296), (-.256, .296))
_UTURN = ((.40, -.62), (.19, -.62), (.19, .16), (.12, .29), (0., .33), (-.12, .29),
          (-.19, .16), (-.19, -.02), (-.075, -.02), (-.29, -.42), (-.505, -.02), (-.40, -.02),
          (-.40, .16), (-.33, .36), (-.194, .49), (0., .55), (.194, .49), (.33, .36), (.40, .16))
_STRAIGHT_OR_TURN = ((-.247, -.666), (-.043, -.666), (-.043, -.08), (.337, -.08), (.337, -.20),
                     (.67, .022), (.337, .245), (.337, .122), (-.043, .122), (-.043, .394),
                     (.076, .394), (-.145, .725), (-.368, .394), (-.247, .394))
_LEFT_OR_RIGHT = ((-.106, -.645), (.106, -.645), (.106, .045), (.367, .045), (.367, -.076),
                  (.702, .151), (.367, .376), (.367, .257), (-.367, .257), (-.367, .376),
                  (-.702, .151), (-.367, -.076), (-.367, .045), (-.106, .045))

# M6a silhouette drawn as a flatbed, raised boom and trailing vehicle.
_TOW_ART = (
    ((-.87, -.27), (-.40, -.27), (-.40, .02), (-.87, .02)),
    ((-.76, .02), (-.46, .02), (-.46, .15), (-.64, .15), (-.76, .08)),
    _line((-.53, .05), (-.15, .43), .072),
    _line((-.15, .43), (-.023, .16), .022),
    ((-.07, .015), (.70, -.25), (.80, -.12), (.03, .14)),
    ((.08, .115), (.67, -.087), (.52, .135), (.29, .21)),
    _circle(.107, -.61, -.314, 12),
    _circle(.085, .11, -.068, 12),
    _circle(.085, .61, -.242, 12),
)


def _direction_arrow(code):
    diagonal = dmath.sqrt(.5)
    simple = {'B21-1': (1., 0.), 'B21-2': (-1., 0.), 'B21A1': (diagonal, -diagonal),
              'B21A2': (-diagonal, -diagonal), 'B21B': (0., 1.)}
    if code in simple:
        return _arrow(*simple[code], .72, .109, .263)
    if code == 'B21E':
        return _LEFT_OR_RIGHT
    profile = _TURN if code in ('B21C1', 'B21C2') else _STRAIGHT_OR_TURN
    return profile if code.endswith('1') else tuple((-x, z) for x, z in reversed(profile))


def _chained_tyre():
    """Original vector construction of the B26 tread, sidewall and chain links."""
    angles = tuple(i*math.tau/16 for i in range(16))
    side = tuple((.175+.365*dmath.cos(a), .650*dmath.sin(a)) for a in angles)
    back = tuple((-.245+.315*dmath.cos(a), .666*dmath.sin(a)) for a in angles)
    inner = tuple((.175+.245*dmath.cos(a), .535*dmath.sin(a)) for a in angles)
    pieces = []
    for i, p in enumerate(side):
        j = (i+1) % len(side)
        pieces.append((p, side[j], inner[j], inner[i]))
    pieces.extend(_line(back[i], back[i+1], .055) for i in range(4, 12))
    for i in (4, 6, 8, 10, 12):
        start = back[i]
        end = side[i]
        mid = ((start[0]+end[0])*.5, (start[1]+end[1])*.5)
        dx, dz = end[0]-start[0], end[1]-start[1]
        gap = .058/math.hypot(dx, dz)
        pieces.append(_line(start, (mid[0]-dx*gap, mid[1]-dz*gap), .057))
        pieces.append(_line((mid[0]+dx*gap, mid[1]+dz*gap), end, .057))
        # A hole between the links stays the same blue as the background.
        outer = _circle(.078, *mid, 6)
        bore = _circle(.036, *mid, 6)
        for n, p in enumerate(outer):
            j = (n+1) % len(outer)
            pieces.append((p, outer[j], bore[j], bore[n]))
    return tuple(pieces)


@lru_cache(maxsize=10)
def _symbol(kind):
    if kind == 'car':
        headlamps = _circle(.052, -.394, -.012, 8), _circle(.052, .394, -.012, 8)
        return _triangulated(_CAR, (_WINDSCREEN, *headlamps))
    if kind == 'truck':
        body = _triangulated(_TRUCK, (_TRUCK_WINDOW,))
        return body+_triangulated(_circle(.114, -.339, -.254, 12))+_triangulated(_circle(.114, .385, -.254, 12))
    if kind in ('motorcycle', 'moped'):
        moped = kind == 'moped'
        frame, head_x, tyre = (_MOPED, -.136, .106) if moped else (_RIDER, .175, .124)
        wheels = tuple(t for x in (-.327, .33) for t in _triangulated(_circle(tyre, x, -.164, 12),
                                                                       (_circle(tyre*.45, x, -.164, 12),)))
        return _triangulated(frame)+_triangulated(_circle(.102, head_x, .412, 12))+wheels
    if kind == 'pedestrian':
        head = _triangulated(_circle(.124, .112, .514, 12))
        return _triangulated(_WALKER)+head
    if kind == 'horn':
        return _triangulated(_HORN)
    if kind == 'tractor':
        body = _triangulated(_TRACTOR)
        return (body+_triangulated(_circle(.229, -.312, -.189, 14), (_circle(.098, -.312, -.189, 12),))
                +_triangulated(_circle(.116, .397, -.215, 12), (_circle(.053, .397, -.215, 10),)))
    if kind == 'bus':
        windows = tuple(((x, .075), (x+.203, .075), (x+.203, .317), (x, .317))
                        for x in (-.543, -.274, -.005, .264))
        return (_triangulated(_BUS, windows)+_triangulated(_circle(.115, -.366, -.224, 12))
                +_triangulated(_circle(.115, .392, -.224, 12)))

    wheels = tuple(t for x in (-.376, .376) for t in _triangulated(_circle(.217, x, -.21, 14),
                                                                  (_circle(.146, x, -.21, 14),)))
    hub, rear, front = (-.064, -.21), (-.376, -.21), (.376, -.21)
    seat, crown, bar = (-.191, .236), (.236, .177), (.195, .398)
    lines = ((rear, hub, .063), (hub, seat, .061), (seat, rear, .060), (seat, crown, .061),
             (hub, crown, .061), (front, bar, .067), ((.195, .398), (.353, .398), .064),
             ((-.281, .258), (-.105, .258), .077))
    return wheels+tuple(t for a, b, w in lines for t in _triangulated(_line(a, b, w)))


def _symbol_layout(code):
    if code in _MOTOR_RESTRICTION:
        if code == 'B7A':
            return (('motorcycle', .61, -.249, .282), ('car', .63, .257, -.250))
        return (('motorcycle', .46, -.284, .385), ('moped', .43, -.376, .075), ('car', .61, .257, -.250))
    if code in ('B22B', 'B41'):
        return (('pedestrian', .99, -.20, .018), ('pedestrian', .62, .355, -.148))
    if code in _END_OVERTAKING:
        return (('car' if code == 'B34' else 'truck', .52, -.343, -.017), ('car', .52, .343, -.017))
    kind = {'B8': 'truck', 'B9A': 'pedestrian', 'B9B': 'cycle', 'B9D': 'tractor', 'B9F': 'bus',
            'B9G': 'moped', 'B9H': 'motorcycle', 'B16': 'horn', 'B22A': 'cycle', 'B40': 'cycle',
            'C113': 'cycle', 'C114': 'cycle'}.get(code)
    return ((kind, 1., 0., 0.),) if kind else ()


@lru_cache(maxsize=len(CODES))
def _art(code):
    outer = _DIAMOND if code.startswith('AB') else _SQUARE if code in _CYCLE_INFORMATION else _CIRCLE
    regions = tuple((material, poly) for material, poly in _face_colours(code, outer) if len(poly) >= 3)
    ink = sm.WHITE if code in _BLUE else sm.BLACK
    marks = tuple((ink, _scale(tri, scale, x, z)) for kind, scale, x, z in _symbol_layout(code) for tri in _symbol(kind))
    if code in _DIRECTIONS:
        marks = tuple((sm.WHITE, tri) for tri in _triangulated(_direction_arrow(code)))
    elif code in _NO_TURNS:
        outline = _UTURN if code == 'B2C' else _direction_arrow('B21C2' if code == 'B2A' else 'B21C1')
        marks = tuple((sm.BLACK, tri) for tri in _triangulated(outline))
    elif code in ('B26', 'B44'):
        marks = tuple((sm.WHITE, piece) for piece in _chained_tyre())
    elif code == 'B15':
        oncoming = _arrow(0., -1., .619, .106, .209, -.282)
        own = _arrow(0., 1., .619, .062, .142, .282)
        marks = (tuple((sm.BLACK, tri) for tri in _triangulated(oncoming))
                 +tuple((sm.RED, tri) for tri in _triangulated(own)))
    slashed = ()
    if code == 'C114':
        _, stripe, _ = _split(_scale(outer, .947), _RISING, .126)
        slashed = (stripe,)
    elif code in _SLASH_ART:
        scale = .944 if code in _BLACK_SLASH else .947 if code in _END_OBLIGATION else .777
        stripe_base = _scale(outer, scale)
        if code == 'B33':
            # Several narrow diagonal bands leave the crossed-out figure legible.
            slashed = tuple(_clip(_clip(stripe_base, _RISING, n*.047-.014, 1.), _RISING, n*.047+.014, -1.)
                            for n in range(-3, 4))
        else:
            _, stripe, _ = _split(stripe_base, _FALLING if code in _NO_TURNS else _RISING, .126)
            slashed = (stripe,)
    return outer, regions, marks, slashed


def dimensions(code, size=.70):
    """Return the finished face's installed width and height in metres."""
    return (size, size) if code in CODES else None


def _speed_number(speed):
    try:
        value = float(speed)
    except (TypeError, ValueError, OverflowError):
        return None
    if isinstance(speed, bool) or not 1 <= value <= 130 or not value.is_integer():
        return None
    return int(value)


def _dates(mesh, code, centre_z, size, y):
    for label, x, z in _DATES[code]:
        mesh.text(label, centre_z+z*size/2., y, size*.125, size*.31, white=True,
                  x_offset=x*size/2., font_key='l1', centre_ink=True, printed=True)


def parking_plate(mesh, width, bottom, code, distance):
    """Draw a mapped tow-away or parking extent plaque and return its top."""
    import frroadmesh

    dx, dz = PARKING_EXTENTS.get(code, (1., 0.))
    w = max(.48, width*.76) if dx else .29
    h = (.29 if code == 'M6A' else .22 if dx else .28) + (.085 if distance else 0.)
    z = bottom+h/2.
    frroadmesh.board(mesh, w, h, z, sm.WHITE, sm.BLACK, r=.025)
    if distance:
        frroadmesh.lettering(mesh, distance, z+.095, .08, w-.076, mixed=True)
        z -= .041
    if code == 'M6A':
        pieces = tuple(_scale(poly, w*.452) for poly in _TOW_ART)
    else:
        length = w*.57 if dx else .16
        # A raised plate can display one arrow or a symmetric double arrow.
        if code in ('M8C', 'M8F'):
            pieces = tuple(_scale(_arrow(i*dx, i*dz, .63, .09, .37,
                                         i*dx*.61, i*dz*.61), length/2.5) for i in (-1, 1))
        else:
            pieces = (_scale(_arrow(dx, dz, .70, .10, .32), length/1.4),)
    for polygon in pieces:
        for triangle in _triangulated(polygon):
            mesh.face(sm.print_ink(sm.BLACK), [(x, INK_Y, z+height) for x, height in triangle])
    return bottom+h+.035


def draw(mesh, code, *, size=.70, centre_z=2.20, speed=None, frequency=None):
    """Append a metal-backed plate with its prescribed face and return success."""
    if code not in CODES or not math.isfinite(size) or size <= 0. or not math.isfinite(centre_z):
        return False
    if code == 'CE22':
        from frmotorwaymarkers import radio_face

        radio_face(mesh, centre_z, size, frequency or '107.7')
        return True
    if code in SPEED_CODES:
        speed = _speed_number(speed)
        if speed is None:
            return False

    if code == 'B6B2':
        import frroadmesh

        frroadmesh.board(mesh, size, size, centre_z, sm.WHITE, sm.RED, r=.035)
        diameter = size*.68
        for material, poly in _art('B6A2')[1]:
            mesh.face(sm.print_ink(material), [(x*diameter/2., INK_Y, centre_z+z*diameter/2.) for x, z in poly])
        _dates(mesh, code, centre_z, diameter, STRIPE_Y)
        return True

    outer, regions, marks, slashed = _art(code)
    radius = size/2.

    def point(v, y):
        return v[0]*radius, y, centre_z+v[1]*radius

    mesh.face(sm.METAL, [point(v, BACK_Y) for v in reversed(outer)])
    for a, b in zip(outer, outer[1:]+outer[:1]):
        mesh.face(sm.METAL, [point(a, FACE_Y), point(a, BACK_Y), point(b, BACK_Y), point(b, FACE_Y)])
    for material, poly in regions:
        mesh.face(material, [point(v, FACE_Y) for v in poly])

    for material, poly in marks:
        mesh.face(sm.print_ink(material), [point(v, INK_Y) for v in poly])
    if code in SPEED_CODES:
        mesh.text(str(speed), centre_z, INK_Y, size*.45, size*.66, white=(code != 'B33'), font_key='l1',
                  centre_ink=True, printed=True)
    if code in _DATES:
        _dates(mesh, code, centre_z, size, INK_Y)
    stripe = sm.BLACK if code in _BLACK_SLASH else sm.RED
    for polygon in slashed:
        mesh.face(sm.print_ink(stripe), [point(v, STRIPE_Y) for v in polygon])
    return True

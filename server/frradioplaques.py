"""Broadcaster coverage and shared CE22 operator plaque artwork."""

import math

import frroadmesh as art
import signmesh as sm


# Ownership is matched to published RRN sections. A motorway number alone can
# change both operator and broadcast several times, as on the A40 and A63.
# https://voyage.aprr.fr/autoroute-info/frequence-1077
# https://radio.vinci-autoroutes.com/page/autoroutes-couvertes
# https://www.legifrance.gouv.fr/jorf/id/JORFTEXT000053417910
# https://www.legifrance.gouv.fr/jorf/id/JORFTEXT000049990693
AUTOROUTE_INFO = 'Autoroute Info'
VINCI = 'VINCI Autoroutes'
SANEF = 'Sanef 107.7'
ATLANDES = 'Radio Atlandes Autoroute'
ALICORNE = 'Normandie Trafic'
OPERATORS = {
    'APRR': (AUTOROUTE_INFO, 'APRR'),
    'AREA': (AUTOROUTE_INFO, 'AREA'),
    'ADELAC': (AUTOROUTE_INFO, 'ADELAC'),
    'ALIAE': (AUTOROUTE_INFO, 'ALIAÉ'),
    'ALIENOR': (AUTOROUTE_INFO, "A'LIÉNOR"),
    'ATMB': (AUTOROUTE_INFO, 'ATMB'),
    'SFTRF': (AUTOROUTE_INFO, 'SFTRF'),
    'ATLANDES': (ATLANDES, 'ATLANDES'),
    'ALICORNE': (ALICORNE, 'NORMANDIE TRAFIC'),
    **{owner: (VINCI, 'VINCI AUTOROUTES') for owner in ('ASF', 'COFIROUTE', 'ESCOTA', 'ARCOUR', 'ARCOS')},
    **{owner: (SANEF, 'SANEF') for owner in ('SANEF', 'SAPN', 'ALBEA')},
}


def coverage(route, operator):
    """Broadcast and plaque known for a Ministry-confirmed motorway section."""
    if operator == 'DIRCE' and route == 'A 480':
        return AUTOROUTE_INFO, 'AUTOROUTE INFO'
    return OPERATORS.get(operator)


_ALIASES = {
    'VINCI': 'VINCI AUTOROUTES', 'RADIO VINCI AUTOROUTES': 'VINCI AUTOROUTES',
    'SANEF 107.7': 'SANEF', 'SANEF 107,7': 'SANEF',
    'ALIAE': 'ALIAÉ', 'ALIENOR': "A'LIÉNOR", "A'LIENOR": "A'LIÉNOR", "A'LIÉNOR": "A'LIÉNOR",
    'AUTOROUTE INFO 107.7': 'AUTOROUTE INFO', 'RADIO ATLANDES AUTOROUTE': 'ATLANDES',
}
_EXPLICIT = frozenset(OPERATORS) | {label for _, label in OPERATORS.values()} | {'INFO-ROUTE', 'AUTOROUTE INFO'}


def legend(value):
    """Read an explicit mapped supplement without guessing one from a bare CE22."""
    label = ' '.join((value or '').upper().replace('’', "'").split())
    label = _ALIASES.get(label, label)
    return label if label in _EXPLICIT else None


def _polygon(mesh, z, scale, colour, points):
    """Convex print geometry painted on the front of the supplement."""
    winding = sum(a[0]*b[1] - b[0]*a[1] for a, b in zip(points, (*points[1:], points[0])))
    if winding < 0.:
        points = points[::-1]
    y = art.BOARD_FACE_Y - sm.PRINT_GAP_M
    mesh.face(sm.print_ink(colour), [(x*scale, y, z+h*scale) for x, h in points])


def _stroke(mesh, z, scale, colour, points, width):
    for (ax, az), (bx, bz) in zip(points, points[1:]):
        norm = width / (2 * math.hypot(bx-ax, bz-az))
        dx, dz = (az-bz)*norm, (bx-ax)*norm
        _polygon(mesh, z, scale, colour, ((ax-dx, az-dz), (bx-dx, bz-dz), (bx+dx, bz+dz), (ax+dx, az+dz)))


def _disc(mesh, z, scale, colour, x, h, radius):
    points = tuple((x+radius*math.cos(i*math.tau/12), h+radius*math.sin(i*math.tau/12)) for i in range(12))
    _polygon(mesh, z, scale, colour, points)


def _eiffage(mesh, z, scale, label):
    # Shared angular ribbons on APRR, AREA and ADELAC plates.
    for stripe in (((-.37, -.075), (-.19, -.075), (-.166, -.036), (-.349, -.036)),
                   ((-.342, -.023), (-.159, -.023), (-.134, .016), (-.321, .016)),
                   ((-.314, .029), (-.127, .029), (-.098, .075), (-.289, .075))):
        _polygon(mesh, z, scale, sm.RED, stripe)
    art._italic_label(mesh, label, .126*scale, z, .149*scale, .50*scale, 'black')


def _vinci(mesh, z, scale):
    # Blue wordmark and red link, following the operator's roadside reference.
    # https://www.vinci-autoroutes.com/fr/actualites/securite/voyagez-en-toute-securite-en-hiver/
    for path in (((-.42, .06), (-.365, .004), (-.315, .06)),
                 ((-.279, .003), (-.279, .072)),
                 ((-.231, .003), (-.231, .072), (-.131, .003), (-.131, .072)),
                 ((.011, .072), (-.067, .072), (-.083, .058), (-.083, .018), (-.067, .003), (.011, .003)),
                 ((.058, .003), (.058, .072))):
        _stroke(mesh, z, scale, sm.BLUE, path, .027)
    art.lettering(mesh, 'AUTOROUTES', z-.066*scale, .040*scale, .37*scale, x=-.073*scale, mixed=True)
    _stroke(mesh, z, scale, sm.RED, ((.173, .009), (.236, .046), (.252, .099)), .050)
    _polygon(mesh, z, scale, sm.RED, ((.142, -.017), (.191, -.017), (.191, .033), (.142, .033)))
    _polygon(mesh, z, scale, sm.RED, ((.226, .067), (.277, .067), (.277, .125), (.226, .125)))
    _stroke(mesh, z, scale, sm.RED, ((.243, -.085), (.278, -.039), (.320, -.004)), .050)
    _polygon(mesh, z, scale, sm.RED, ((.218, -.111), (.268, -.111), (.268, -.061), (.218, -.061)))
    _disc(mesh, z, scale, sm.RED, .320, -.004, .034)


def _local_emblem(mesh, z, scale, label):
    if label == 'ATMB':
        _stroke(mesh, z, scale, sm.BLUE, ((-.417, -.036), (-.335, .082), (-.296, .023),
                                         (-.264, .053), (-.220, -.019)), .020)
        _stroke(mesh, z, scale, sm.RED, ((-.412, -.068), (-.313, -.045), (-.223, -.041)), .019)
    elif label == 'SFTRF':
        _disc(mesh, z, scale, sm.GREEN, -.322, .008, .069)
        _stroke(mesh, z, scale, sm.BLUE, ((-.407, -.067), (-.317, -.022), (-.238, .047)), .036)
    elif label == "A'LIÉNOR":
        _stroke(mesh, z, scale, sm.GREEN, ((-.411, -.069), (-.336, .083), (-.265, -.065)), .033)
        _stroke(mesh, z, scale, sm.BLUE, ((-.417, -.041), (-.350, -.009), (-.260, -.004)), .024)
    else:  # Atlandes' green, blue and yellow ribbons.
        for x, colour in ((-.397, sm.BLUE), (-.352, sm.GREEN), (-.307, sm.YELLOW)):
            _polygon(mesh, z, scale, colour, ((x, -.067), (x+.027, -.051),
                                               (x+.071, .074), (x+.040, .053)))
    art.lettering(mesh, label, z, .14*scale, .52*scale, x=.09*scale, mixed=True)


def draw(mesh, label, bottom, width):
    """Draw a named plaque at CE22 scale. Return its top, or None for plain text."""
    if label not in _EXPLICIT or label == 'INFO-ROUTE':
        return None
    scale = width/1.08
    height = .32*scale
    z = bottom + height/2
    board_width = width if label == 'VINCI AUTOROUTES' else .97*scale
    art.board(mesh, board_width, height, z, sm.WHITE, edge=sm.METAL, r=.041*scale)
    if label in ('APRR', 'AREA', 'ADELAC', 'ALIAÉ'):
        _eiffage(mesh, z, scale, label)
    elif label == 'VINCI AUTOROUTES':
        _vinci(mesh, z, scale)
    elif label in ('ATMB', 'SFTRF', "A'LIÉNOR", 'ATLANDES'):
        _local_emblem(mesh, z, scale, label)
    elif label in ('SANEF', 'NORMANDIE TRAFIC', 'AUTOROUTE INFO'):
        colour = sm.GREEN if label == 'NORMANDIE TRAFIC' else sm.RED
        _polygon(mesh, z, scale, colour, ((-.416, -.099), (.416, -.099), (.416, .099), (-.416, .099)))
        # Offset a second layer so the printed lettering always reads above its panel colour.
        art.lettering(mesh, 'sanef' if label == 'SANEF' else label, z, .13*scale, .75*scale,
                      white=True, mixed=True, face_y=art.BOARD_FACE_Y-sm.PRINT_GAP_M)
    else:
        # Explicit signed concession names such as SAPN keep their own legend.
        art.lettering(mesh, label, z, .146*scale, .75*scale, mixed=True)
    return bottom + height

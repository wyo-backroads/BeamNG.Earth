"""French landmark, locality and roadside facility plates drawn into a sign mesh.

All coordinates are metres. The approach sees the front along local -Y.
Scenic illustrations are original silhouettes with no per-sign textures.
"""

from dataclasses import dataclass
import math

import numpy as np

import dmath
import frroadmesh as fr
import signmesh as sm

SIGNATURE = 'fr-scenery-art-3'
BLUE = 'bne_fr_highway_blue'
YELLOW_GLYPH = 'bne_fr_highway_glyph_yellow'
BROWN = 'bne_fr_scenery_brown'
CREAM = 'bne_fr_sign_ink_scenic_cream'
OCHRE = 'bne_fr_sign_ink_scenic_ochre'
ART_Y = fr.BOARD_FACE_Y - sm.PRINT_GAP_M
TAB_GAP = .055
TAB_HEIGHT = .32
TRIANGLE_WIDTH = 1.35
TRIANGLE_HEIGHT = TRIANGLE_WIDTH * .8660254037844386
GROUND_CLEARANCE = {
    'tourist': 1.18, 'river': 1.42, 'viaduct': 1.42, 'next_service': 1.42,
    'regional_welcome': 1.47, 'crosswind': 1.55, 'truck_inspection': 1.53,
    'escape_ramp': 1.53, 'pull_over': 1.46, 'emergency_shoulder': 1.55,
}
MILLAU_NOTICE = ('laissez libre la bande', 'd’arrêt d’urgence',
                 'réservée aux véhicules', 'de secours')
MILLAU_VIDEO = ('Pour votre', 'sécurité', 'autoroute sous', 'vidéosurveillance')


@dataclass(frozen=True)
class _Plan:
    width: float
    body: float
    rows: tuple = ()
    tab: str = ''
    lines: tuple = ()

    @property
    def height(self):
        return self.body + (TAB_HEIGHT + TAB_GAP if self.tab else 0.)


def _colour(mesh, name):
    palette = getattr(mesh, 'materials', sm.MATERIALS)
    if name not in palette:
        palette = mesh.materials = [*palette, name]
    return palette.index(name)


def _wrapped(legend, max_width, cap, font='l1'):
    words = sm.clean(legend, uppercase=font != 'din').split()
    rows = []
    line = ''
    for word in words:
        combined = f'{line} {word}'.strip()
        if sm.measure(combined, font)[0] * cap <= max_width:
            line = combined
            continue
        if line:
            rows.append(line)
        while sm.measure(word, font)[0] * cap > max_width and len(word) > 1:
            limit = 1
            while limit < len(word) and sm.measure(word[:limit+1], font)[0] * cap <= max_width:
                limit += 1
            hyphen = max(word.rfind(mark, 0, limit) for mark in ('-', '‑', '–'))
            split = hyphen+1 if hyphen > 0 else limit
            rows.append(word[:split])
            word = word[split:]
        line = word
    if line:
        rows.append(line)
    return tuple(rows)


def _legend(legend, low, high, cap, margin, font='l1'):
    clean = sm.clean(legend, uppercase=font != 'din')
    width = min(high, max(low, sm.measure(clean, font)[0] * cap + margin))
    return width, _wrapped(clean, width - margin + 1e-8, cap, font)


def _distance(value):
    if value is None or not math.isfinite(value) or value < 1.:
        return ''
    if value < 1000.:
        return f'{round(value)} m'
    km = f'{value / 1000.:.1f}'.removesuffix('.0').replace('.', ',')
    return km + ' km'


def _plan(kind, legend, detail, distance_m):
    metres = _distance(distance_m)
    if kind == 'tourist' and sm.clean(legend):
        if detail.casefold() == 'dinoplagne':
            return _Plan(2.72, 3.66, (legend, 'empreintes'))
        width, rows = _legend(legend, 3.50, 5.20, .34, .56, 'din')
        return _Plan(width, 1.44 + .46 * len(rows), rows)
    if kind == 'viaduct' and detail == 'millau' and sm.clean(legend):
        return _Plan(3.02, 2.13, (legend, 'longueur : 2,5 km', 'Le Tarn'))
    if kind == 'emergency_shoulder':
        return _Plan(3.05, 1.81, MILLAU_NOTICE)
    if kind in ('river', 'viaduct') and sm.clean(legend):
        margin = 1.02 if kind == 'river' else .44
        width, rows = _legend(legend, 1.62, 4.25, .30, margin, 'din')
        return _Plan(width, .26 + .39 * len(rows), rows, sm.clean(detail, False) or metres)
    if kind == 'regional_welcome' and sm.clean(legend):
        width, rows = _legend(legend, 2.60, 4.60, .34, .56)
        return _Plan(width, .65 + .46 * len(rows), rows)
    if kind == 'next_service' and metres:
        width, rows = _legend(legend, 3.12, 4.92, .25, .49, 'din')
        subhead = {'services': 'DE SERVICES', 'rest_area': 'DE REPOS'}.get(detail, '')
        return _Plan(width, 1.18 + (.33 if subhead else 0.) + .33 * len(rows),
                     rows, lines=('PROCHAINE AIRE', subhead, metres))
    if kind == 'crosswind':
        return _Plan(TRIANGLE_WIDTH, TRIANGLE_HEIGHT, tab=metres)
    if kind == 'truck_inspection':
        return _Plan(2.77, 1.04, tab=metres)
    if kind == 'escape_ramp':
        return _Plan(1.25, 1.25, tab=metres)
    if kind == 'pull_over':
        return _Plan(1.00, 1.00, tab=metres or ('SOS' if detail.casefold() == 'sos' else ''))
    return _Plan(0., 0.)


def size(kind, legend='', *, detail='', distance_m=None):
    """Return the full face envelope, including any explicitly supplied tab."""
    plan = _plan(kind, legend, detail, distance_m)
    return plan.width, plan.height


def _ccw(points):
    p = np.asarray(points, float)
    q = np.roll(p, -1, axis=0)
    twice_area = np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])
    return p if twice_area >= 0. else p[::-1]


def _paint(mesh, material, points, y=ART_Y):
    from buildings import triangulate

    outline = _ccw(points)
    for triangle in triangulate(outline):
        mesh.face(material, [(x, y, z) for x, z in outline[triangle]])


def _rect(mesh, material, x0, x1, z0, z1, y=ART_Y):
    mesh.face(material, [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)])


def _text_rows(mesh, rows, x, z, cap, width, pitch, *, mixed=False, ink=None):
    for line in rows:
        start = len(mesh.tm)
        fr.lettering(mesh, line, z, cap, width, white=True, x=x, mixed=mixed)
        if ink is not None:
            mesh.tm[start:] = [ink] * (len(mesh.tm) - start)
        z -= pitch


# Normalized silhouettes within a common art window, with independent ink regions.
_SCENES = {
    'canal': (
        (OCHRE, ((-.99, .04), (-.99, .34), (-.84, .39), (-.68, .36), (-.54, .44),
                 (-.42, .38), (-.30, .42), (-.15, .35), (-.56, .04))),
        (OCHRE, ((.55, .04), (.11, .35), (.34, .39), (.46, .52), (.58, .43),
                 (.70, .48), (.84, .41), (.99, .45), (.99, .04))),
        (CREAM, ((-.51, .08), (-.25, .123), (.16, .12), (.46, .076), (.16, .085),
                 (-.09, .073), (-.32, .083))),
        (CREAM, ((-.30, .19), (-.09, .221), (.14, .20), (.34, .177), (.13, .184),
                 (-.06, .192), (-.20, .173))),
        (CREAM, ((-.22, .30), (-.05, .318), (.17, .294), (.061, .291), (-.09, .30))),
        (CREAM, ((-.20, .385), (-.20, .423), (-.11, .482), (-.04, .481), (-.04, .464),
                 (.046, .464), (.046, .508), (.075, .508), (.075, .462), (.16, .462),
                 (.187, .408), (.18, .385))),
        (OCHRE, ((-.80, .43), (-.80, .54), (-.84, .54), (-.795, .72), (-.756, .54),
                 (-.782, .54), (-.782, .43))),
        (OCHRE, ((.77, .46), (.77, .62), (.72, .62), (.784, .83), (.842, .62), (.80, .62), (.80, .46))),
    ),
    'mountain': (
        (OCHRE, ((-.99, .05), (-.83, .28), (-.59, .67), (-.64, .48), (-.54, .52),
                 (-.39, .34), (-.23, .42), (-.09, .60), (-.04, .53), (.02, .66), (.09, .58),
                 (.20, .71), (.34, .52), (.40, .55), (.58, .27), (.74, .30), (.99, .05))),
        (CREAM, ((-.64, .48), (-.59, .67), (-.50, .55), (-.54, .52))),
        (CREAM, ((-.09, .60), (.15, .93), (.34, .64), (.40, .55), (.34, .52), (.20, .71),
                 (.09, .58), (.02, .66), (-.04, .53))),
        (CREAM, ((.51, .43), (.62, .61), (.72, .49), (.66, .50), (.60, .46), (.56, .49))),
        (CREAM, ((-.89, .10), (-.63, .13), (-.39, .11), (-.23, .130), (.08, .103), (.25, .115),
                 (.49, .092), (.77, .107), (.897, .085), (.55, .072), (.26, .081), (-.20, .091), (-.53, .087))),
    ),
    'chateau': (
        (OCHRE, ((-.99, .05), (-.80, .22), (-.53, .25), (-.36, .22), (-.16, .27), (.07, .25),
                 (.30, .225), (.51, .25), (.75, .18), (.99, .05))),
        (CREAM, ((-.72, .25), (-.72, .58), (-.76, .58), (-.76, .675), (-.69, .675), (-.69, .622),
                 (-.61, .622), (-.61, .675), (-.53, .675), (-.53, .58), (-.57, .58), (-.57, .25))),
        (CREAM, ((-.49, .25), (-.49, .54), (-.25, .72), (.08, .72), (.30, .54), (.30, .25),
                 (.048, .25), (.048, .40), (.010, .44), (-.04, .44), (-.084, .40), (-.084, .25))),
        (OCHRE, ((-.52, .553), (-.259, .746), (.096, .746), (.33, .553), (.30, .553),
                 (.084, .717), (-.25, .717), (-.49, .540))),
        (CREAM, ((.37, .25), (.37, .64), (.33, .64), (.33, .725), (.396, .725), (.396, .68),
                 (.462, .68), (.462, .725), (.55, .725), (.55, .64), (.51, .64), (.51, .25))),
        (CREAM, ((.36, .763), (.438, .885), (.528, .763))),
        (OCHRE, ((-.37, .31), (-.29, .31), (-.29, .46), (-.33, .50), (-.37, .46))),
        (OCHRE, ((.14, .32), (.22, .32), (.22, .46), (.18, .50), (.14, .46))),
    ),
    'vineyard': (
        (OCHRE, ((-.99, .34), (-.88, .44), (-.63, .42), (-.43, .53), (-.24, .46),
                 (.07, .59), (.25, .52), (.53, .58), (.77, .51), (.99, .54), (.99, .41))),
        (CREAM, ((-.99, .055), (-.88, .055), (-.49, .38), (-.55, .38))),
        (CREAM, ((-.66, .055), (-.54, .055), (-.34, .385), (-.425, .382))),
        (CREAM, ((-.32, .055), (-.20, .055), (-.205, .390), (-.274, .387))),
        (CREAM, ((.025, .055), (.148, .055), (-.038, .392), (-.115, .391))),
        (CREAM, ((.37, .055), (.493, .055), (.130, .397), (.049, .394))),
        (CREAM, ((.719, .055), (.847, .055), (.29, .401), (.211, .398))),
        (CREAM, ((.66, .66), (.65, .77), (.73, .84), (.83, .87), (.88, .83), (.81, .72), (.73, .66))),
        (CREAM, ((.46, .70), (.49, .804), (.58, .846), (.66, .84), (.64, .746), (.55, .685))),
    ),
    '': (
        (OCHRE, ((-.99, .05), (-.80, .23), (-.48, .29), (-.20, .44), (.115, .51),
                 (.38, .39), (.63, .48), (.78, .26), (.99, .05))),
        (CREAM, ((-.92, .11), (-.48, .15), (-.32, .23), (.07, .22), (.30, .29), (.65, .31),
                 (.37, .243), (.08, .17), (-.31, .183), (-.48, .105), (-.82, .07))),
    ),
}


def _scenic_art(mesh, detail, width, z):
    palette = {name: _colour(mesh, name) for name in (CREAM, OCHRE)}
    for name, shape in _SCENES.get(detail, _SCENES['']):
        _paint(mesh, palette[name], [(x * width * .421, z + h * 1.09) for x, h in shape])


_DINO_HILLS = (
    ((-1.24, 1.2), (-1.24, 2.10), (-1.02, 2.31), (-.78, 2.23), (-.52, 2.50),
     (-.28, 2.37), (.03, 2.17), (.19, 2.25), (.48, 2.06), (.75, 2.28),
     (1.04, 2.15), (1.24, 2.23), (1.24, 1.20)),
    ((-1.24, 1.20), (-1.24, 1.80), (-.76, 1.95), (-.42, 1.81), (-.17, 1.91),
     (.14, 1.74), (.38, 1.88), (.73, 1.76), (1.24, 1.86), (1.24, 1.20)),
)
_PTEROSAUR = ((-.98, 2.73), (-.76, 2.94), (-.38, 2.88), (-.14, 2.74),
             (.07, 2.87), (.22, 3.05), (.31, 3.29), (.42, 3.42), (.57, 3.38),
             (.72, 3.46), (.68, 3.31), (.96, 3.27), (.71, 3.16), (.61, 2.99),
             (.51, 2.79), (.31, 2.60), (.12, 2.54), (-.04, 2.40), (-.11, 2.47),
             (-.28, 2.42), (-.28, 2.50), (-.43, 2.55), (-.61, 2.70), (-.78, 2.62))
_DINO_TRACK = ((-.07, -.35), (-.22, -.24), (-.25, -.07), (-.44, .14),
               (-.40, .24), (-.14, .13), (-.08, .40), (.01, .47), (.11, .35),
               (.16, .16), (.40, .30), (.45, .20), (.33, .01), (.20, -.08),
               (.16, -.27), (.07, -.34))


def _dinoplagne(mesh, face_bottom, width, rows):
    gold, cream, brown = (_colour(mesh, name) for name in (OCHRE, CREAM, BROWN))
    dark = sm.print_ink(sm.BLACK)
    _rect(mesh, gold, -1.24, 1.24, face_bottom+1.20, face_bottom+3.54)
    for layer, (colour, hill) in enumerate(zip((cream, brown), _DINO_HILLS), 1):
        _paint(mesh, colour, [(x, z+face_bottom) for x, z in hill], ART_Y-.002*layer)
    _paint(mesh, dark, [(x, z+face_bottom) for x, z in _PTEROSAUR], ART_Y-.004)
    tracks = ((.40, 1.45, .61, -.27), (-.21, 1.76, .48, .24),
              (.13, 2.06, .34, -.23), (-.29, 2.35, .25, .21))
    for x, z, scale, angle in tracks:
        c, s = dmath.cos(angle), dmath.sin(angle)
        outline = [(x+scale*(a*c-b*s), face_bottom+z+scale*(a*s+b*c)) for a, b in _DINO_TRACK]
        _paint(mesh, cream, outline, ART_Y-.006)
    _text_rows(mesh, rows, 0., face_bottom+.81, .31, width-.30, .42, mixed=True)


def _waves(mesh, x, z, levels=(-.066, .066)):
    white = sm.print_ink(sm.WHITE)
    samples = np.linspace(-.245, .245, 19)
    heights = [.038 * dmath.sin(4. * math.pi * i / 18) for i in range(19)]
    for level in levels:
        outline = [(x + a, z + level + b - .021) for a, b in zip(samples, heights)]
        outline.extend((x + a, z + level + b + .021) for a, b in zip(samples[::-1], heights[::-1]))
        _paint(mesh, white, outline)


def _triangle_outline(width, height, centre):
    corners = np.array([[-width / 2, centre - height / 2],
                        [width / 2, centre - height / 2], [0., centre + height / 2]])
    for i, p in enumerate(corners):
        a = p + (corners[i - 1] - p) * .092
        b = p + (corners[(i + 1) % 3] - p) * .092
        for t in np.linspace(0., 1., 5):
            yield (1-t)*(1-t)*a + 2*t*(1-t)*p + t*t*b


def _wind_triangle(mesh, z):
    outer = np.asarray(list(_triangle_outline(TRIANGLE_WIDTH, TRIANGLE_HEIGHT, z)))
    pivot = np.array([0., z - TRIANGLE_HEIGHT / 6])
    trim, inner = [pivot + scale * (outer - pivot) for scale in (.957, .740)]
    face = [(x, fr.BOARD_FACE_Y, zz) for x, zz in outer]
    back = [(x, .025, zz) for x, zz in outer]
    mesh.face(sm.METAL, back[::-1])
    for i, a in enumerate(face):
        j = (i + 1) % len(face)
        mesh.face(sm.METAL, (a, back[i], back[j], face[j]))
    for a, b, mat in ((outer, trim, sm.WHITE), (trim, inner, sm.RED)):
        for i, point in enumerate(a):
            j = (i + 1) % len(a)
            mesh.face(mat, [(x, fr.BOARD_FACE_Y, zz) for x, zz in (point, a[j], b[j], b[i])])
    mesh.face(sm.WHITE, [(x, fr.BOARD_FACE_Y, zz) for x, zz in inner])

    _rect(mesh, sm.print_ink(sm.BLACK), -.218, -.193, z-.299, z+.011)
    lengths = (-.193, -.102, -.010, .075, .15, .214)
    high = (z+.012, z+.005, z-.012, z-.032, z-.051, z-.064)
    low = (z-.204, z-.190, z-.177, z-.163, z-.141, z-.124)
    for i in range(len(lengths)-1):
        if i % 2 == 0:
            _paint(mesh, sm.print_ink(sm.RED), ((lengths[i], low[i]), (lengths[i+1], low[i+1]),
                                              (lengths[i+1], high[i+1]), (lengths[i], high[i])))


def _escape(mesh, z, detail):
    sign = -1. if detail.casefold() == 'left' else 1.
    white, red = sm.print_ink(sm.WHITE), sm.print_ink(sm.RED)
    main = ((-.040, -.437), (.074, -.437), (.074, -.131), (.036, .040),
            (-.036, .150), (-.175, .258), (-.182, .345), (-.304, .345),
            (-.301, .213), (-.126, .061), (-.076, -.044), (-.040, -.155))
    branch = ((.043, -.270), (.116, -.204), (.210, -.096), (.267, -.036),
              (.343, -.036), (.343, -.143), (.214, -.181), (.074, -.347))
    _paint(mesh, white, [(sign*x, z+a) for x, a in main])
    _paint(mesh, white, [(sign*x, z+a) for x, a in branch])
    for row in range(4):
        for column in range(3):
            x0, x1 = sorted((sign*(.188 + column*.071), sign*(.188 + (column+1)*.071)))
            _rect(mesh, white if (row+column) % 2 else red, x0, x1,
                  z-.017 + row*.102, z-.017 + (row+1)*.102)


def _refuge(mesh, z, detail):
    sign = -1. if detail.casefold() == 'left' else 1.
    white = sm.print_ink(sm.WHITE)
    # C8 shows the dashed lane marking, plus a continuous edge widened on the bay side.
    low, high = sorted((sign * -.148, sign * -.085))
    for start, end in ((-.383, -.258), (-.181, -.034), (.044, .196), (.274, .370)):
        _rect(mesh, white, low, high, z+start, z+end)
    edge = ((.006, -.372), (.070, -.372), (.070, -.220), (.229, -.145), (.229, .145),
            (.070, .220), (.070, .372), (.006, .372), (.006, .205), (.165, .101),
            (.165, -.101), (.006, -.205))
    _paint(mesh, white, [(sign*x, z+a) for x, a in edge])


def _truck(mesh, z, width):
    white = sm.print_ink(sm.WHITE)
    x = -width / 2 + .44
    outlines = (((-.254, -.086), (.26, -.086), (.26, .021), (.204, .098), (.089, .098),
                 (.089, .152), (-.254, .152)),
                ((-.193, -.091), (-.117, -.091), (-.117, -.159), (-.193, -.159)),
                ((.117, -.091), (.193, -.091), (.193, -.159), (.117, -.159)))
    for shape in outlines:
        _paint(mesh, white, [(x+dx, z+h) for dx, h in shape])


def _supports(mesh, offsets, bases, bottom, top, tab_z=None):
    upper = bottom + min(.70, (top-bottom)*.56)
    rail_z = bottom + min(.39, (top-bottom)*.32)
    for x, base in zip(offsets, bases):
        mesh.box(sm.METAL, (x, .082, (upper+base-.16)/2), (.043, .045, (upper-base+.16)/2))
        mesh.box(sm.METAL, (x, .055, rail_z), (.079, .034, .045))
    if tab_z is None:
        return
    if len(offsets) > 1 or abs(offsets[0]) > .02:
        # Carry a narrow centre tab from a rail behind the main face.
        left, right = min(0., *offsets)-.04, max(0., *offsets)+.04
        mesh.box(sm.METAL, ((left+right)/2, .064, rail_z), ((right-left)/2, .040, .040))
        mesh.box(sm.METAL, (0., .052, (tab_z+rail_z)/2), (.027, .030, (rail_z-tab_z)/2+.025))
    mesh.box(sm.METAL, (0., .054, tab_z), (.065, .033, .045))


def _millau_legend(mesh, text, x, z, cap, width):
    from frhighwaysigns import text as italic_text

    italic_text(mesh, text, x, z, cap, width, 'grey', italic=True, font='din', y=ART_Y)


def _millau_board(mesh, plan, bottom, *, emergency):
    width, height = plan.width, plan.body
    black, pale = sm.BLACK, _colour(mesh, YELLOW_GLYPH)
    if emergency:
        fr.board(mesh, width, height, bottom + height/2., black, edge=pale, r=.035)
        for row, z, cap in zip(plan.rows, (1.46, 1.05, .59, .28), (.26, .26, .19, .19)):
            _millau_legend(mesh, row, 0., bottom+z, cap, width-.26)
        return
    fr.board(mesh, width, .90, bottom+1.68, black, r=.025)
    _millau_legend(mesh, plan.rows[0], 0., bottom+1.82, .31, width-.33)
    _millau_legend(mesh, plan.rows[1], 0., bottom+1.45, .22, width-.36)
    fr.board(mesh, width, .49, bottom+.94, black, r=.025)
    _waves(mesh, -.95, bottom+.94, (-.11, 0., .11))
    _millau_legend(mesh, plan.rows[2], .31, bottom+.94, .28, 1.48)
    # The narrow plaque attaches to the left-hand post.
    x, video_width = -.92, .94
    mesh.box(sm.METAL, (x, .002, bottom+.30), (video_width/2, .026, .30))
    _rect(mesh, pale, x-video_width/2, x+video_width/2, bottom, bottom+.60, y=fr.BOARD_FACE_Y)
    _rect(mesh, black, x-video_width/2+.023, x+video_width/2-.023, bottom+.024, bottom+.576,
          y=fr.BOARD_FACE_Y-.002)
    for row, z in zip(MILLAU_VIDEO, (.49, .37, .25, .13)):
        _millau_legend(mesh, row, x, bottom+z, .078, video_width-.12)


def draw(mesh, kind, centre, travel, *, legend='', detail='', distance_m=None, post_z=None,
         bottom=None, post_offsets=None):
    """Draw one plate set with planted posts. Heights and post samples are absolute Z."""
    plan = _plan(kind, legend, detail, distance_m)
    if not plan.width:
        return False
    position = np.asarray(centre, float)
    direction = np.asarray(travel, float)[:2]
    if position.shape != (3,) or direction.shape != (2,) or not np.isfinite(position).all():
        return False
    if not np.isfinite(direction).all() or np.max(np.abs(direction)) < 1e-8:
        return False
    post_offsets = post_offsets if post_offsets is not None else ((0.,) if plan.width <= 2. else (-.30, .30))
    offsets = np.asarray(post_offsets, float) * plan.width
    if not offsets.size or not np.isfinite(offsets).all() or np.any(np.abs(offsets)+.08 >= plan.width/2):
        return False
    bases = np.asarray(position[2] if post_z is None else post_z, float)
    if bases.ndim == 0:
        bases = np.full(len(offsets), bases)
    if bases.shape != offsets.shape or not np.isfinite(bases).all():
        return False
    low = GROUND_CLEARANCE[kind] if bottom is None else bottom-position[2]
    bases = bases-position[2]
    if not math.isfinite(low) or np.any(bases > low-.15):
        return False

    mesh.transform(position, direction)
    width, height = plan.width, plan.body
    face_bottom = low + (TAB_HEIGHT + TAB_GAP if plan.tab else 0.)
    z = face_bottom + height / 2
    tab_z = low + TAB_HEIGHT/2 if plan.tab else None
    millau = kind == 'viaduct' and detail == 'millau'
    _supports(mesh, offsets, bases, face_bottom + (1.23 if millau else 0.), face_bottom+height, tab_z)
    if kind == 'emergency_shoulder' or millau:
        _millau_board(mesh, plan, face_bottom, emergency=kind == 'emergency_shoulder')
        return True
    if plan.tab:
        tab_width = min(width, max(.67, min(2.45, sm.measure(plan.tab, 'din')[0]*.18+.26)))
        fr.board(mesh, tab_width, TAB_HEIGHT, tab_z, sm.WHITE, r=.026)
        fr.lettering(mesh, plan.tab, tab_z, .18, tab_width-.16, mixed=True)
    if kind == 'crosswind':
        _wind_triangle(mesh, z)
        return True
    if kind == 'tourist':
        fr.board(mesh, width, height, z, _colour(mesh, BROWN), edge=_colour(mesh, CREAM), r=.065)
        if detail.casefold() == 'dinoplagne':
            _dinoplagne(mesh, face_bottom, width, plan.rows)
            return True
        _scenic_art(mesh, detail.casefold(), width, face_bottom+height-1.30)
        _text_rows(mesh, plan.rows, 0., face_bottom+height-1.51, .34, width-.54, .46, mixed=True)
        return True
    if kind in ('river', 'viaduct'):
        fr.board(mesh, width, height, z, sm.BLACK, r=.035)
        is_river = kind == 'river'
        if is_river:
            _waves(mesh, -width / 2 + .405, z)
        _text_rows(mesh, plan.rows, .33 if is_river else 0., face_bottom+height-.325,
                   .30, width-(1.02 if is_river else .44), .39, mixed=True)
        return True
    edge = sm.YELLOW if kind == 'regional_welcome' else sm.WHITE
    fr.board(mesh, width, height, z, _colour(mesh, BLUE), edge=edge, r=.045)
    if kind == 'regional_welcome':
        yellow = _colour(mesh, YELLOW_GLYPH)
        _text_rows(mesh, ('Bienvenue',), 0., face_bottom+height-.285, .235, width-.44, .31, mixed=True, ink=yellow)
        _text_rows(mesh, plan.rows, 0., face_bottom+height-.685, .34, width-.54, .46, ink=yellow)
    elif kind == 'next_service':
        title, subtype, distance = plan.lines
        high = face_bottom+height
        _text_rows(mesh, (title, subtype) if subtype else (title,), 0., high-.30, .235, width-.44, .31)
        dist_z = high-(1.075 if subtype else .735)
        _text_rows(mesh, (distance,), 0., dist_z, .38, width-.46, .40, mixed=True)
        _text_rows(mesh, plan.rows, 0., dist_z-.43, .25, width-.45, .33, mixed=True)
    elif kind == 'truck_inspection':
        _truck(mesh, z, width)
        _text_rows(mesh, ('CONTRÔLE', 'POIDS LOURDS'), .31, z+.19, .245, width-.95, .365)
    elif kind == 'escape_ramp':
        _escape(mesh, z, detail)
    elif kind == 'pull_over':
        _refuge(mesh, z, detail)
    return True

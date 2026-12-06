"""French low-rise trade and industrial frontage kits on the native building shell."""
from typing import NamedTuple

import dmath

VERSION = 1
INDUSTRIAL = frozenset(('industrial', 'warehouse', 'manufacture', 'factory', 'hangar', 'depot', 'storage', 'workshop'))
RETAIL = frozenset(('retail', 'supermarket', 'shop', 'mall', 'hardware', 'garden_centre', 'doityourself'))
TYPED = INDUSTRIAL | RETAIL
MIN_FRONTAGE_M = 10.5


class Fit(NamedTuple):
    number: int
    paint: str | None


class Style(NamedTuple):
    body: str
    trim: str
    kind: str
    pitch: float
    door_width: float
    clerestory: bool


# Approval sheet I1–I12, in order. Ground details are on the building plane;
# the source roof and native collision shell remain authoritative.
STYLES = (
    Style('concrete', 'blue', 'logistics', 6.5, 3.45, True),
    Style('terracotta', 'charcoal', 'retail', 8.0, 2.20, False),
    Style('sand', 'olive', 'workshop', 6.6, 4.10, True),
    Style('silver', 'blue', 'units', 7.1, 3.05, False),
    Style('silver', 'blue', 'cold', 6.3, 3.40, False),
    Style('brick', 'charcoal', 'urban', 4.8, 3.00, True),
    Style('blue', 'ochre', 'parcels', 5.3, 3.15, True),
    Style('olive', 'sand', 'garden', 6.3, 2.60, False),
    Style('silver', 'charcoal', 'lab', 4.2, 2.50, True),
    Style('timber', 'olive', 'joinery', 9.3, 4.85, False),
    Style('silver', 'terracotta', 'materials', 6.9, 4.15, False),
    Style('sand', 'olive', 'works', 5.8, 3.30, False),
)

NAMED = (
    (5, ('frigorifi', 'frigo', 'cold storage', 'froid')),
    (7, ('messagerie', 'colis', 'tri postal')),
    (8, ('jardiner', 'outillage', 'bricolage', 'garden_centre', 'doityourself', 'hardware')),
    (9, ('laboratoire', 'laboratory', 'research')),
    (10, ('menuiser', 'scierie', 'joinery')),
    (11, ('matériaux', 'materiaux', 'building supplies')),
    (12, ('ateliers municip', 'services techniques', 'municipal workshop')),
)

MAPPED_MATERIALS = {
    'brick': 'BRICK_WALL', 'concrete': 'CONCRETE', 'cement': 'CONCRETE', 'precast': 'CONCRETE',
    'cement_block': 'CINDER', 'concrete_block': 'CINDER', 'cinder_block': 'CINDER', 'block': 'CINDER',
    'wood': 'SIDING', 'timber': 'SIDING', 'log': 'SIDING', 'wood_boards': 'SIDING',
    'timber_framing': 'SIDING', 'plastic': 'SIDING', 'vinyl': 'SIDING',
    'plaster': 'STUCCO', 'stucco': 'STUCCO', 'render': 'STUCCO',
    'metal': 'METALWALL', 'steel': 'METALWALL', 'aluminium': 'METALWALL', 'corrugated_iron': 'METALWALL',
}


def _finish(attrs, spec):
    """Actual source cladding survives the big-box fallback in buildings.plan."""
    import buildings as b

    name = str(attrs.get('facade_material') or '').lower()
    color = b.parse_color(attrs.get('facade_color'))
    if not name and color is None:
        return None
    material = b.STONE if name in b.STONE_FACADES else getattr(b, MAPPED_MATERIALS.get(name, ''), None)
    if material == b.METALWALL and name != 'corrugated_iron' and not spec.industrial:
        material = b.PANEL
    if name and material is None:
        return False  # unsupported and curtain-wall facades stay with native wall generation
    current, tone = b.LOOKS.get(spec.facade, (b.PANEL, (1., 1., 1.)))
    if color is not None:
        tone = b.facade_tone(color)
    return b.custom_look(material or b.PANEL, tone if color is not None or material == current else (1., 1., 1.))


def profile(spec, attrs, lat, lon):
    """Only typed businesses qualify. An industrial land-use polygon alone proves no building use."""
    cls = spec.cls
    if cls not in TYPED or spec.fr_detail == 'historic' or attrs.get('building_height') is not None or attrs.get('_parts_drawn') \
            or attrs.get('_fr_part') or attrs.get('bridge_part') or spec.deck or spec.portal or spec.porch \
            or (spec.min_h or 0.) > .05 or not 3.6 <= spec.height <= 16. or (spec.floors or 1) > 3 \
            or not 3 <= len(spec.ring) <= 64:
        return None
    lat, lon = attrs.get('_fr_location', (lat, lon))
    if lat is None or lon is None or not 41.3 < lat < 51.2 or not -5.3 < lon < 9.8:
        return None
    import countrybounds

    if countrybounds.bundled().at(lat, lon) != 'FR':
        return None
    paint = _finish(attrs, spec)
    if paint is False:
        return None
    lengths = [dmath.hypot(float(q[0]-p[0]), float(q[1]-p[1]))
               for p, q in zip(spec.ring, (*spec.ring[1:], spec.ring[0]))]
    wide = max(lengths)
    if not all(map(dmath.isfinite, lengths)) or wide < MIN_FRONTAGE_M:
        return None
    designation = ' '.join((cls, str(attrs.get('subtype') or ''), str(attrs.get('name') or ''))).casefold()
    for number, words in NAMED:
        if (cls in INDUSTRIAL or number == 8) and any(word in designation for word in words):
            return Fit(number, paint)
    seed = spec.seed or 0.
    if cls in RETAIL:
        number = 2
    elif str(attrs.get('facade_material') or '').lower() == 'brick':
        number = 6
    elif str(attrs.get('facade_material') or '').lower() in ('wood', 'timber', 'wood_boards'):
        number = 10
    elif cls in ('warehouse', 'hangar', 'depot', 'storage'):
        options = (1, 5, 7, 11) if wide >= 29. else (1, 5, 6)
        number = options[int(seed * len(options)) % len(options)]
    else:
        options = (3, 4, 10, 12) if wide >= 24. else (3, 10, 12)
        number = options[int(seed * len(options)) % len(options)]
    return Fit(number, paint)


# Existing material definitions and textures, with deterministic vertex tints.
TONES = {
    'concrete': ('CONCRETE', (.80, .79, .73)), 'silver': ('METALWALL', (.77, .79, .78)),
    'blue': ('METALWALL', (.30, .46, .56)), 'charcoal': ('METALWALL', (.24, .27, .28)),
    'olive': ('METALWALL', (.45, .54, .38)), 'ochre': ('METALWALL', (.76, .55, .29)),
    'sand': ('STUCCO', (.87, .81, .65)), 'terracotta': ('PANEL', (.68, .40, .28)),
    'timber': ('SIDING', (.60, .42, .26)), 'brick': ('BRICK_WALL', (.86, .75, .69)),
    'glass': ('bne_fr_house_glass', (.48, .61, .66)),
}
UNIT_TONES = ('olive', 'ochre', 'blue', 'terracotta')


def _face(mesh, edge, a, b, lo, hi, look, out=0.):
    """Local distances along a CCW building edge, outward offset never above 0.12 m."""
    x, y, u, v, _ = edge
    p, q = x + u*a + v*out, y + v*a - u*out
    r, s = x + u*b + v*out, y + v*b - u*out
    v0, v1 = lo / 2.8, hi / 2.8
    mesh.quad((p, q, lo), (r, s, lo), (r, s, hi), (p, q, hi),
              (a/2.8, v0), (b/2.8, v0), (b/2.8, v1), (a/2.8, v1), look)


def _glazing(mesh, edge, a, b, lo, hi, colors, mullions=0):
    frame, glass = colors['charcoal'], colors['glass']
    _face(mesh, edge, a, b, lo, hi, frame, .050)
    _face(mesh, edge, a + .08, b - .08, lo + .08, hi - .08, glass, .066)
    for i in range(1, mullions + 1):
        x = a + (b - a) * i / (mullions + 1)
        _face(mesh, edge, x-.032, x+.032, lo+.055, hi-.055, frame, .078)


def _shutter(mesh, edge, a, b, lo, hi, colors, skin):
    _face(mesh, edge, a-.13, b+.13, lo-.035, hi+.14, colors['charcoal'], .065)
    _face(mesh, edge, a, b, lo, hi, skin, .078)
    for portion in (.35, .69):
        z = lo + (hi - lo) * portion
        _face(mesh, edge, a+.025, b-.025, z, z+.023, colors['charcoal'], .093)


def _mullions(mesh, edge, a, b, lo, hi, colors):
    _glazing(mesh, edge, a, b, lo, hi, colors, min(9, int((b-a)/1.8)))
    _face(mesh, edge, a+.04, b-.04, lo+.47, lo+.53, colors['charcoal'], .091)


def _front(mesh, edge, style, colors, grade, top, use_palette):
    length = edge[4]
    h = top - grade
    band = colors[style.trim]
    cap = top - .14
    kind = style.kind
    rise = min(.68, h*.13)
    _face(mesh, edge, .19, length-.19, cap-rise, cap, band, .017)

    if kind in ('retail', 'garden', 'lab'):
        width = length * (.80 if kind == 'garden' else .68 if kind == 'lab' else .59)
        a, b = (length-width)/2, (length+width)/2
        _mullions(mesh, edge, a, b, grade+.37, grade+min(h*.55, 3.62), colors)
        if kind == 'garden':
            _glazing(mesh, edge, a, b, top-.30-h*.26, top-.30, colors, min(6, int(width/3.7)))
        if kind == 'lab':
            y = grade + h*.58
            _glazing(mesh, edge, a, b, y, y + h*.23, colors, min(8, int(width/2.1)))
        return

    n = min(6, max(1, int((length - 1.6) / style.pitch)))
    step = (length-1.2)/n
    wh = min(style.door_width, step * (.53 if kind == 'units' else .68)) / 2
    lo = grade + (.59 if kind in ('logistics', 'cold') else .12)
    hi = min(lo + (3.83 if kind in ('workshop', 'joinery') else 3.28), cap-rise-.12)
    z = grade + min(.56, h*.12)
    if use_palette:
        _face(mesh, edge, .26, length-.26, grade+.012, z, colors['concrete'], .014)
    if kind == 'cold':
        for i in range(3):
            z = cap-rise-.13-i*.16
            _face(mesh, edge, .20, length-.20, z, z+.062, band, .036)
        hi = min(hi,z-.13)
    for i in range(n):
        centre = .6 + (i+.5)*step
        if kind == 'units':
            _face(mesh, edge, centre-step*.46, centre+step*.46, grade+.14, cap-rise-.09,
                  colors[UNIT_TONES[i % len(UNIT_TONES)]], .030)
            nx = centre - step*.29
            _glazing(mesh, edge, nx-.39, nx+.39, grade+.42, grade+min(h*.49,2.37), colors, 1)
            centre += step*.12
        accent = band if kind in ('workshop', 'joinery', 'urban', 'works') else colors['silver']
        _shutter(mesh, edge, centre-wh, centre+wh, lo, hi, colors, accent)
        if style.clerestory and hi+.73 < cap-rise:
            _glazing(mesh, edge, centre-wh*.89, centre+wh*.89, hi+.29, min(cap-rise-.13,hi+.95), colors, 1)
        if kind in ('parcels', 'materials'):
            _face(mesh, edge, centre-step*.43, centre+step*.43, hi+.16, hi+.27, band, .113)


def walls(mesh, spec, ring, z0, z_eave, looks, *, lite=False):
    """Draw one native wall mesh. No auxiliary scene objects or collision geometry."""
    fit = spec.fr_commercial
    if fit is None or lite or len(ring) < 3 or not dmath.isfinite(z0) or not dmath.isfinite(z_eave) or z0 >= z_eave:
        return False
    edges = []
    for i in range(len(ring)):
        x, y = map(float, ring[i][:2])
        u, v = float(ring[(i+1) % len(ring)][0])-x, float(ring[(i+1) % len(ring)][1])-y
        length = dmath.hypot(u, v)
        if not dmath.isfinite(length):
            return False
        edges.append((x, y, u/length, v/length, length) if length > .01 else (x, y, 0., 0., 0.))
    front = next((i for i in spec.street or () if 0 <= i < len(edges) and edges[i][4] >= MIN_FRONTAGE_M), None)
    if front is None:
        front = max(range(len(edges)), key=lambda i: edges[i][4])
    if edges[front][4] < MIN_FRONTAGE_M:
        return False
    import buildings as b

    style = STYLES[fit.number-1]
    names = {'silver', 'concrete', 'glass', 'charcoal', style.body, style.trim}
    if style.kind == 'units':
        names.update(UNIT_TONES)
    colors = {}
    for name in sorted(names):
        material, rgb = TONES[name]
        if style.kind in ('retail', 'garden') and material == 'METALWALL':
            material = 'PANEL'
        colors[name] = looks[b.custom_look(getattr(b, material, material), rgb)]
    skin = looks[fit.paint] if fit.paint else colors[style.body]
    for edge in edges:
        if edge[4] > .01:
            _face(mesh, edge, 0., edge[4], z0, z_eave, skin)
    grade = z_eave - spec.height
    # Keep the storefront fascia and displays below the first row of upper windows.
    front_top = grade + min(spec.floor_h, b.GROUND_FLOOR_SHOP_M) if b._shop_has_upper_storeys(spec) else z_eave
    _front(mesh, edges[front], style, colors, grade, front_top, not fit.paint)
    return True

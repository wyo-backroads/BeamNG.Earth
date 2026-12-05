"""Footprint-fitted French office façades for the native near building mesh."""

from dataclasses import dataclass
import math
import re

import dnp
import numpy as np


GLASS = 'bne_fr_house_glass'
METAL = 'bne_fr_house_metal'
WOOD = 'bne_fr_house_wood'
MAX_WALL_QUADS = 560
RELIEF_FLOORS = 6
ACCENTS_MAX = 6


@dataclass(frozen=True)
class Style:
    minimum: tuple[float, float, float]
    floors: tuple[int, int]
    cladding: tuple[str, tuple[float, float, float]]
    accent: tuple[str, tuple[float, float, float]]
    windows: str
    bay: float
    sill: float
    head: float
    recess: float
    form: str = 'simple'
    years: tuple[int, int] | None = None
    maximum: tuple[float, float] = (90., 65.)


@dataclass(frozen=True)
class OfficePlan:
    style: str
    wall: str
    roof: str
    compact: bool = False


# Width, depth and storey envelopes come from the approved concepts. Recesses
# extend into the mapped shell. The native roof supplies all changes in massing.
STYLES = {
    'O1': Style((23, 17, 10), (3, 11), ('PANEL', (.81, .83, .82)), (METAL, (.63, .67, .68)),
                'grid', 3.6, .18, .92, .19, 'court'),
    'O2': Style((17, 8, 6), (2, 7), ('PANEL', (.69, .73, .75)), (METAL, (.47, .53, .57)),
                'ribbon', 3.5, .25, .80, .08),
    'O3': Style((13, 8, 4), (1, 4), (WOOD, (.65, .48, .33)), (WOOD, (.53, .38, .24)),
                'grid', 3.7, .16, .91, .23),
    'O4': Style((16, 10, 5), (1, 6), ('STONE', (.83, .81, .70)), (METAL, (.51, .57, .38)),
                'ribbon', 3.65, .18, .86, .13),
    'O5': Style((16, 12, 10), (3, 12), ('STONE', (.86, .83, .74)), (METAL, (.54, .44, .31)),
                'ribbon', 2.5, .24, .82, .24),
    'O6': Style((20, 8, 6), (2, 6), ('BRICK_WALL', (.71, .48, .39)), ('STONE', (.83, .77, .68)),
                'brick', 4.1, .19, .85, .20, 'works'),
    'O7': Style((13, 8, 8), (3, 11), ('STONE', (.87, .84, .76)), ('STONE', (.74, .72, .65)),
                'tall', 2.25, .18, .89, .16, 'corner'),
    'O8': Style((15, 11, 26), (9, 28), (METAL, (.46, .56, .61)), (METAL, (.68, .73, .74)),
                'grid', 2.3, .13, .93, .08),
    'O9': Style((13, 8, 7), (2, 9), ('BRICK_WALL', (.74, .44, .31)), ('STONE', (.84, .78, .65)),
                'grid', 3.0, .20, .84, .23),
    'O10': Style((18, 12, 8), (2, 10), ('PANEL', (.39, .48, .51)), (METAL, (.59, .66, .68)),
                 'ribbon', 3.1, .22, .86, .18, 'wing'),
    'O11': Style((15, 8, 7.5), (2, 5), ('STONE', (.88, .83, .72)), ('STONE', (.90, .86, .78)),
                 'sash', 2.8, .12, .91, .13, 'mansard', (1880, 1910), (32, 19)),
    'O12': Style((16, 12, 13), (4, 7), ('STONE', (.87, .84, .75)), ('STONE', (.78, .74, .68)),
                 'tall', 2.8, .14, .92, .18, 'rect', (1925, 1939), (40, 27)),
    'O13': Style((22, 12, 6), (2, 5), ('CONCRETE', (.83, .81, .72)), (METAL, (.57, .50, .33)),
                 'square', 2.8, .28, .79, .08, 'rect', (1948, 1962), (58, 24)),
    'O14': Style((22, 14, 12), (4, 9), ('CONCRETE', (.72, .71, .64)), ('CONCRETE', (.81, .78, .69)),
                 'grid', 3.3, .23, .83, .26, 'rect', (1963, 1979), (52, 30)),
}

# Period masonry uses the project's existing French urban sheet. The widths
# per repeat retain complete window bays instead of clipping windows at edges.
WINDOWS = {
    'grid': ('OFFICE', (.79, .87, .90), 0, 5),
    'ribbon': ('OFFICE', (.72, .82, .86), 1, 4),
    'brick': ('FACADE', (.81, .65, .57), 3, 5),
    'tall': ('bne_fr_urban_stone', (.91, .88, .81), 2, 4),
    'sash': ('bne_fr_urban_stone', (.92, .87, .81), 0, 4),
    'square': ('FACADE', (.91, .87, .77), 1, 4),
}

# A few solid accents are visible through the recessed glazing plane. They are
# contained by the existing wall line and stop above the ground-floor plinth.
FINS = {
    'O1': (.12, RELIEF_FLOORS),
    'O3': (.17, RELIEF_FLOORS),
    'O7': (.23, RELIEF_FLOORS),
    'O9': (.24, 1),
    'O12': (.20, RELIEF_FLOORS),
    'O14': (.29, RELIEF_FLOORS),
}


def _tag(attrs, *keys):
    return next((label.strip() for key in keys if isinstance(label := attrs.get(key), str) and label.strip()), '')


def _material_name(b, key):
    return key if key.startswith('bne_') else getattr(b, key)


def _finish(b, spec, attrs, style):
    tag = _tag(attrs, 'facade_material', 'building:material').lower().replace('-', '_').replace(' ', '_')
    wall, tint = style.cladding
    if tag in b.STONE_FACADES or tag == 'ashlar':
        wall = 'STONE'
    elif tag in ('brick', 'bricks'):
        wall, tint = 'BRICK_WALL', (.74, .53, .43)
    elif tag in ('concrete', 'precast', 'cement'):
        wall = 'CONCRETE'
    elif tag in ('block', 'concrete_block', 'cement_block', 'cinder_block'):
        wall = 'CINDER'
    elif tag in ('plaster', 'stucco', 'render', 'clay'):
        wall = 'STUCCO'
    elif tag in ('wood', 'timber', 'log', 'timber_framing', 'wood_boards'):
        wall, tint = WOOD, (.66, .50, .37)
    elif tag in ('metal', 'steel', 'aluminium', 'aluminum', 'zinc', 'corrugated_iron'):
        wall, tint = ('METALWALL' if tag == 'corrugated_iron' else 'PANEL'), (.70, .73, .75)
    elif tag in ('vinyl', 'plastic'):
        wall = 'SIDING'
    elif tag == 'glass':
        wall, tint = GLASS, (.32, .45, .49)
    colour = b.parse_color(_tag(attrs, 'facade_color', 'building:colour', 'building:color'))
    facade = b.custom_look(_material_name(b, wall), b.facade_tone(colour) if colour is not None else tint)

    # Canonical map attributes are handled by the native roof allocator, which
    # also preserves colour inferred from imagery. Allow raw tag-only callers.
    roof = spec.roof_mat
    roof_tag = _tag(attrs, 'roof:material').lower() if not attrs.get('roof_material') else ''
    if roof_tag in ('steel', 'zinc', 'metal', 'tin', 'copper'):
        roof = b.custom_look(b.ROOF_METAL, b.COLOR_NAMES['copper'] if roof_tag == 'copper' else (.56, .60, .63))
    elif roof_tag in ('tile', 'tiles', 'clay', 'terracotta'):
        roof = f'{b.ROOF_TILES}|0'
    elif roof_tag in ('slate', 'stone'):
        roof = f'{b.ROOF_SLATE_DARK}|0'
    roof_colour = b.parse_color(_tag(attrs, 'roof:colour', 'roof:color')) if not attrs.get('roof_color') else None
    if roof_colour is not None:
        roof = b.custom_look((roof or b.ROOF_FLAT).split('|', 1)[0], roof_colour)
    return facade, roof


def _plan_form(ring, ratio, corners, diagonals, holes):
    if holes:
        return 'court'
    if len(ring) == 4 and ratio >= .985 and diagonals == 0:
        return 'rect'
    if len(ring) == 5 and ratio >= .82 and corners == 0 and diagonals == 1:
        return 'corner'
    if 6 <= len(ring) <= 10 and .55 <= ratio <= .94 and corners == 1 and diagonals == 0:
        return 'wing'
    return 'simple'


def select(spec, attrs, built):
    """Return an eligible office skin after the caller confirms French coverage."""
    import buildings as b

    cls = str(spec.cls or '').lower()
    subtype = str(attrs.get('subtype') or '').lower()
    if cls != 'office' and not (cls in ('commercial', 'civic') and subtype == 'office'):
        return None
    if (spec.fr_house or spec.fr_church or spec.fr_landmark or spec.portal or spec.windows is False
            or (spec.min_h or 0.) > .5 or any(attrs.get(key) for key in (
                '_fr_part', '_parts_drawn', 'building_part', 'building_height', 'bridge_part', 'portal'))):
        return None
    floors, height = spec.floors or 0, spec.height or 0.
    ring = spec.ring
    edges = len(ring)
    if (not 1 <= floors <= 44 or not math.isfinite(height) or height / floors < 2.2
            or edges < 3 or edges * (floors + 1) > MAX_WALL_QUADS):
        return None
    _, axis, half_width, half_depth = b.oriented_box(ring)
    width, depth = 2*float(half_width), 2*float(half_depth)
    if depth < 5. or width < 8.:
        return None
    area = float(b._area2(ring))
    if abs(area) < 2.:
        return None
    corners = diagonals = 0
    winding = 1 if area > 0. else -1
    ux, uy = axis
    for i in range(len(ring)):
        x0, y0 = ring[i] - ring[i-1]
        x1, y1 = ring[(i+1) % len(ring)] - ring[i]
        corners += (x0*y1 - x1*y0) * winding < -.3
        along, across = abs(x1*ux + y1*uy), abs(-x1*uy + y1*ux)
        diagonals += min(along, across) > max(.16, .13*max(along, across))
    form = _plan_form(ring, abs(area) / (2*width*depth), corners, diagonals, attrs.get('_holes'))
    if built is None:
        date = _tag(attrs, 'start_date')
        if re.fullmatch(r'\d{4}-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?', date):
            built = b._year_of(date[:4])
    mapped_roof = _tag(attrs, 'roof_shape', 'roof:shape').lower()
    masonry = _tag(attrs, 'facade_material', 'building:material').lower()

    def fits(code, style):
        if (not style.floors[0] <= floors <= style.floors[1] or width < style.minimum[0]
                or depth < style.minimum[1] or width > style.maximum[0] or depth > style.maximum[1]
                or height < style.minimum[2]):
            return False
        if code == 'O6':
            return (form == 'rect' and width >= 1.58*depth
                    and spec.roof == mapped_roof == 'gabled'
                    and (masonry in ('brick', 'bricks') or built is not None and built < 1950))
        if style.years and not (built is not None and style.years[0] <= built <= style.years[1]):
            return False
        if code == 'O11':
            return form == 'rect' and spec.roof == mapped_roof == 'mansard'
        if spec.roof != 'flat':
            return False
        if style.years:
            return form == 'rect' and mapped_roof in ('', 'flat')
        if built is not None and built < 1980:
            return False
        if style.form != 'simple':
            return form == style.form
        return form != 'court'

    compact = edges * (3*floors + 1) + 12*RELIEF_FLOORS + 6*ACCENTS_MAX > MAX_WALL_QUADS
    matches = [code for code, style in STYLES.items() if fits(code, style)] if not compact else []
    if not matches:
        # The facade palette is independent of the shape that inspired it. Use the period's cladding and
        # window rhythm on wider, angled or courtyard footprints with their existing roof and floor count.
        if built is not None and built < 1948:
            matches = ['O6'] if masonry in ('brick', 'bricks') else ['O11' if built < 1925 else 'O12']
        elif built is not None and built < 1980:
            matches = ['O13' if built < 1963 else 'O14']
        elif masonry in ('brick', 'bricks'):
            matches = ['O9']
        else:
            matches = ['O2', 'O4', 'O8']
    choices = [code for code in matches if STYLES[code].form not in ('simple', 'rect')] or matches
    code = choices[int(b._hash01(spec.seed, 'French office design') * len(choices))]
    wall, roof = _finish(b, spec, attrs, STYLES[code])
    return OfficePlan(code, wall, roof, compact)


def _quad(points, tex, slots, left, right, low, high, u, v0, v1, slot, u0=0.):
    points.extend((*left[0], low, *right[0], low, *right[1], high, *left[1], high))
    tex.extend((u0, v0, u0+u, v0, u0+u, v1, u0, v1))
    slots.append(slot)


def _solid_accent(mesh, centre, axis, half_width, half_depth, low, high, token):
    import buildings as b

    b._box_tiled(mesh, centre, axis, half_width, half_depth, low, high, token, tile=b.SIDING_UV_M)
    u = axis*half_width
    v = np.array((-axis[1], axis[0]))*half_depth
    tex_u, tex_v = 2*half_width/b.SIDING_UV_M, 2*half_depth/b.SIDING_UV_M
    mesh.quad((*(centre-u-v), low), (*(centre-u+v), low), (*(centre+u+v), low), (*(centre+u-v), low),
              (0., 0.), (0., tex_v), (tex_u, tex_v), (tex_u, 0.), token)


def _front_accents(mesh, plan, edge, base, storey, floors, token):
    _, a, _, dx, dy, length = edge
    style = STYLES[plan.style]
    if length < 5.:
        return
    depth = style.recess
    axis = np.array((dx, dy))
    origin = np.array(a) + np.array((-dy, dx))*((depth+.026)/2)
    thickness = (depth-.026)/2
    if plan.style == 'O5':
        for level in range(min(floors, RELIEF_FLOORS)):
            z = base + (level + .67)*storey
            _solid_accent(mesh, origin + axis*(length/2), axis, length/2-.66, thickness, z-.046, z+.046, token)
    elif plan.style in FINS:
        width, limit = FINS[plan.style]
        count = min(ACCENTS_MAX, max(2, round(length/style.bay)-1))
        for i in range(1, count+1):
            centre = origin + axis*(length*i/(count+1))
            _solid_accent(mesh, centre, axis, width/2, thickness, base+.17, base+storey*min(floors, limit)-.08, token)


def draw_walls(mesh, spec, ring, z0, z_eave, looks, *, lite=False):
    """Build continuous exterior walls, with inward glazing reveals on street faces.

    Near geometry only. The existing floor, roof, courtyard, sky and collision
    paths retain the same footprint and envelope.
    """
    import buildings as b

    plan = spec.fr_office
    if lite or plan is None:
        return False
    style = STYLES[plan.style]
    base = z_eave-spec.height
    height = spec.height/spec.floors
    accent = b.custom_look(_material_name(b, style.accent[0]), style.accent[1])
    window, tint, band, bays = WINDOWS[style.windows]
    if plan.wall.startswith(GLASS):
        window, tint, band, bays = WINDOWS['grid']
        tint = b.LOOKS[plan.wall][1]
    sheet = b.custom_look(_material_name(b, window), tint)
    mats = (looks[plan.wall], looks[accent], looks[sheet], looks[b.LOBBY])
    indexed = (tuple(spec.street or ()) + ((spec.door[0],) if spec.door else ())) if spec.roof == 'flat' else ()
    edges = []
    clockwise = b._area2(ring) < 0.
    for i in range(len(ring)):
        p0 = tuple(float(v) for v in ring[i])
        p1 = tuple(float(v) for v in ring[(i+1) % len(ring)])
        if clockwise:
            p0, p1 = p1, p0
        dx, dy = p1[0]-p0[0], p1[1]-p0[1]
        length = float(dnp.hypot(dx, dy))
        if length > .005:
            edges.append((i, p0, p1, dx/length, dy/length, length))
    if not edges:
        return False
    largest = max(edges, key=lambda e: e[-1])[0]
    front = next((i for i in indexed if any(e[0] == i and e[-1] >= 4. for e in edges)), largest)
    sides = [front]
    if plan.style in ('O1', 'O7', 'O9', 'O10', 'O14'):
        other = next((i for i in indexed if i != front and any(e[0] == i and e[-1] >= 4. for e in edges)), None)
        if other is not None:
            sides.append(other)
    p, uv, mid = [], [], []
    accent_edge = None
    vbottom = 1. - (band+1)/b.BANDS + .004
    vtop = 1. - band/b.BANDS - .004

    for i, a, c, dx, dy, length in edges:
        left, right = (a, a), (c, c)
        repeat = length/b.SIDING_UV_M
        if z0 < base:
            _quad(p, uv, mid, left, right, z0, base, repeat, 0., (base-z0)/b.SIDING_UV_M, 0)
        n = max(1, round(length/style.bay))
        border = min(.49, .09*length)
        deep = min(style.recess, .10*length)
        # Both corner points remain at their true mapped heights on every row.
        # Only the front bay enters the building. The other edges are planar.
        near_left = (a[0]+dx*border, a[1]+dy*border)
        near_right = (c[0]-dx*border, c[1]-dy*border)
        inner_left = (near_left[0]-dy*deep, near_left[1]+dx*deep)
        inner_right = (near_right[0]-dy*deep, near_right[1]+dx*deep)
        show_relief = not plan.compact and not spec.holes and i in sides and length >= 3.0 and all(b._inside(ring, q) for q in (
            inner_left, inner_right, ((inner_left[0]+inner_right[0])/2, (inner_left[1]+inner_right[1])/2)
        ))
        if i == front and show_relief:
            accent_edge = (i, a, c, dx, dy, length)
        for floor in range(spec.floors):
            start = base + floor*height
            stop = z_eave if floor+1 == spec.floors else base + (floor+1)*height
            shift = (i+floor+int((spec.seed or 0.)*37)) % bays
            if length < 1.45 or plan.compact:
                # One atlas strip per floor keeps deep and highly segmented footprints within the same cap.
                if length < 1.45:
                    _quad(p, uv, mid, left, right, start, stop, repeat, 0., height/b.SIDING_UV_M, 0)
                else:
                    _quad(p, uv, mid, left, right, start, stop, n/bays, vbottom, vtop, 2, shift/bays)
                continue
            entry = floor == 0 and i == front and plan.style not in ('O6', 'O11')
            sill = start + height*(.08 if entry else style.sill)
            lintel = start + height*(.91 if entry else style.head)
            lower_trim = 1 if floor == 0 and plan.style in ('O1', 'O4', 'O9', 'O11', 'O12', 'O14') else 0
            upper_trim = 1 if plan.style in ('O2', 'O4', 'O5', 'O8', 'O10', 'O13') else 0
            w_u, w0, w1, win = (max(1, round(length/6.8)), .004, .496, 3) if entry else (n/bays, vbottom, vtop, 2)
            if not show_relief or floor >= RELIEF_FLOORS:
                _quad(p, uv, mid, left, right, start, sill, repeat, 0., (sill-start)/b.SIDING_UV_M, lower_trim)
                _quad(p, uv, mid, left, right, sill, lintel, w_u, w0, w1, win, shift/bays)
                _quad(p, uv, mid, left, right, lintel, stop, repeat, 0., (stop-lintel)/b.SIDING_UV_M, upper_trim)
                continue
            if entry:
                w_u = max(1, round((length-2*border)/6.8))
            outer_sides = border/b.SIDING_UV_M
            inner_span = (length-2*border)/b.SIDING_UV_M
            # Three panels across each level keep the transitions connected.
            for lo, hi, lin, rin, lout, rout, edge_mat, core_mat, vu, bot, top, phase in (
                (start, sill, near_left, near_right, inner_left, inner_right, lower_trim, lower_trim,
                 inner_span, 0., (sill-start)/b.SIDING_UV_M, 0.),
                (sill, lintel, inner_left, inner_right, inner_left, inner_right, 1, win, w_u, w0, w1, shift/bays),
                (lintel, stop, inner_left, inner_right, near_left, near_right, upper_trim, upper_trim,
                 inner_span, 0., (stop-lintel)/b.SIDING_UV_M, 0.),
            ):
                level_tiles = (hi-lo)/b.SIDING_UV_M
                _quad(p, uv, mid, left, (lin, lout), lo, hi, outer_sides, 0., level_tiles, edge_mat)
                _quad(p, uv, mid, (lin, lout), (rin, rout), lo, hi, vu, bot, top, core_mat, phase)
                _quad(p, uv, mid, (rin, rout), right, lo, hi, outer_sides, 0., level_tiles, edge_mat)
    mesh.quads(p, uv, mid, mats)
    if accent_edge is not None:
        _front_accents(mesh, plan, accent_edge, base, height, spec.floors, mats[1])
    return True

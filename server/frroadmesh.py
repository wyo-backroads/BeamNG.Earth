"""French directional/overhead/street scenery using the shared regional atlas.

Capitals use the bundled L1 digitization, also as a visual substitute for L2
on dark faces. Mixed case uses D-DIN, not an official L4 file. No photo textures.
"""
from functools import lru_cache
import math
import re
import numpy as np
import dmath
import dnp
import frrouterefs
import signmesh as sm


BOARD_FACE_Y = -.028
LETTERING_Y = BOARD_FACE_Y - sm.PRINT_GAP_M
_ROUTE_NUMBER = frrouterefs.NUMBER
ROUNDABOUT_ROUTE_REF = re.compile(rf'(?:[CDNMET]\s*{_ROUTE_NUMBER}|A\s*{_ROUTE_NUMBER}(?:-A\s*{_ROUTE_NUMBER})*)')
_ROUTE_COLOURS = {'A': sm.RED, 'C': sm.WHITE, 'D': sm.YELLOW, 'E': sm.GREEN,
                  'M': sm.CYAN_ROUTE, 'N': sm.RED, 'T': sm.CYAN_ROUTE}


def _outline(w,h,z,r):
    out=[]
    for x,zz,start in ((w/2-r,z-h/2+r,-90),(w/2-r,z+h/2-r,0),(-w/2+r,z+h/2-r,90),(-w/2+r,z-h/2+r,180)):
        for a in np.linspace(start,start+90,5):
            a=math.radians(a);out.append((x+r*dmath.cos(a),zz+r*dmath.sin(a)))
    return out


def board(mesh,w,h,z,bg,edge=None,r=.055,body=True,*,face_y=BOARD_FACE_Y,back_y=.025):
    """The tessellated paint closes the shell; a second cap would fight it at distance."""
    edge=(sm.BLACK if bg==sm.WHITE else sm.WHITE) if edge is None else edge
    if body:mesh.panel_body(w,h,z,r,face_y=face_y,back_y=back_y,close_front=False)
    rings=[_outline(w-2*m,h-2*m,z,max(.004,r-m)) for m in (0.,.018,.038)]
    for outer,inner,mat in zip(rings,rings[1:],(bg,edge)):
        for i in range(len(outer)):
            j=(i+1)%len(outer)
            mesh.face(mat,[(outer[i][0],face_y,outer[i][1]),(outer[j][0],face_y,outer[j][1]),
                           (inner[j][0],face_y,inner[j][1]),(inner[i][0],face_y,inner[i][1])])
    mesh.face(bg,[(x,face_y,zz) for x,zz in rings[-1]])


def lettering(mesh,text,z,height,width,white=False,x=0.,mixed=False,*,face_y=BOARD_FACE_Y):
    text=sm.clean(text,not mixed).translate(str.maketrans({'’':"'",'‘':"'",'–':'-','‑':'-'}))
    font='din' if mixed else 'l1'
    mesh.text(text,z,face_y-sm.PRINT_GAP_M,height,width,white=white,uppercase=False,
              x_offset=x,font_key=font,centre_ink=True,printed=True)


PICTOGRAM_OUTLINES = {
    'airport': (
        ((-.061, -.258), (-.181, -.343), (-.181, -.397), (0., -.350),
         (.181, -.397), (.181, -.343), (.061, -.258), (.073, -.102),
         (.400, -.198), (.400, -.121), (.076, .104), (.072, .302),
         (.039, .379), (0., .412), (-.039, .379), (-.072, .302),
         (-.076, .104), (-.400, -.121), (-.400, -.198), (-.073, -.102)),
    ),
    'motorway': (
        ((-.329, -.368), (-.144, -.368), (-.069, .105), (-.154, .105)),
        ((.144, -.368), (.329, -.368), (.154, .105), (.069, .105)),
        ((-.365, .105), (.365, .105), (.365, .198), (-.365, .198)),
        ((-.130, .198), (-.054, .198), (-.027, .367), (-.071, .367)),
        ((.054, .198), (.130, .198), (.071, .367), (.027, .367)),
    ),
    'ferry': (
        ((-.394, .018), (.433, .018), (.347, -.172), (.265, -.213), (-.281, -.213), (-.359, -.132)),
        ((-.278, .018), (-.039, .018), (-.039, .209), (-.236, .209)),
        ((-.211, .209), (-.131, .209), (-.131, .292), (-.211, .292)),
        ((.035, .018), (.259, .018), (.259, .093), (.203, .111), (.160, .167), (.062, .167), (.035, .108)),
        ((-.392, -.284), (-.265, -.258), (-.134, -.287), (.002, -.259), (.135, -.287), (.265, -.258),
         (.392, -.284), (.392, -.334), (.265, -.308), (.135, -.337), (.002, -.309), (-.134, -.337),
         (-.265, -.308), (-.392, -.334)),
    ),
    'chateau': (
        ((-.41, -.36), (-.41, .31), (-.32, .31), (-.32, .21), (-.23, .21), (-.23, .31),
         (-.14, .31), (-.14, .08), (.14, .08), (.14, .31), (.23, .31), (.23, .21),
         (.32, .21), (.32, .31), (.41, .31), (.41, -.36), (.10, -.36), (.10, -.13),
         (0., -.06), (-.10, -.13), (-.10, -.36)),
    ),
    'monument': (
        ((-.40, .13), (0., .37), (.40, .13)),
        ((-.29, -.26), (-.18, -.26), (-.18, .09), (-.29, .09)),
        ((-.055, -.26), (.055, -.26), (.055, .09), (-.055, .09)),
        ((.18, -.26), (.29, -.26), (.29, .09), (.18, .09)),
        ((-.40, -.37), (.40, -.37), (.40, -.26), (-.40, -.26)),
    ),
    'park': (
        ((-.41, -.29), (-.18, .07), (-.03, -.11), (.19, .33), (.43, -.29)),
        ((-.41, -.37), (.43, -.37), (.43, -.32), (-.41, -.32)),
    ),
}


@lru_cache(maxsize=len(PICTOGRAM_OUTLINES))
def _pictogram_triangles(kind):
    import buildings

    triangles = []
    for outline in PICTOGRAM_OUTLINES[kind]:
        ring = np.asarray(outline, float)
        if kind == 'airport':
            angle = math.radians(29.)
            c, s = dmath.cos(angle), dmath.sin(angle)
            ring = dnp.matmul(ring, np.array([[c, -s], [s, c]]))
        if buildings._area2(ring) < 0.:
            ring = ring[::-1]
        triangles.extend(ring[t] for t in buildings.triangulate(ring))
    return tuple(triangles)


def pictogram(mesh, kind, x, z, size, *, y=LETTERING_Y, white=False):
    """Paint a flat original destination symbol with consistent front-facing winding."""
    material = sm.print_ink(sm.WHITE if white else sm.RED if kind == 'park' else sm.BLACK)
    for triangle in _pictogram_triangles(kind):
        mesh.face(material, [(x+dx*size, y, z+dz*size) for dx, dz in triangle])


def route_colour(ref):
    route = frrouterefs.parse(ref)
    return _ROUTE_COLOURS[route[0]] if route else sm.WHITE


def cartouche(mesh,ref,z,x=0.):
    ref=sm.clean(ref)
    if not frrouterefs.parse(ref):return 0.
    bg=route_colour(ref);w=max(.55,sm.measure(ref,'l1')[0]*.15+.14)
    anchor=mesh.offset.copy();mesh.offset=anchor+dnp.matmul(np.array([x,0,0]), mesh.axes)
    board(mesh,w,.25,z,bg,r=.02)
    lettering(mesh,ref,z,.15,w-.12,white=bg in (sm.RED,sm.GREEN,sm.BLUE,sm.CYAN_ROUTE))
    mesh.offset=anchor
    return w


def motorway_marker(mesh, position, travel, route, pr, bottom, width):
    """A double-faced E52a plate with a red crown and one slim support."""
    radius = width / 2
    seam = bottom + .34
    angles = np.linspace(0., math.pi, 17)

    def outline(r, low):
        return [(-r, low), (r, low)] + [
            (r * dmath.cos(a), seam + r * dmath.sin(a)) for a in angles
        ]

    outer = outline(radius, bottom)
    inner = outline(radius - .012, bottom + .012)
    mesh.transform(position, travel)
    for a, b in zip(outer, outer[1:] + outer[:1]):
        mesh.face(sm.METAL, [(a[0], -.027, a[1]), (a[0], .027, a[1]),
                             (b[0], .027, b[1]), (b[0], -.027, b[1])])
    post_top = seam + .05
    mesh.box(sm.METAL, (0., 0., post_top / 2), (.026, .021, post_top / 2))
    for axis in (travel, -travel):
        mesh.transform(position, axis)
        for i, a in enumerate(outer):
            j = (i + 1) % len(outer)
            mesh.face(sm.WHITE, [(x, -.027, z) for x, z in (a, outer[j], inner[j], inner[i])])
        mesh.face(sm.WHITE, [(x, -.027, z) for x, z in (*inner[:3], inner[-1])])
        mesh.face(sm.RED, [(x, -.027, z) for x, z in inner[2:]])
        lettering(mesh, route, seam + .076, .100, width - .09, white=True, face_y=-.027)
        lettering(mesh, pr, bottom + .166, .168, width - .055, face_y=-.027)


def arrow(mesh,x,z,height=.65,exit=False,side=1):
    """Concave arrow built from separate convex shaft and head."""
    if exit:
        # Diagonal upward exit arrow: rotate the shape in its own plane.
        a=side*math.pi/4
    else:a=math.pi  # straight down toward a lane
    points=[(-.075,0),(.075,0),(.075,height*.58),(-.075,height*.58)]
    head=[(-.24,height*.58),(.24,height*.58),(0,height)]
    for polygon in (points,head):
        pp=[(x+xx*dmath.cos(a)+zz*dmath.sin(a),LETTERING_Y,z-xx*dmath.sin(a)+zz*dmath.cos(a))for xx,zz in polygon]
        mesh.face(sm.print_ink(sm.WHITE),pp)


def direction(mesh,position,travel,labels,arrow_side='right',route='',body=True,start_row=0,colour='white'):
    mesh.transform(position,travel)
    for row,label in enumerate(labels[:4]):
        label=sm.clean(label,False);mixed=not label.isupper() and any(c.islower() for c in label)
        # Local destinations preserve source case; capitals remain capitals.
        key='din' if mixed else 'l1'
        w=max(1.2,min(4.2,sm.measure(label,key)[0]*.18+.48));h=.39
        z=2.55-(start_row+row)*.46;side=1 if arrow_side=='right' else -1
        bg={'white':sm.WHITE,'blue':sm.BLUE,'green':sm.GREEN}.get(colour,sm.WHITE)
        border=sm.BLACK if bg==sm.WHITE else sm.WHITE
        p=[(-w/2,z-h/2),(w/2-.20,z-h/2),(w/2,z),(w/2-.20,z+h/2),(-w/2,z+h/2)]
        if side<0:p=[(-x,zz)for x,zz in reversed(p)]
        if body:
            mesh.face(sm.METAL,[(x,.025,zz)for x,zz in reversed(p)])
            for i,(x,zz)in enumerate(p):
                xx,zzz=p[(i+1)%len(p)];mesh.face(sm.METAL,[(x,BOARD_FACE_Y,zz),(x,.025,zz),(xx,.025,zzz),(xx,BOARD_FACE_Y,zzz)])
        # Convex arrow outline: border ring around a smaller interior, coplanar.
        inner=[(x*.975,z+(zz-z)*.80)for x,zz in p]
        for i,(x,zz) in enumerate(p):
            j=(i+1)%len(p)
            mesh.face(border,[(x,-.028,zz),(p[j][0],-.028,p[j][1]),(inner[j][0],-.028,inner[j][1]),(inner[i][0],-.028,inner[i][1])])
        mesh.face(bg,[(x,-.028,zz)for x,zz in inner])
        lettering(mesh,label,z,.18,w-.48,white=bg!=sm.WHITE,x=-side*.065,mixed=mixed)
    if route and start_row==0:cartouche(mesh,route,2.99)


def distance_label(metres, estimated=False):
    km = metres / 1000.
    if estimated:
        step = .5 if km < 5. else 1.
        km = math.floor(km / step + .5) * step
    return f'{km:g}'.replace('.', ',')


def _is_tourist(panel):
    return panel.get('colour') == 'brown' or panel.get('source') in ('tourism', 'tourist')


def _network_motorway(panel, label):
    if panel.get('symbol') != 'motorway':
        return False
    from frdestinations import key

    route = key(label)
    return route == 'AUTOROUTE' or bool(re.fullmatch(r'A ?\d{1,4}[A-Z]?(?: A ?\d{1,4}[A-Z]?)*', route))


def _local_colour(panel, name):
    if _is_tourist(panel):
        return 'brown'
    if panel.get('source') == 'network':
        return 'blue' if _network_motorway(panel, name) else 'white'
    return panel.get('colour', 'white')


def _direction_symbol(panel, name):
    if panel.get('source') == 'network':
        return 'motorway' if _network_motorway(panel, name) else ''
    explicit = (panel.get('symbols_by_name') or {}).get(name) or panel.get('symbol')
    if _is_tourist(panel):
        from frdestinations import tourist_kind

        kind = tourist_kind(name, colour='brown', symbol=explicit or panel.get('detail'))
        return {'castle': 'chateau', 'monument': 'monument', 'museum': 'monument'}.get(kind, '')
    return explicit if explicit in PICTOGRAM_OUTLINES else ''


def _direction_colour(mesh, colour, paint=False):
    if colour == 'brown':
        from frscenery_signs import BROWN, _colour

        return _colour(mesh, BROWN)
    material = {'green': sm.GREEN, 'blue': sm.BLUE, 'yellow': sm.YELLOW}.get(colour)
    return sm.print_ink(material) if paint and material is not None else material


def _tourist_lines(name, cap, width):
    """Prefer an intact short name or a balanced break between words."""
    if sm.measure(name, 'din')[0] * cap <= width:
        return (name,)
    cuts = [(name[:part.end()].strip(), name[part.end():].strip())
            for part in re.finditer(r'[\s\-‑–]+', name) if part.end() < len(name)]
    return min(cuts, key=lambda lines: max(sm.measure(line, 'din')[0] for line in lines), default=(name,))


def _italic_label(mesh, text, x, z, cap, width, colour, face_y=BOARD_FACE_Y):
    from frhighwaysigns import text as italic_text

    italic_text(mesh, text, x, z, cap, max(.08, width - .04), colour or 'white',
                italic=True, font='din', y=face_y-sm.PRINT_GAP_M)


def _cartouche_group(panel):
    ref = panel.get('cartouche', '')
    return (panel['turn'], ref) if ref else None


def local_layout(panels, *, max_base=None, separate_routes=False, advance=False):
    """Panel widths are also used to check clearance before making the mesh."""
    rows = []
    for panel in panels:
        if panel['turn'] not in ('left', 'right') and not ((advance or panel.get('itinerary')) and panel['turn'] == 'straight'):
            continue
        tourist = _is_tourist(panel)
        mixed = tourist or panel.get('local', False)
        values = panel.get('display_distance', ())
        names = {}
        for i, name in enumerate(panel['names']):
            name = sm.clean(name, not mixed)
            if name:
                names.setdefault(name, values[i] if i < len(values) else '')
        key = 'din' if mixed else 'l1'
        labels = list(names)
        subline = sm.clean(panel.get('subline'), False)
        group_size = 1 if tourist or panel.get('source') == 'network' or subline else 2
        for start in range(0, len(labels), group_size):
            group = labels[start:start+group_size]
            distances = [names[name] for name in group]
            distance_w = .15 + .155 * max(sm.measure(d, 'l1')[0] for d in distances) if any(distances) else 0.
            symbol_w = .25 if any(_direction_symbol(panel, name) for name in group) else 0.
            margin = .45 + distance_w + symbol_w
            legend = max(.155 * max(sm.measure(s, key)[0] for s in group), .10 * sm.measure(subline, 'din')[0])
            width = max(1.02, min(3.15, margin + legend))
            wrap = tourist and len(_tourist_lines(group[0], .155, width - margin)) > 1
            height = .49 if len(group) == 2 or subline or wrap else .32
            rows.append((panel, group, width, height, mixed, distances, distance_w))
    reviewed = any(row[0].get('source') == 'reviewed' for row in rows)
    if max_base is None:
        max_base = 5 if reviewed else 4
    base = [row for row in rows if row[0].get('source') != 'network' and not _is_tourist(row[0])][:max_base]
    tourist = [row for row in rows if _is_tourist(row[0])][:min(2, 6-len(base))]
    network = [row for row in rows if row[0].get('source') == 'network' and not _is_tourist(row[0])]
    network = network[:min(2, 6-len(base)-len(tourist))]
    colours = {'blue': 0, 'green': 1, 'white': 2, 'yellow': 3, 'brown': 4}
    rows = sorted((*base, *network, *tourist), key=lambda row: colours.get(_local_colour(row[0], row[1][0]), 2))
    if separate_routes and any(_cartouche_group(panel) for panel, *_ in rows):
        # Keep the green and white panels of each signed outlet together so its
        # cartouche cannot be mistaken for the route of a neighbouring turn.
        groups = {}
        for row in rows:
            groups.setdefault(_cartouche_group(row[0]), []).append(row)
        rows = [row for group in groups.values() for row in group]
        return rows, '', max(r[2] for r in rows)
    refs = {p.get('ref', '') for p, *_ in rows if p.get('source') != 'network'
            and not p.get('itinerary') and (p.get('ref') or not (reviewed or _is_tourist(p)))}
    ref = next(iter(refs)) if len(refs) == 1 else ''
    route = frrouterefs.parse(ref, 'CD')
    return rows, ' '.join(route) if route else '', max((r[2] for r in rows), default=0.)


def local_direction(mesh, position, travel, layout, yield_top=None):
    """One driver-facing stack of D21-style chevrons."""
    rows, ref, _ = layout
    mesh.transform(position, travel)
    z = 1.78 if yield_top is None else yield_top + .12
    for row_number, (panel, names, w, h, mixed, distances, distance_w) in enumerate(reversed(rows), 1):
        centre = z + h / 2
        tourist = _is_tourist(panel)
        colour = _local_colour(panel, names[0])
        face = _direction_colour(mesh, colour)
        bg = sm.WHITE if face is None else face
        white = bg not in (sm.WHITE, sm.YELLOW)
        ink = sm.WHITE if white else sm.BLACK
        side = -1 if panel['turn'] == 'left' else 1
        if panel['turn'] == 'straight':
            board(mesh, w, h, centre, bg, ink)
            _rural_arrow(mesh, w/2-.23, centre, 'straight', ink)
            text_x = -.16
        else:
            tip = min(.24, h * .60)
            edge = [(-w/2, -h/2), (w/2-tip, -h/2), (w/2, 0.),
                    (w/2-tip, h/2), (-w/2, h/2)]
            if side < 0:
                edge = [(-x, y) for x, y in reversed(edge)]
            inner = [(x * (1-.05/w) - (side*.083 if abs(x) == w/2 and y == 0. else 0.),
                      y * (1-.05/h)) for x, y in edge]
            mesh.face(sm.METAL, [(x,.028,centre+y) for x,y in reversed(edge)])
            for (x,y), (xx,yy), (a,b), (aa,bb) in zip(edge, edge[1:]+edge[:1], inner, inner[1:]+inner[:1]):
                mesh.face(sm.METAL, [(x,-.028,centre+y),(x,.028,centre+y),
                                     (xx,.028,centre+yy),(xx,-.028,centre+yy)])
                mesh.face(ink, [(x,-.028,centre+y),(xx,-.028,centre+yy),
                                (aa,-.028,centre+bb),(a,-.028,centre+b)])
            mesh.face(bg, [(x,-.028,centre+y) for x,y in inner])
            text_x = -.058 * side
        subline = sm.clean(panel.get('subline'), False)
        for i, (name, distance) in enumerate(zip(names, distances)):
            zz = centre + (.105-.21*i if len(names) == 2 else 0.)
            x = text_x-side*distance_w/2
            width = w-.42-distance_w
            if symbol := _direction_symbol(panel, name):
                pictogram(mesh, symbol, x-width/2+.112, zz, .208, white=white)
                x += .125
                width -= .25
            zz += .058 if subline else 0.
            if tourist or panel.get('italic'):
                lines = _tourist_lines(name, .155, width - .04) if tourist and h > .32 else (name,)
                for j, line in enumerate(lines):
                    _italic_label(mesh, line, x, zz + (.103-.206*j if len(lines) > 1 else 0.), .155, width, colour)
            else:
                lettering(mesh, name, zz, .155, width, white=white, x=x, mixed=mixed)
            if distance:
                x = text_x + side * ((w-.42)/2-distance_w/2)
                lettering(mesh, distance, zz if len(names) == 2 else centre, .155, distance_w-.09, white=white, x=x)
        if subline:
            _italic_label(mesh, subline, text_x-side*distance_w/2, centre-.106, .108, w-.46-distance_w, colour)
        z += h + .032
        if (group := _cartouche_group(panel)) and (
                row_number == len(rows) or _cartouche_group(rows[-row_number-1][0]) != group):
            cartouche(mesh, group[1], z + .125)
            z += .28
    if ref:
        cartouche(mesh, ref, z + .125)
        z += .25
    # A shared support starts inside the existing yield pole, above the ground.
    base = 0.0 if yield_top is None else yield_top - .23
    offset, half = (.062, .046) if yield_top is None else (0.0, .032)
    mesh.box(sm.METAL, (0., offset, (z + base) / 2), (half, half, (z - base) / 2))


def rural_advance_layout(panels):
    """D43 rectangles for a signed turn at an ordinary rural junction."""
    rows, ref, width = local_layout([dict(panel, display_distance=()) for panel in panels],
                                    max_base=5, separate_routes=True, advance=True)
    if not any(panel['turn'] != 'straight' or panel.get('live_destination') for panel, *_ in rows):
        return None
    return rows, ref, max(2.1, width + .42)


def _rural_arrow(mesh, x, z, turn, ink):
    toward = {'left': (-1., 0.), 'right': (1., 0.), 'straight': (0., 1.)}[turn]
    dx, dz = toward
    for shape in (((-.035, -.123), (.035, -.123), (.035, .020), (-.035, .020)),
                  ((-.093, .018), (.093, .018), (0., .132))):
        mesh.face(sm.print_ink(ink), [(x+a*dz+b*dx, LETTERING_Y, z-a*dx+b*dz) for a, b in shape])


def rural_advance(mesh, position, travel, layout):
    """Draw a roadside stack of rectangular route and destination plates."""
    rows, ref, width = layout
    mesh.transform(position, travel)
    z = 1.65
    for i, (panel, names, _, height, mixed, _, _) in enumerate(reversed(rows), 1):
        height += .095
        centre = z + height/2
        colour = _local_colour(panel, names[0])
        bg = _direction_colour(mesh, colour) or sm.WHITE
        white = bg not in (sm.WHITE, sm.YELLOW)
        side = 1. if panel['turn'] == 'right' else -1.
        board(mesh, width, height, centre, bg, sm.WHITE if white else sm.BLACK)
        _rural_arrow(mesh, side*(width/2-.24), centre, panel['turn'], sm.WHITE if white else sm.BLACK)
        subline = sm.clean(panel.get('subline'), False)
        for index, name in enumerate(names):
            zz = centre + (.11-.22*index if len(names) == 2 else 0.)
            zz += .065 if subline else 0.
            symbol = _direction_symbol(panel, name)
            text_width = width-.67
            x = -side*.20
            if symbol:
                pictogram(mesh, symbol, x-text_width/2+.12, zz, .22, white=white)
                x += .125
                text_width -= .25
            if _is_tourist(panel) or panel.get('italic'):
                lines = _tourist_lines(name, .178, text_width-.04)
                for j, line in enumerate(lines):
                    _italic_label(mesh, line, x, zz + (.098-.196*j if len(lines) > 1 else 0.), .178, text_width, colour)
            else:
                lettering(mesh, name, zz, .178, text_width, white=white, x=x, mixed=mixed)
        if subline:
            _italic_label(mesh, subline, -side*.20, centre-.120, .11, width-.67, colour)
        z += height+.04
        if (group := _cartouche_group(panel)) and (i == len(rows) or _cartouche_group(rows[-i-1][0]) != group):
            cartouche(mesh, group[1], z+.125)
            z += .29
    if ref:
        cartouche(mesh, ref, z+.125)
        z += .25
    for x in (-width*.32, width*.32):
        mesh.box(sm.METAL, (x, .07, (z-.12)/2), (.044, .038, (z+.12)/2))


def _roundabout_registers(panel):
    """Keep the source's destinations and route numbers in distinct registers."""
    import frdestinations

    if _is_tourist(panel):
        for name in panel['names']:
            label = sm.clean(name, False)
            if label:
                yield label, 'brown', _direction_symbol(panel, label), True
        return
    if panel['source'] == 'network':
        for name in panel['names']:
            label = sm.clean(name)
            if not label:
                continue
            motorway = _network_motorway(panel, label)
            # Downstream road refs are directions, not identification cartouches
            # for the road carrying the sign. Only a proven autoroute is blue.
            yield label, 'blue' if motorway else None, 'motorway' if motorway else '', False
        return
    route = panel.get('motorway_refs') or (panel.get('ref', '') if panel['source'] != 'route' else '')
    if isinstance(route, (tuple, list)):
        route = ';'.join(route)
    refs = [frrouterefs.normalize(ref, 'A') for ref in re.split(r'[;,/–-]', route or '')]
    if all(refs):
        yield '-'.join(dict.fromkeys(refs)), 'blue', 'motorway', False
    colours = panel.get('colours_by_name') or {}
    symbols = panel.get('symbols_by_name') or {}
    for name in panel['names']:
        normalized = frdestinations.key(name)
        if not normalized:
            continue
        explicit = symbols.get(name, panel.get('symbol'))
        if re.fullmatch(rf'A\s*{_ROUTE_NUMBER}(?: A\s*{_ROUTE_NUMBER})*', normalized):
            routes = re.findall(rf'A\s*{_ROUTE_NUMBER}', normalized)
            yield '-'.join(frrouterefs.normalize(ref) for ref in routes), 'blue', 'motorway', False
            continue
        colour = colours.get(name, panel.get('colour'))
        if name not in colours and colour not in ('blue', 'green') and normalized in ('TOUTES DIRECTIONS', 'AUTRES DIRECTIONS'):
            colour = 'green'
        italic = bool(panel.get('local') or panel.get('italic') or normalized.startswith('TERMINAL '))
        yield sm.clean(name, False), colour, frdestinations.pictogram(name, explicit), italic


def _roundabout_stack(registers, network_names):
    mixed = (any(colour == 'blue' and icon == 'motorway' for _, colour, icon, _ in registers)
             and any(colour == 'green' for _, colour, _, _ in registers))
    if not mixed:
        base = registers[:3]
        for extra in registers[3:]:
            if extra[0] in network_names and ROUNDABOUT_ROUTE_REF.fullmatch(extra[0]):
                return [extra, *base] if extra[1] == 'blue' else [*base, extra]
        return base
    bands = {'blue': [], 'green': [], 'white': [], 'brown': []}
    for register in registers:
        colour = register[1]
        bands[colour if colour in bands else 'white'].append(register)
    # Retain each verified band before filling any remaining space. This keeps
    # ordinary and tourist destinations visible beneath grouped motorway access.
    remaining = 4 - sum(bool(rows) for rows in bands.values())
    stack = []
    for rows in bands.values():
        if rows:
            additional = min(remaining, len(rows) - 1)
            stack.extend(rows[:1+additional])
            remaining -= additional
    return stack


def roundabout_layout(panels, *, unlabelled=()):
    exits = {}
    seen_names = {}
    network_names = {}
    for panel in sorted(panels, key=_is_tourist):
        if 'exit' not in panel:
            continue
        key = panel['turn']
        # A surveyed diagram may depict an oblique outlet as a side branch.
        if panel['source'] == 'reviewed' and panel.get('diagram_turn') == 'right' and panel.get('angle', 0.) < -15.:
            key = 'right'
        if key in exits and panel['exit'] != exits[key]['exit']:
            continue
        current = exits.setdefault(key, dict(panel, names=[], registers=[]))
        seen = seen_names.setdefault(key, set())
        for register in _roundabout_registers(panel):
            if panel['source'] == 'network':
                network_names.setdefault(key, set()).add(register[0])
            if register[0] not in seen:
                seen.add(register[0])
                current['registers'].append(register)
    for turn, panel in exits.items():
        panel['registers'] = _roundabout_stack(panel['registers'], network_names.get(turn, ()))
        panel['names'] = [row[0] for row in panel['registers']]
    exits = {turn: panel for turn, panel in exits.items() if panel['registers']}
    if (any(panel.get('live_destination') for panel in exits.values())
            or any(names.intersection(exits[turn]['names']) for turn, names in network_names.items() if turn in exits)):
        for turn in unlabelled:
            if turn in ('left', 'straight', 'right') and turn not in exits:
                exits[turn] = {'turn': turn, 'source': 'network', 'names': [], 'registers': []}
    if len(exits) < 2:
        return None
    longest = max(sm.measure(txt if italic else sm.clean(txt), 'din' if italic else 'l1')[0]
                  for p in exits.values() for txt, _, _, italic in p['registers'])
    rich = any(len(p['registers']) > 2 or any(icon or italic for _, _, icon, italic in p['registers'])
               for p in exits.values())
    if not rich:
        return exits, min(3.65, max(2.78, 1.62 + longest * .16)), 1.92
    side, ahead = _roundabout_track_rows(exits)
    width = min(4.26, max(3.34, 2.00 + longest * .17))
    height = max(width / 1.42, 1.51 + .27*(side + ahead))
    return exits, width, height


def _roundabout_track_rows(exits):
    side = max((len(panel['registers']) for turn, panel in exits.items() if turn != 'straight'), default=0)
    return side, len(exits.get('straight', {}).get('registers', ()))


def _roundabout_label(mesh, label, x, z, width, detailed):
    text, colour, icon, italic = label
    bg = _direction_colour(mesh, colour, paint=True)
    face_y = BOARD_FACE_Y
    if bg is not None:
        face_y = LETTERING_Y
        half_h = .114 if detailed else .088
        mesh.face(bg, [(x-width/2,face_y,z-half_h),(x+width/2,face_y,z-half_h),
                       (x+width/2,face_y,z+half_h),(x-width/2,face_y,z+half_h)])
    gap = .25 if icon else 0.
    if icon:
        icon_x = x-width/2+.135
        icon_y = face_y-sm.PRINT_GAP_M
        inset = icon == 'motorway' and colour in ('green', 'white', None)
        if inset:
            half = .105
            mesh.face(sm.print_ink(sm.BLUE), [(icon_x-half, icon_y, z-half), (icon_x+half, icon_y, z-half),
                                              (icon_x+half, icon_y, z+half), (icon_x-half, icon_y, z+half)])
            icon_y -= sm.PRINT_GAP_M
        pictogram(mesh, icon, icon_x, z, .208, y=icon_y, white=inset or bg is not None)
    if italic:
        inside = width-.14-gap
        lines = _tourist_lines(text, .153, inside - .04) if colour == 'brown' else (text,)
        for i, line in enumerate(lines):
            zz = z + (.053-.106*i if len(lines) > 1 else 0.)
            _italic_label(mesh, line, x+gap/2, zz, .091 if len(lines) > 1 else .153, inside, colour, face_y)
    elif colour == 'green' and icon == 'motorway' and sm.clean(text) in ('TOUTES DIRECTIONS', 'AUTRES DIRECTIONS'):
        for step, word in zip((.052, -.052), sm.clean(text).split()):
            lettering(mesh, word, z+step, .095, width-.09-gap, white=True, x=x+gap/2, face_y=face_y)
    else:
        lettering(mesh, text, z, .160 if detailed else .138, width-.09-gap, white=bg is not None and colour != 'yellow',
                  x=x+gap/2, face_y=face_y)


def roundabout(mesh, position, travel, layout, *, distance_m=None, straight_stub=False):
    """A diagrammatic advance board, built with the same lettering and metal as local signs."""
    exits, w, h = layout
    bottom = 1.48
    mesh.transform(position, travel)
    board(mesh, w, h, bottom + h / 2, sm.WHITE, r=.035)
    detailed = h > 1.92
    side_rows, ahead_rows = _roundabout_track_rows(exits)
    cx = .31 if 'left' in exits and 'right' not in exits else -.31 if 'right' in exits and 'left' not in exits else 0.
    cz = bottom + (.86 if detailed else .68)
    ring = np.array([cx, cz])

    def ink(points):
        p = np.asarray(points)
        area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))
        if area < 0.:
            p = p[::-1]
        mesh.face(sm.print_ink(sm.BLACK), [(x, LETTERING_Y, z) for x, z in p])

    def stroke(a, b, half):
        n = b - a
        n = np.array([-n[1], n[0]]) * (half / max(dnp.norm(n), .001))
        ink([a - n, b - n, b + n, a + n])

    radius = .40 if detailed else .34
    stroke_half = .052 if detailed else .042
    radians = np.deg2rad(np.linspace(-90., 203., 36))
    circle = np.c_[dnp.cos(radians), dnp.sin(radians)]
    for a, b in zip(circle, circle[1:]):
        ink([ring + a*radius, ring + b*radius, ring + b*radius*.697, ring + a*radius*.697])
    stroke(np.array([cx, bottom + .043]), ring + np.array([0., -.8*radius]), stroke_half)
    if straight_stub and 'straight' not in exits:
        stroke(ring + np.array([0., .8*radius]), ring + np.array([0., radius+.22]), stroke_half)
    for turn, panel in exits.items():
        horizontal = -1. if turn == 'left' else 1. if turn == 'right' else 0.
        if horizontal:
            # Preserve the side of the real exit, with enough space for the label block.
            dy = .24 if abs(panel.get('angle', 90.)) < 75. else .05
            ray = np.array([horizontal, dy])
            ray /= dnp.norm(ray)
            end = ring + ray * .69
            label_x = horizontal * (w/2 - .68)
            label_z = bottom + 1.16
            limit = min(1.17, w*.42)
            if detailed:
                end = ring + ray * 1.03
                limit = min(1.92, w / 2 - .22)
                label_x = horizontal * (w/2-limit/2-.13)
                label_z = bottom + 1.24 + .27*(len(panel['registers'])-.5)
                if not ahead_rows:
                    label_z += .5 * max(0., h - 2.35)
        else:
            ray = np.array([0., 1.])
            end = ring + ray * .69
            label_x, label_z, limit = cx, bottom + 1.65, w - .4 - abs(cx)
            if detailed:
                limit = min(2.14, w-.36)
                label_x = w/2-limit/2-.14
                label_z = bottom + 1.28 + .27*(side_rows + ahead_rows-.5)
        shaft = end - ray * .10
        normal = np.array([-ray[1], ray[0]]) * .105
        stroke(ring + ray*(.81*radius), shaft, stroke_half)
        ink([shaft + normal, shaft - normal, end])
        for i, label in enumerate(panel['registers']):
            _roundabout_label(mesh, label, label_x, label_z - i*(.27 if detailed else .19), limit, detailed)
    if distance_m is not None:
        lettering(mesh, f'{distance_m} m', bottom + .24, .17, 1.03, x=w/2-.63, mixed=True)
    for x in (-w*.29, w*.29):
        top = bottom + h - .09
        mesh.box(sm.METAL, (x, .078, top/2), (.055, .054, top/2))


def street_layout(name):
    text=sm.clean(name,True);words=text.split()
    heads={'RUE','AVENUE','BOULEVARD','PLACE','IMPASSE','CHEMIN','ROUTE','ALLÉE','ALLEE','QUAI','PASSAGE','SQUARE'}
    prefix=words[0] if words and words[0] in heads else ''
    rest=' '.join(words[1:]) if prefix else text
    lines=[rest];parts=rest.split()
    if sm.measure(rest,'din')[0]*.072>1.12 and len(parts)>1:
        cut=min(range(1,len(parts)),key=lambda i:max(sm.measure(' '.join(parts[:i]),'din')[0],sm.measure(' '.join(parts[i:]),'din')[0]))
        lines=[' '.join(parts[:cut]),' '.join(parts[cut:])]
    w=max(.42,min(1.25,max(sm.measure(line,'din')[0]for line in lines)*.085+.10))
    h=(.34 if prefix else .27)if len(lines)>1 else (.27 if prefix else .21)
    return prefix,lines,w,h


def street(mesh,position,travel,name,centre_height=2.30,body=True):
    mesh.transform(position,travel)
    prefix,lines,w,h=street_layout(name)
    z=centre_height
    board(mesh,w,h,z,sm.BLUE,r=.018,body=body)
    if prefix:lettering(mesh,prefix,z+(.115 if len(lines)>1 else .070),.045,w-.09,True,mixed=True)
    for i,line in enumerate(lines):
        zz=z+(.015 if prefix else .048)-i*.095 if len(lines)>1 else z-.035 if prefix else z
        lettering(mesh,line,zz,.064 if len(lines)>1 else .072,w-.09,True,mixed=True)
    return w


def sos(mesh,position,travel):
    """Original orange French SOS silhouette; no invented operator or ID."""
    mesh.transform(position,travel)
    orange=len(sm.MATERIALS)
    mesh.materials=sm.MATERIALS+['bne_fr_road_orange']
    mesh.box(orange,(0,0,.88),(.18,.15,.88))
    mesh.box(sm.WHITE,(0,0,1.77),(.18,.15,.055))
    mesh.box(sm.BLACK,(0,-.153,1.12),(.115,.005,.19))
    for z in (1.02,1.20):mesh.rect(sm.print_ink(sm.WHITE),.07,.06,z,-.158-sm.PRINT_GAP_M,.007)
    mesh.text('SOS',1.76,-.15-sm.PRINT_GAP_M,.072,.30,uppercase=False,font_key='din',centre_ink=True,printed=True)
    mesh.rect(sm.print_ink(sm.WHITE),.24,.025,.57,-.15-sm.PRINT_GAP_M,.005)


def guide_panel(mesh,content,w,h,z,exit=False,distance='',side=1):
    # An exit is white unless an explicit motorway reference makes it blue.
    refs=content.get('routes',[])
    motorway=any(re.fullmatch(r'A\s*\d+[A-Z]?',r,re.I)for r in refs)
    ordinary_route=any(re.fullmatch(r'[NDM]\s*\d+[A-Z]?',r,re.I)for r in refs)
    bg=sm.BLUE if motorway else sm.WHITE if exit else sm.GREEN if ordinary_route else sm.BLUE
    board(mesh,w,h,z,bg,r=.10)
    names=content.get('names',[])[:3] or (['SORTIE '+content['ref']] if content.get('ref') else refs)
    top=z+h/2
    # A dedicated lower band keeps arrows and distances clear of every name.
    pitch=min(.62,max(.30,(h-1.65)/max(len(names),1)))
    cap=min(.42,pitch*.70)
    for i,name in enumerate(names):lettering(mesh,name,top-.55-i*pitch,cap,w-.60,bg!=sm.WHITE)
    if bg==sm.WHITE:
        # Black arrow on a white panel, without changing shared materials.
        start=len(mesh.tm);arrow(mesh,side*(w/2-.55),z-h/2+.38,.68,True,side)
        mesh.tm[start:]=[sm.print_ink(sm.BLACK)]*len(mesh.tm[start:])
    else:arrow(mesh,0,z-h/2+(1.03 if not exit else .40),.65,exit,side)
    if distance:lettering(mesh,distance,z-h/2+.22,.20,w-.40,bg!=sm.WHITE,mixed=True)
    # Route cartouches above each block; uniformly sized, never US shields.
    valid=[] if content.get('route_only') else [r for r in refs[:2] if re.fullmatch(r'[ADNMET]\s*\d{1,4}[A-Z]?',sm.clean(r))]
    sizes=[max(.55,sm.measure(sm.clean(r),'l1')[0]*.15+.14)for r in valid]
    cursor=-(sum(sizes)+.045*max(0,len(sizes)-1))/2
    for ref,rw in zip(valid,sizes):
        cartouche(mesh,ref,top+.17,cursor+rw/2);cursor+=rw+.045
    if exit and content.get('ref'):
        lettering(mesh,'SORTIE '+content['ref'],top-.21,.17,w-.30,bg!=sm.WHITE)


def build_highways(exits,overheads,origin):
    # The motorway compositor owns the same envelopes used by placement.
    import frhighwaysigns
    return frhighwaysigns.build(exits,overheads,origin)

"""Footprint-fitted stone naves and bell towers for ordinary French churches."""
import math

import numpy as np

import dmath
import dnp
from frchurchfacades import Detail, wall
from frchurchprofiles import for_region
from polygon import contains_points


GOTHIC_CROWNS = {
    'gothic_needle': ((0., 1.), (.10, .95), (.21, .77), (1., 0.)),
    'gothic_flanked': ((0., .73), (.13, .73), (.24, .67), (1., 0.)),
    'gothic_twin_spire': ((0., 1.), (.15, .89), (.24, .85), (1., 0.)),
    'gothic_crossing': ((0., 1.), (.10, .82), (.20, .69), (1., 0.)),
}


def fits(spec, max_corners=96):
    """The detailed model needs a sound, grounded exterior without a courtyard."""
    import buildings as b

    ring = np.asarray(spec.ring)
    return (not spec.holes and not spec.portal and (spec.min_h or 0.) <= .5
            and (spec.height or 0.) >= 2.5 and 3 <= len(ring) <= max_corners
            and np.isfinite(ring).all() and abs(b._area2(ring)) >= 32.)


def _clip(points, offsets):
    """Clip a convex roof piece at the ridge, retaining its winding."""
    result = []
    for i, p in enumerate(points):
        j = (i+1) % len(points)
        a, b = offsets[i], offsets[j]
        if a >= 0.:
            result.append(p)
        if (a < 0. < b) or (b < 0. < a):
            result.append(p + (points[j]-p)*(a/(a-b)))
    return result


def _surface(mesh, points, z_at, material, uv):
    vertices = [(float(p[0]), float(p[1]), float(z_at(p))) for p in points]
    coords = [uv(p) for p in vertices]
    for i in range(1, len(points)-1):
        mesh.tri(vertices[0], vertices[i], vertices[i+1], coords[0], coords[i], coords[i+1], material)


def _nave_roof(mesh, ring, faces, centre, axis, across, half, eave, rise, material, repeat):
    scale = math.hypot(half, rise)/half

    def roof(p):
        return eave+rise*max(0., 1.-abs(float(dnp.matmul(p-centre, across)))/half)

    def uv(p):
        delta = np.asarray(p[:2])-centre
        run = abs(float(dnp.matmul(delta, across)))
        return (float(dnp.matmul(delta, axis))/repeat, run*scale/repeat)

    for indexes in faces:
        points = ring[indexes]
        offsets = dnp.matmul(points-centre, across)
        offsets = np.where(abs(offsets) <= 1e-8, 0., offsets)
        for sign in (-1., 1.):
            _surface(mesh, _clip(points, sign*offsets), roof, material, uv)
    return roof


def _rect(centre, axis, across, a, b):
    return np.array([centre+axis*x+across*y for x, y in ((-a, -b), (a, -b), (a, b), (-a, b))])


def _inside_rectangle(ring, centre, axis, across, depth, width):
    corners = _rect(centre, axis, across, depth, width)
    if not contains_points(ring, corners).all():
        return False
    p = np.column_stack((dnp.matmul(ring-centre, axis), dnp.matmul(ring-centre, across)))
    if ((abs(p[:, 0]) < depth) & (abs(p[:, 1]) < width)).any():
        return False
    d = np.roll(p, -1, axis=0)-p
    for k, half, other in ((0, depth, width), (1, width, depth)):
        along = d[:, k]
        moving = abs(along) > 1e-9
        for border in (-half, half):
            t = (border-p[:, k])/np.where(moving, along, 1.)
            if (moving & (t >= 0.) & (t <= 1.) & (abs(p[:, 1-k]+t*d[:, 1-k]) <= other)).any():
                return False
    return True


def _tower_fit(ring, centre, axis, across, half_length, half_width, seed, crown):
    side = min(3.20, max(1.15, half_width*.51))
    end = 1. if seed < .52 else -1.
    offset = 0. if seed < .69 else (-.34 if seed < .87 else .34)*half_width
    wall_belfry = crown in ('bell_wall', 'stepped_wall')
    for side in (side, .74*side):
        depth, width = (.32, side) if wall_belfry else (side, side)
        for direction, shift, factor in ((end, offset, 1.), (end, 0., 1.), (-end, 0., 1.),
                                         (end, 0., .57), (-end, 0., .57), (end, 0., .16)):
            p = centre+axis*(direction*max(0., half_length-depth-.22)*factor)+across*shift
            if _inside_rectangle(ring, p, axis, across, depth+.10, width+.10):
                return p, depth, width
    return None


def _octagon(square):
    return np.array([corner + f*(square[(i+1) % 4]-corner)
                     for i, corner in enumerate(square) for f in (.27, .73)])


def _ring_section(mesh, lower, z0, upper, z1, material, repeat):
    for i, a in enumerate(lower):
        j = (i+1) % len(lower)
        b, c, d = lower[j], upper[j], upper[i]
        u, v = math.hypot(*(b-a))/repeat, math.hypot(*(c-d))/repeat
        h = math.hypot(math.hypot(*((c+d-a-b)*.5)), z1-z0)/repeat
        if v < 1e-8:
            mesh.tri((*a, z0), (*b, z0), (*d, z1), (0., 0.), (u, 0.), (u*.5, h), material)
        else:
            offset = (u-v)*.5
            mesh.quad((*a, z0), (*b, z0), (*c, z1), (*d, z1),
                      (0., 0.), (u, 0.), (offset+v, h), (offset, h), material)


def _square_shoulders(mesh, square, octagon, z, material):
    import buildings as b

    for i, corner in enumerate(square):
        points = [corner, octagon[2*i], octagon[(2*i-1) % 8]]
        _surface(mesh, points, lambda _: z, material, lambda p: (p[0]/b.ROOF_UV_M, p[1]/b.ROOF_UV_M))


def _crown_roof(mesh, square, centre, z, height, material, form):
    import buildings as b

    octagon = _octagon(square)
    _square_shoulders(mesh, square, octagon, z, material)
    outline = octagon-centre
    shapes = {
        'needle': ((0., 1.), (.21, .77), (1., 0.)),
        'spire': ((0., 1.), (.12, .93), (1., 0.)),
        'onion': ((0., 1.), (.16, .72), (.29, .84), (.46, .95), (.62, .77),
                  (.76, .43), (.88, .19), (.95, .14), (1., 0.)),
        'octagon': ((0., 1.), (.16, .93), (.30, .82), (1., 0.)),
    }[form]
    for (lo, outer), (hi, inner) in zip(shapes, shapes[1:]):
        _ring_section(mesh, centre+outline*outer, z+lo*height, centre+outline*inner, z+hi*height,
                      material, b.ROOF_UV_M)


def _gothic_crown(mesh, square, centre, axis, across, size, z, height, cover, stone, form, *, detail):
    """Octagonal fleches with a masonry broach and fitted corner pinnacles."""
    import buildings as b

    rim = _octagon(square)
    outline = rim-centre
    sections = GOTHIC_CROWNS[form]
    _square_shoulders(mesh, square, rim, z, stone)
    if form == 'gothic_flanked':
        _ring_section(mesh, rim, z, centre+outline*sections[0][1], z, stone, b.SIDING_UV_M)
        for corner in square:
            point = centre + (corner-centre)*.78
            radius = size*.14
            pinnacle = _rect(point, axis, across, radius, radius)
            tip_height = min(height*.34, size*1.72)
            # Leave a recognizable small spire at distance. Only the stepped
            # shoulder of each corner pinnacle is additional near geometry.
            if detail:
                chamfer = point+(pinnacle-point)*.72
                lower = z+tip_height*.24
                _ring_section(mesh, pinnacle, z, chamfer, lower, stone, b.SIDING_UV_M)
                pinnacle = chamfer
            else:
                lower = z
            _ring_section(mesh, pinnacle, lower, np.repeat(point[None, :], 4, axis=0), z+tip_height,
                          stone, b.SIDING_UV_M)
    if not detail and form != 'gothic_flanked':
        sections = (sections[0], sections[-2], sections[-1])
    for i, ((lo, outer), (hi, inner)) in enumerate(zip(sections, sections[1:])):
        shell = stone if form != 'gothic_needle' and i == 0 else cover
        _ring_section(mesh, centre+outline*outer, z+lo*height, centre+outline*inner, z+hi*height,
                      shell, b.ROOF_UV_M if shell == cover else b.SIDING_UV_M)


def _hip_roof(mesh, square, centre, axis, depth, width, z, rise, material):
    import buildings as b

    ridge = axis*max(depth*.14, depth-width*.68)
    upper = np.array((centre-ridge, centre+ridge, centre+ridge, centre-ridge))
    _ring_section(mesh, square, z, upper, z+rise, material, b.ROOF_UV_M)


def _cross(mesh, centre, axis, z, height, material):
    import buildings as b

    if height <= .2:
        return
    b._box_tiled(mesh, centre, axis, .026, .026, z-.03, z+height, material)
    b._box_tiled(mesh, centre, axis, height*.30, .026, z+height*.62, z+height*.70, material)


def _bell(mesh, centre, z, radius, material, vertical_scale):
    import buildings as b

    shape = np.array([[dmath.cos(i*math.tau/8), dmath.sin(i*math.tau/8)] for i in range(8)])
    for (lo, outer), (hi, inner) in zip(((0., 1.), (.28, .81), (1.13, .53)),
                                       ((.28, .81), (1.13, .53), (1.42, .12))):
        _ring_section(mesh, centre+radius*outer*shape, z+radius*lo*vertical_scale,
                      centre+radius*inner*shape, z+radius*hi*vertical_scale, material, b.SIDING_UV_M)


def _bell_stage(mesh, centre, axis, across, depth, width, z, height, scale, stone, trim, metal, detailed):
    import buildings as b

    top = z+height
    floor, ceiling = z+.13*scale, top-.17*scale
    b._box_tiled(mesh, centre, axis, depth, width, z, floor, trim)
    if detailed:
        post = min(depth, width)*.25
        for p in _rect(centre, axis, across, depth-post, width-post):
            b._box_tiled(mesh, p, axis, post, post, floor, ceiling, stone)
        b._box_tiled(mesh, centre, axis, depth-.03, .075, top-.39*scale, top-.23*scale, trim)
        radius = min(.47, width*.31)
        bottom = z+.49*scale
        _bell(mesh, centre, bottom, radius, metal, scale)
        b._box_tiled(mesh, centre, axis, .028, .028, bottom+1.37*radius*scale, top-.32*scale, metal)
    else:
        b._box_tiled(mesh, centre, axis, depth*.97, width*.97, floor, ceiling, stone)
    b._box_tiled(mesh, centre, axis, depth, width, ceiling, top, trim)


def _bell_wall(mesh, point, axis, across, depth, width, z, nave_roof, style, stones, cover, details, scale):
    import buildings as b

    masonry, trim, shade, metal = stones
    stepped = style.crown == 'stepped_wall'
    eave = z+2.15*scale
    # Two facing apertures meet at the middle of the thin masonry wall.
    square = _rect(point, axis, across, depth, width)
    base = min(nave_roof(p) for p in square)-.18
    counts = 3 if stepped and width > 1.95 else 2 if width > 1.35 else 1
    rise = (.18 if stepped else min(.83, width*.45))*scale
    roof = _nave_roof(mesh, square, b.triangulate(square), point, axis, across, width,
                      eave, rise, cover, b.ROOF_UV_M)
    for j, a in enumerate(square):
        q = square[(j+1) % 4]
        size = math.hypot(*(q-a))
        opening = Detail('open_belfry', None, shade, trim, pointed=style.pointed, depth=depth,
                         relief='tower') if details else None
        windows = [(size*(k+1)/(counts+1), min(.96, size/(counts+1)*.72),
                    z+.28*scale, z+1.28*scale, .37*scale)
                   for k in range(counts)] if details and j % 2 else ()
        wall(mesh, a, q, base, roof, masonry, trim, shade, square, windows,
             size/2 if j % 2 else None, detail=opening)
    if details:
        for k in range(counts):
            p = point+across*(-width+2*width*(k+1)/(counts+1))
            _bell(mesh, p, z+.54*scale, .22, metal, scale)
            b._box_tiled(mesh, p, axis, .025, .025, z+.84*scale, z+1.67*scale, metal)
    peak = roof(point)
    if stepped:
        upper_width = width*.48
        storey = _rect(point, axis, across, depth, upper_width)
        top = peak+1.18*scale
        for j, a in enumerate(storey):
            q = storey[(j+1) % 4]
            size = math.hypot(*(q-a))
            windows = (
                ((size*.50, min(.71, size*.54), peak+.14*scale, peak+.65*scale, .22*scale),)
                if details and j % 2 else ()
            )
            wall(mesh, a, q, peak-.21*scale, lambda _: top, masonry, trim, shade, storey, windows,
                 detail=Detail('open_belfry', None, shade, trim, pointed=True, depth=depth,
                               relief='tower') if windows else None)
        rise = .21*scale
        peak = top+rise
        _hip_roof(mesh, storey, point, axis, depth, upper_width, top, rise, cover)
    return peak


def draw(mesh, spec, gmin, gmax, looks, lite=False, collision=False):
    """Append a church to a building tile, or leave the normal renderer in charge."""
    import buildings as b

    if spec.fr_ruin is not None:
        import frcastleruins

        return frcastleruins.draw(mesh, spec, gmin, gmax, looks, lite=lite, collision=collision)
    if not fits(spec, 384 if spec.fr_landmark else 96):
        return False
    ring = np.asarray(spec.ring, np.float64)
    if b._area2(ring) < 0.:
        ring = ring[::-1]
    faces = b.triangulate(ring)
    if len(faces) < len(ring)-2:
        return False
    if spec.fr_landmark:
        import frlandmarkbuildings
        return frlandmarkbuildings.draw(mesh, spec, gmin, gmax, looks, ring, faces, lite=lite, collision=collision)
    centre, axis, length, half = b.oriented_box(ring)
    across = np.array([-axis[1], axis[0]])
    ground = b.base_z(spec, gmin, gmax)
    base = gmin-(b.FOUNDATION_M if collision else b.SKIRT_LITE_M if lite else b.SKIRT_M)
    wall_height = float(spec.height)
    eave = ground+float(spec.min_h or 0.)+wall_height
    style = for_region(spec.fr_church, getattr(spec, 'fr_church_era', None))
    walls = {'stone': b.STONE, 'rubble': b.STONE_RUBBLE, 'brick': b.BRICK_WALL, 'plaster': b.STUCCO}
    roofs = {'clay': b.ROOF_TILES, 'slate': b.ROOF_SLATE_DARK,
             'scale': b.ROOF_SLATE_ROUND, 'metal': b.ROOF_METAL}
    body_override, roof_override, tint = spec.fr_church_finish or (None, None, None)
    stone = looks[body_override or b.custom_look(walls[style.masonry], tint or style.wall_tint)]
    trim = looks[b.custom_look(b.STONE, style.trim_tint)]
    shade = looks[b.custom_look(b.STONE, (.20, .18, .15))]
    crown_roof = looks[f'{roofs[style.crown_roof]}|0']
    nave_roof = looks[roof_override or f'{roofs[style.roof]}|0']
    seed = b._hash01(spec.seed, 'fr-church-tower')
    crown = style.crown
    if spec.cls == 'chapel' and half < 3.5 and crown != 'stepped_wall':
        crown = 'bell_wall'
    tower = _tower_fit(ring, centre, axis, across, length, half, seed, crown)
    rise = min(7.4, max(.2, float(spec.roof_h or half*style.pitch)))
    mapped_top = getattr(spec, 'fr_church_top', None)
    if crown in GOTHIC_CROWNS:
        if mapped_top is not None and (not math.isfinite(mapped_top) or mapped_top <= 0.):
            mapped_top = None
        if mapped_top is not None:
            # The mapped height includes the tower. Fit the eave and nave
            # inside that envelope before assigning the belfry and spire.
            if mapped_top < 6.:
                tower = None
            wall_height = min(wall_height, mapped_top*(.48 if tower is not None else .88))
            eave = ground+wall_height
            available = mapped_top-wall_height
            rise = min(rise, available*.30) if tower is not None else min(rise, available)
        if tower is not None and tower[2] >= 1.85 and b._hash01(spec.seed, 'Gothic church crown') < .40:
            crown = 'gothic_flanked'
    roof = _nave_roof(mesh, ring, faces, centre, axis, across, half, eave, rise, nave_roof, b.ROOF_UV_M)
    details = not (lite or collision)
    metal = looks[b.custom_look('bne_fr_house_metal', (.38, .30, .20))]
    door = window = belfry = None
    if details:
        wood = looks[b.custom_look('bne_fr_house_wood', (.40, .29, .22))]
        glass = looks[b.custom_look('bne_fr_house_glass', (.38, .47, .53))]
        plinth = looks[b.custom_look(b.STONE, tuple(t*.83 for t in style.trim_tint))]
        relief = 'nave' if spec.fr_church else ''
        depth = .27 if relief else .20
        door = Detail('door', ground, wood, metal, plinth, style.dressed, style.pointed, depth, relief)
        window = Detail('window', ground, glass, trim, plinth, style.dressed, style.pointed, depth, relief)
        belfry = Detail('belfry', None, shade, wood, pointed=style.pointed, depth=depth,
                        relief='tower' if relief else '')
    edges = np.roll(ring, -1, axis=0)-ring
    direction = 1. if seed < .52 else -1.
    normal = np.column_stack((edges[:, 1], -edges[:, 0]))
    end = int(np.argmax(direction*dnp.matmul(normal, axis)))
    budget = 12
    for i in (end, *(j for j in range(len(ring)) if j != end)):
        p, edge = ring[i], edges[i]
        size = math.hypot(*edge)
        if size <= .02:
            continue
        a, delta = float(dnp.matmul(p-centre, across)), float(dnp.matmul(edge, across))
        ridge = -a*size/delta if abs(delta) > 1e-8 else None
        windows = ()
        if details and budget and size >= 3.6:
            if i == end:
                windows = [(size*.50, min(1.84, size*.41), ground+.04, ground+1.68, .68)]
                if size >= 5.4 and wall_height >= 4.3:
                    sill = ground+max(2.9, wall_height*.49)
                    windows.append((size*.50, min(1.32, size*.27),
                                    sill, sill+.11*wall_height, .054*wall_height, window))
            else:
                count = min(3, budget, max(1, int(size/5.0)))
                sill = ground+.31*wall_height
                spring = sill+.28*wall_height
                windows = [(size*(j+1)/(count+1), min(1.32, size*.26), sill, spring, .09*wall_height)
                           for j in range(count)]
            budget -= len(windows)
        wall(mesh, p, p+edge, base, roof, stone, trim, shade, ring, windows, ridge,
             detail=door if i == end else window)
    b._underside(mesh, ring, (), base, stone, repeat=b.SIDING_UV_M)
    if tower is None:
        return True
    p, depth, width = tower
    upper = eave+rise
    # Start from the footprint-fitted tower and share the nave's change in height.
    tower_scale = .5 + wall_height/16.
    if crown in ('bell_wall', 'stepped_wall'):
        peak = _bell_wall(mesh, p, axis, across, depth, width, upper, roof, style,
                          (stone, trim, shade, metal), crown_roof, details, tower_scale)
        _cross(mesh, p, across, peak, .54, metal)
        return True

    square = _rect(p, axis, across, depth, width)
    beam = upper+max(2.4, width*(1.65 if crown == 'needle' else 1.28))*tower_scale
    open_stage = crown in ('belfry', 'lantern')
    if open_stage:
        beam = upper+max(1.36, width*.65)*tower_scale
    top = lambda _: beam
    finish = beam
    cross = min(.78, .36*width)
    if crown in GOTHIC_CROWNS:
        rise_tower = max(2.6, width*(3.75 if crown == 'gothic_needle' else 3.27))*tower_scale
        finish = beam+rise_tower
        if mapped_top is not None:
            apex = ground+mapped_top
            span = apex-eave
            beam = min(beam, eave+.41*span)
            cross = min(cross, .10*span)
            finish = apex-cross
            rise_tower = finish-beam
        _gothic_crown(mesh, square, p, axis, across, width, beam, rise_tower,
                      looks[roof_override] if roof_override else crown_roof, trim, crown, detail=details)
    elif crown == 'saddleback':
        rise_tower = max(1.12, width*.94)*tower_scale
        top = _nave_roof(mesh, square, b.triangulate(square), p, axis, across, width,
                        beam, rise_tower, crown_roof, b.ROOF_UV_M)
        finish += rise_tower
    elif crown == 'hip':
        rise_tower = max(.88, width*.69)*tower_scale
        _hip_roof(mesh, square, p, axis, depth, width, beam, rise_tower, crown_roof)
        finish += rise_tower
    else:
        if open_stage:
            stage = max(1.85, width*.86)*tower_scale
            _bell_stage(mesh, p, axis, across, depth, width, beam, stage, tower_scale, stone, trim, metal, details)
            finish += stage
        form = 'spire' if open_stage else crown
        ratio = {'needle': 3., 'belfry': 2.36, 'lantern': 1.10, 'onion': 1.95, 'octagon': 1.56}[crown]
        rise_tower = max(1.55, width*ratio)*tower_scale
        _crown_roof(mesh, square, p, finish, rise_tower, crown_roof, form)
        finish += rise_tower

    for j, a in enumerate(square):
        c = square[(j+1) % 4]
        size = math.hypot(*(c-a))
        windows = ()
        if details and not open_stage and size >= 1.9:
            count = 2 if size > 3.85 and style.dressed else 1
            windows = [(size*(k+1)/(count+1), min(.84, .44*size),
                        beam-1.95*tower_scale, beam-.88*tower_scale, .39*tower_scale)
                       for k in range(count)]
        ridge = size/2 if j % 2 and crown == 'saddleback' else None
        wall(mesh, a, c, eave-.18, top, stone, trim, shade, square, windows, ridge, detail=belfry)
    if details and not open_stage:
        b._box_tiled(mesh, p, axis, depth+.058, width+.058, beam-.29, beam-.12, trim)
    _cross(mesh, p, across, finish, cross, metal)
    return True

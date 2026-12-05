"""Original exteriors of the church and castle at Arques-la-Bataille.

The church follows the town's exterior photographs and Académie Bach's
description of the lower nave and taller chancel. The castle uses the mapped
masonry with both courtyards open, following the DRAC description of the
curtain walls and ruined square keep (Mérimée PA00100544 and PA00100545).
"""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

import dmath
from frchurches import _clip
from frfourvieremodel import _Exterior


NAVE_END = -7.6


def _shape_shell(mesh, spec, plan, looks, stone=None):
    exterior = _Exterior(mesh, SimpleNamespace(origin=plan.origin, west=-np.asarray(plan.along),
                                               north=plan.across), looks)
    if stone is not None:
        import buildings as b

        exterior.stone = looks[b.custom_look(b.STONE, stone)]
    return exterior, exterior.local(spec.ring)


def _cuts(ring, axis, coordinate):
    """Get the interior intervals on a line through the mapped footprint."""
    crossings = []
    z = 1-axis
    for p, q in zip(ring, np.roll(ring, -1, axis=0)):
        if min(p[axis], q[axis]) <= coordinate < max(p[axis], q[axis]):
            t = (coordinate-p[axis])/(q[axis]-p[axis])
            crossings.append(float(p[z]+t*(q[z]-p[z])))
    crossings.sort()
    return list(zip(crossings[::2], crossings[1::2]))


def _chancel_planes(points):
    x, y = points.T
    main = 14.6+7.6*np.maximum(0., 1.-np.abs(y+1.65)/11.)
    hip = 14.6+np.maximum(0., (31.4-x)*.91)
    transept = 14.6+7.05*np.maximum(0., 1.-np.abs(x+.45)/7.2)
    return main, hip, transept


def _roof(points, east):
    if not east:
        return 8.85+5.45*np.maximum(0., 1.-np.abs(points[:, 1]+2.1)/9.1)
    main, hip, transept = _chancel_planes(points)
    return np.maximum(np.minimum(main, hip), transept)


def _roof_split(points, offsets):
    """Split a roof polygon or a wall-top edge along the same crease."""
    if max(offsets) < 1e-8 or min(offsets) > -1e-8:
        return (points,)
    offsets = np.where(np.abs(offsets) < 1e-8, 0., offsets)
    if len(points) == 2:
        a, b = offsets
        cut = points[0]+(points[1]-points[0])*(a/(a-b))
        return (np.array((points[0], cut)), np.array((cut, points[1])))
    return tuple(np.asarray(_clip(points, sign*offsets)) for sign in (-1, 1))


def _roof_parts(points, east):
    # Axis creases make each roof branch planar. The two diagonal cuts then
    # form the hipped apse and the true transverse roof valley.
    creases = (((0, -.45), (0, 6.75), (0, 31.4), (1, -12.65), (1, -1.65), (1, 9.35))
               if east else ((1, -11.2), (1, -2.1), (1, 7.0)))
    pieces = [points]
    for axis, mark in creases:
        pieces = [cut for p in pieces for cut in _roof_split(p, p[:, axis]-mark)]
    if not east:
        yield from pieces
        return
    for p in pieces:
        main, hip, _ = _chancel_planes(p)
        for q in _roof_split(p, main-hip):
            main, hip, transept = _chancel_planes(q)
            yield from _roof_split(q, np.minimum(main, hip)-transept)


def _sections(points):
    for section in _roof_split(points, points[:, 0]-NAVE_END):
        east = float(section[:, 0].mean()) >= NAVE_END
        yield from ((east, roof) for roof in _roof_parts(section, east))


def _exterior_ring(outline):
    import buildings as b

    ring = np.frombuffer(outline, dtype=np.float64).reshape(-1, 2)
    return ring[::-1] if b._area2(ring) < 0. else ring


@lru_cache(maxsize=8)
def _church_shell(outline):
    """Triangulate the roof once for all LODs of the same exact mapped outline."""
    import buildings as b

    ring = _exterior_ring(outline)
    roof, walls, gables = [], [], []
    for indices in b.triangulate(ring):
        for east, piece in _sections(ring[indices]):
            if abs(b._area2(piece)) > 1e-6:
                roof.append(tuple((*p, z) for p, z in zip(piece, _roof(piece, east))))
    for a, next_point in zip(ring, np.roll(ring, -1, axis=0)):
        for east, edge in _sections(np.array((a, next_point))):
            p, q = edge
            if np.linalg.norm(q-p) < .001:
                continue
            z, w = _roof(edge, east)
            walls.append((tuple(p), tuple(q), z, w))
    for lo, hi in _cuts(ring, 0, NAVE_END):
        span = np.array(((NAVE_END, lo), (NAVE_END, hi)))
        levels = sorted(set(y for east in (False, True) for edge in _roof_parts(span, east) for y in edge[:, 1]))
        for y0, y1 in zip(levels, levels[1:]):
            p, q = edge = np.array(((NAVE_END, y1), (NAVE_END, y0)))
            lower, upper = _roof(edge, False), _roof(edge, True)
            gables.append(((*p, lower[0]), (*q, lower[1]), (*q, upper[1]), (*p, upper[0])))
    return tuple(roof), tuple(walls), tuple(gables)


def _walls_and_roof(ex, outline, base, footing):
    import buildings as b

    roof, walls, gables = _church_shell(outline)
    for surface in roof:
        ex.face([(x, y, base+z) for x, y, z in surface], ex.roof, b.ROOF_UV_M)
    for p, q, z, w in walls:
        ex.face([(*p, footing), (*q, footing), (*q, base+w), (*p, base+z)], ex.stone)
    for surface in gables:
        ex.face([(x, y, base+z) for x, y, z in surface], ex.stone)


def _gothic_window(ex, centre, tangent, half, sill, shoulder, apex, *, lite=False, louvred=False):
    """A pointed arch, inset infill and pale tracery on the stone wall."""
    x, y = centre
    ux, uy = tangent
    inner = [(-half, sill), (half, sill), (half, shoulder), (.73*half, shoulder+.47*(apex-shoulder)),
             (.35*half, shoulder+.78*(apex-shoulder)), (0., apex),
             (-.35*half, shoulder+.78*(apex-shoulder)), (-.73*half, shoulder+.47*(apex-shoulder)),
             (-half, shoulder)]

    def at(p, z, depth):
        return x+ux*p+uy*depth, y+uy*p-ux*depth, z

    border = .13 if half < 1. else .21
    mid = (apex+sill)/2
    outer = [(p*(half+border)/half, z+border*(1 if z > mid else -1)) for p, z in inner]
    ex.face([at(p, z, .095) for p, z in outer], ex.trim, 1.5)
    ex.face([at(p, z, .115) for p, z in inner], ex.dark if louvred else ex.glass, 1.5)
    if lite:
        return
    if louvred:
        stripes = [(z, .045) for z in np.arange(sill+.24, shoulder-.17, .30)]
        for z, height in stripes:
            ex.face([at(-half+.07, z, .131), at(half-.07, z, .131),
                     at(half-.07, z+height, .131), at(-half+.07, z+height, .131)], ex.plinth, 1.5)
    else:
        for centreline in ((0.,) if half < .95 else (-half*.34, half*.34)):
            x0, x1 = centreline-.037, centreline+.037
            ex.face([at(x0, sill, .142), at(x1, sill, .142),
                     at(x1, shoulder+.16, .142), at(x0, shoulder+.16, .142)], ex.trim, 1.5)
        z = shoulder-.55
        ex.face([at(-half, z, .144), at(half, z, .144),
                 at(half, z+.073, .144), at(-half, z+.073, .144)], ex.trim, 1.5)


def _wall_mount(ring, axis, station, side, half_width):
    """Seat a panel on a mapped outward-facing span wide enough for its frame."""
    candidates = []
    for p, q in zip(ring, np.roll(ring, -1, axis=0)):
        delta = q-p
        length = float(np.linalg.norm(delta))
        if length < 2.*half_width or side*delta[axis]*(2*axis-1) < .77*length:
            continue
        margin = half_width/length
        fraction = max(margin, min(1.-margin, (station-p[axis])/delta[axis]))
        centre = p+fraction*delta
        shift = abs(centre[axis]-station)
        if shift <= 3.1:
            candidates.append((shift, -side*centre[1-axis], centre, delta/length))
    if candidates:
        centre, tangent = min(candidates, key=lambda face: face[:2])[2:]
        return tuple(centre), tuple(tangent)
    return None


@lru_cache(maxsize=8)
def _church_mounts(outline):
    ring = _exterior_ring(outline)
    windows = []
    for x, tall in ((-19.4, False), (-13.4, False), (-7.9, False), (.1, True),
                    (9.7, True), (15.1, True), (19.9, True)):
        if not tall:
            half, sill, shoulder, apex = .69, 2.15, 5.25, 6.55
        elif x == .1:
            half, sill, shoulder, apex = 1.68, 4.21, 10.35, 13.26
        else:
            half, sill, shoulder, apex = 1.01, 4.1, 9.1, 11.8
        for side in (-1, 1):
            if x == -7.9 and side < 0:
                continue
            mount = _wall_mount(ring, 0, x, side, half+.24)
            if mount is not None:
                windows.append((*mount, half, sill, shoulder, apex))
    for y in (-4.75, 1.0):
        mount = _wall_mount(ring, 1, y, 1, 1.10)
        if mount is not None:
            windows.append((*mount, .90, 4., 9.1, 11.63))
    return tuple(windows), _wall_mount(ring, 1, -2.3, -1, 1.56)


def _church_details(ex, outline, ground, lite):
    windows, portal = _church_mounts(outline)
    for centre, tangent, half, sill, shoulder, apex in windows:
        _gothic_window(ex, centre, tangent, half, ground+sill, ground+shoulder, ground+apex, lite=lite)
    if portal is not None:
        ex.arch(*portal, 1.33, ground+.10, ground+2.9, 1.05, ex.wood, lite=lite)
        _gothic_window(ex, *portal, 1.06, ground+4.65,
                       ground+6.80, ground+8.05, lite=lite)


def _bell_tower(ex, ground, footing, lite, collision):
    x, y, hx, hy = -26.05, 5.73, 3.18, 2.89
    cornice, tip = ground+23.7, ground+37.8
    ex.box(x, y, hx, hy, footing, cornice, ex.stone)
    if not collision:
        for z, band in ((1.50, .40), (8.0, .24), (14.5, .31), (22.9, .32), (23.5, .42)):
            ex.box(x, y, hx+.16, hy+.16, ground+z, ground+z+band, ex.trim)
        for u in (-1., 1.):
            for v in (-1., 1.):
                bx, by = x+u*(hx-.22), y+v*(hy-.22)
                ex.box(bx, by, .38, .37, footing, ground+22.7, ex.trim)
            for t in (-1.17, 1.17):
                _gothic_window(ex, (x+t, y+u*hy), (-u, 0.), .63,
                               ground+17.2, ground+20.2, ground+21.4, lite=lite, louvred=True)
                _gothic_window(ex, (x+u*hx, y+t), (0., u), .61,
                               ground+17.2, ground+20.2, ground+21.4, lite=lite, louvred=True)
            _gothic_window(ex, (x, y+u*hy), (-u, 0.), 1.25, ground+6.2,
                           ground+11.4, ground+13.25, lite=lite)
    square = np.array([(x+a*(hx+.22), y+b*(hy+.22)) for a, b in ((-1,-1),(1,-1),(1,1),(-1,1))])
    octagon = np.array([(1-f)*p+f*q for p, q in zip(square, np.roll(square, -1, axis=0)) for f in (.23, .77)])
    origin = np.array((x, y))
    ring = octagon
    z = cornice
    for ratio, below in ((.78, .8), (.50, 4.45), (.23, 9.0), (.025, tip-cornice)):
        upper = origin+(octagon-origin)*ratio
        ex.ring(ring, z, upper, cornice+below, ex.roof)
        ring, z = upper, cornice+below
    if not (lite or collision):
        ex.box(x, y, .055, .055, tip-.1, tip+.95, ex.bronze)
        ex.box(x, y, .36, .05, tip+.57, tip+.67, ex.bronze)


def _church(mesh, spec, gmin, gmax, looks, lite, collision):
    import buildings as b

    ex, ring = _shape_shell(mesh, spec, spec.fr_arques, looks)
    ex.glass = looks[b.custom_look('bne_fr_house_glass', (.17, .21, .24))]
    west = ring[:, 0] < -22.
    ground = float(np.median(np.asarray(spec.gring)[west])) if spec.gring is not None and west.any() else gmax
    footing = min(ground, gmin)-(.46 if collision else .23)
    outline = ring.tobytes()
    _walls_and_roof(ex, outline, ground, footing)
    _bell_tower(ex, ground, footing, lite, collision)
    if not collision:
        _church_details(ex, outline, ground, lite)


KEEP_BOUNDS = ((0, -94.5, 1.), (0, -67.2, -1.), (1, .25, 1.), (1, 28.8, -1.))


def _crest(ring, ground):
    """Round out single DEM spikes along the curtain without levelling the hill."""
    smooth = ground.copy()
    for _ in range(2):
        smooth = .50*smooth + .25*(np.roll(smooth, 1)+np.roll(smooth, -1))
    relief = np.array([5.8+.94*dmath.sin(x*.20)+.48*dmath.sin(y*.47+x*.11) for x, y in ring])
    return np.maximum(ground+1.25, smooth+relief)


def _keep_height(p, datum):
    x, y, curtain = p
    # Long runs of worn masonry rise above the keep's interior, while the
    # courtyard and the gaps mapped inside the ruined keep remain uncovered.
    top = datum+14.8+1.65*dmath.sin((x+82.)*.23)+.85*dmath.sin((y-9.)*.38)
    return max(curtain+3.2, top)


def _keep_contains(p):
    return all(sign*(p[axis]-mark) >= 0. for axis, mark, sign in KEEP_BOUNDS)


def _castle_lid(ex, vertices, datum):
    pending = vertices
    for axis, mark, direction in KEEP_BOUNDS:
        offsets = direction*(pending[:, axis]-mark)
        remainder = _clip(pending, -offsets)
        if len(remainder) >= 3:
            ex.face(remainder, ex.plinth)
        pending = np.asarray(_clip(pending, offsets))
        if len(pending) < 3:
            return
    ex.face([(p[0], p[1], _keep_height(p, datum)) for p in pending], ex.plinth)
    for p, q in zip(pending, np.roll(pending, -1, axis=0)):
        if np.linalg.norm(p[:2]-q[:2]) <= .001:
            continue
        if any(max(abs(p[axis]-mark), abs(q[axis]-mark)) < 1.e-7 for axis, mark, _ in KEEP_BOUNDS):
            ex.face([p, q, (q[0], q[1], _keep_height(q, datum)), (p[0], p[1], _keep_height(p, datum))], ex.stone)


def _castle_wall(ex, p, q, low, high, datum):
    cuts = [0., 1.]
    for axis, mark, _ in KEEP_BOUNDS:
        if (p[axis]-mark)*(q[axis]-mark) < 0.:
            cuts.append((mark-p[axis])/(q[axis]-p[axis]))
    cuts.sort()
    for a, b in zip(cuts, cuts[1:]):
        r, s = (1-a)*p+a*q, (1-b)*p+b*q
        roof = [((1-a)*high[0]+a*high[1]), ((1-b)*high[0]+b*high[1])]
        if _keep_contains((r+s)*.5):
            roof = [_keep_height((*r, roof[0]), datum), _keep_height((*s, roof[1]), datum)]
        bottom = (1-a)*low[0]+a*low[1]-.70, (1-b)*low[0]+b*low[1]-.70
        ex.face([(*r, bottom[0]), (*s, bottom[1]), (*s, roof[1]), (*r, roof[0])], ex.stone)


def _castle(mesh, spec, gmin, gmax, looks, lite, collision):
    import buildings as b
    import fast

    plan = spec.fr_arques
    ex, outer = _shape_shell(mesh, spec, plan, looks, (.77, .73, .64))
    boundaries = [outer, *(ex.local(hole) for hole in plan.walls)]
    terrain = [spec.gring, *plan.wall_grade]
    keep_ground = [z for ring, grade in zip(boundaries[1:], terrain[1:])
                   for p, z in zip(ring, grade) if _keep_contains(p) and np.isfinite(z)]
    datum = float(np.median(keep_ground)) if keep_ground else gmax
    samples = {}
    for index, (ring, grade) in enumerate(zip(boundaries, terrain)):
        grade = np.asarray(grade, dtype=float) if grade is not None else np.full(len(ring), gmin)
        grade = np.where(np.isfinite(grade), grade, gmin)
        # Normals face out of the masonry, including inward toward each court.
        if (b._area2(ring) > 0.) != (index == 0):
            ring, grade = ring[::-1], grade[::-1]
        tops = _crest(ring, grade)
        for i, p in enumerate(ring):
            j = (i+1) % len(ring)
            q = ring[j]
            if np.linalg.norm(q-p) > .001:
                _castle_wall(ex, p, q, (grade[i], grade[j]), (tops[i], tops[j]), datum)
            samples[tuple(p)] = tops[i]
    fast.require(177, 'triangulate_holes')
    points, triangles = fast._ef.triangulate_holes(np.ascontiguousarray(outer),
                        [np.ascontiguousarray(ring) for ring in boundaries[1:]])
    coords = np.asarray(list(samples))
    for triangle in triangles:
        face = []
        for idx in triangle:
            p = points[idx]
            top = samples.get(tuple(p))
            if top is None:
                nearest = coords[np.argmin(np.sum((coords-p)**2, axis=1))]
                top = samples[tuple(nearest)]
            face.append((*p, top))
        _castle_lid(ex, np.asarray(face), datum)


def draw(mesh, spec, gmin, gmax, looks, *, lite=False, collision=False):
    """Use the same inspected geometry for close, distant and collision meshes."""
    if spec.fr_arques.kind == 'church':
        _church(mesh, spec, gmin, gmax, looks, lite, collision)
    else:
        _castle(mesh, spec, gmin, gmax, looks, lite, collision)

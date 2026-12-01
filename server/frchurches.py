"""Footprint-fitted stone naves and bell towers for ordinary French churches."""
import math

import numpy as np

import dmath
import dnp
from polygon import contains_points


def fits(spec):
    """The detailed model needs a sound, grounded exterior without a courtyard."""
    import buildings as b

    ring = np.asarray(spec.ring)
    return (not spec.holes and not spec.portal and (spec.min_h or 0.) <= .5
            and (spec.height or 0.) >= 2.5 and 3 <= len(ring) <= 48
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


def _wall(mesh, p, q, base, roof, masonry, trim, shade, footprint, windows=(), ridge=None):
    """Build an exterior wall with shallow arched recesses cut into its face."""
    direction = q-p
    length = math.hypot(*direction)
    tangent = direction/length
    inward = np.array([-tangent[1], tangent[0]])

    def at(x, z, inset=0.):
        a = p+x*tangent+inset*inward
        return (float(a[0]), float(a[1]), z)

    def top(x):
        return roof(p+x*tangent)

    def strip(a, b, low_a, low_b, high_a, high_b, material=masonry):
        if b-a <= 1e-5 or max(high_a-low_a, high_b-low_b) <= 1e-5:
            return
        uv = ((a/2.4, low_a/2.4), (b/2.4, low_b/2.4), (b/2.4, high_b/2.4), (a/2.4, high_a/2.4))
        mesh.quad(at(a, low_a), at(b, low_b), at(b, high_b), at(a, high_a), *uv, material)

    def above(a, b, low_a, low_b):
        if ridge is not None and a+1e-5 < ridge < b-1e-5:
            lower = low_a+(low_b-low_a)*(ridge-a)/(b-a)
            strip(a, ridge, low_a, lower, top(a), top(ridge))
            strip(ridge, b, lower, low_b, top(ridge), top(b))
        else:
            strip(a, b, low_a, low_b, top(a), top(b))

    start = 0.
    for at_x, width, sill, spring, radius in windows:
        half = width/2
        left, right = at_x-half, at_x+half
        if left < start or right > length or min(top(left), top(right)) < spring+radius+.12:
            continue
        recess_depth = .062
        inner = p+np.array([left, at_x, right])[:, None]*tangent+recess_depth*inward
        if not contains_points(footprint, inner).all():
            continue
        above(start, left, base, base)
        strip(left, right, base, base, sill, sill)
        arch = [(at_x+half*x, spring+radius*dmath.sqrt(1.-abs(x)))
                for x in (-1., -.52, 0., .52, 1.)]
        for (a, za), (b, zb) in zip(arch[:-1], arch[1:]):
            above(a, b, za, zb)
        outline = [(left, sill), (right, sill), *reversed(arch)]
        face = [at(x, z) for x, z in outline]
        recess = [at(x, z, recess_depth) for x, z in outline]
        for i, a in enumerate(face):
            j = (i+1) % len(face)
            mesh.quad(a, face[j], recess[j], recess[i], (0., 0.), (1., 0.), (1., .1), (0., .1), trim)
        for a, b in zip(recess[1:-1], recess[2:]):
            mesh.tri(recess[0], a, b, (0., 0.), (.5, .9), (1., 1.), shade)
        start = right
    above(start, length, base, base)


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


def _tower_fit(ring, centre, axis, across, half_length, half_width, seed, chapel):
    side = min(2.65, max(1.15, half_width*.50))
    end = 1. if seed < .52 else -1.
    offset = 0. if seed < .69 else (-.34 if seed < .87 else .34)*half_width
    gable = chapel and (half_width < 3.5 or seed < .23)
    for side in (side, .74*side):
        depth, width = (.31, min(1.32, side)) if gable else (side, side)
        for direction, shift, factor in ((end, offset, 1.), (end, 0., 1.), (-end, 0., 1.),
                                         (end, 0., .57), (-end, 0., .57), (end, 0., .16)):
            p = centre+axis*(direction*max(0., half_length-depth-.22)*factor)+across*shift
            if _inside_rectangle(ring, p, axis, across, depth+.10, width+.10):
                return p, depth, width, gable
    return None


def _spire(mesh, square, centre, top, height, slate):
    # A square base becomes an octagonal slate spire above a short skirt.
    octagon = [corner+fraction*(square[(i+1) % 4]-corner)
               for i, corner in enumerate(square) for fraction in (.20, .80)]
    shoulders = np.asarray(octagon)*.77+centre*.23
    tip = (float(centre[0]), float(centre[1]), top+height)
    for i, a in enumerate(octagon):
        j = (i+1) % 8
        b, c, d = octagon[j], shoulders[j], shoulders[i]
        upper = top+height*.23
        width = math.hypot(*(b-a))
        mesh.quad((*a, top), (*b, top), (*c, upper), (*d, upper),
                  (0., 0.), (width/1.6, 0.), (width/1.6, height*.23/1.6), (0., height*.23/1.6), slate)
        mesh.tri((*d, upper), (*c, upper), tip, (0., 0.), (width/1.6, 0.), (width/3.2, height/1.6), slate)
    for i, corner in enumerate(square):
        mesh.tri((*corner, top), (*octagon[i*2], top), (*octagon[(i*2-1) % 8], top),
                 (0., 0.), (.4, .1), (.1, .4), slate)


def draw(mesh, spec, gmin, gmax, looks, lite=False, collision=False):
    """Append a church to a building tile, or leave the normal renderer in charge."""
    import buildings as b

    if not fits(spec):
        return False
    ring = np.asarray(spec.ring, np.float64)
    if b._area2(ring) < 0.:
        ring = ring[::-1]
    faces = b.triangulate(ring)
    if len(faces) < len(ring)-2:
        return False
    centre, axis, length, half = b.oriented_box(ring)
    across = np.array([-axis[1], axis[0]])
    ground = b.base_z(spec, gmin, gmax)
    base = gmin-(b.FOUNDATION_M if collision else b.SKIRT_LITE_M if lite else b.SKIRT_M)
    eave = ground+float(spec.min_h or 0.)+float(spec.height)
    profile = getattr(spec, 'fr_church', None)
    clay = profile in ('mediterranean', 'toulouse', 'southwest', 'basque')
    stone = looks[b.custom_look(b.STONE, (.86, .79, .67) if clay else (.77, .74, .65))]
    trim = looks[b.custom_look(b.STONE, (.94, .92, .85))]
    shade = looks[b.custom_look(b.STONE, (.14, .13, .12))]
    slate = looks[f'{b.ROOF_SLATE_DARK}|0']
    rise = min(7.4, max(.2, float(spec.roof_h or half*(.56 if clay else .83))))
    roof = _nave_roof(mesh, ring, faces, centre, axis, across, half, eave, rise,
                      looks[f'{b.ROOF_TILES}|0'] if clay else slate, 1.2 if clay else 1.6)
    seed = b._hash01(spec.seed, 'fr-church-tower')
    tower = _tower_fit(ring, centre, axis, across, length, half, seed, spec.cls == 'chapel')
    details = not (lite or collision)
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
                windows = [(size*.50, min(1.8, size*.41), ground+.04, ground+1.66, .68)]
            else:
                count = min(3, budget, max(1, int(size/5.0)))
                sill = ground+min(2.65, float(spec.height)*.35)
                windows = [(size*(j+1)/(count+1), min(1.04, size*.25), sill, sill+1.20, .52) for j in range(count)]
            budget -= len(windows)
        _wall(mesh, p, p+edge, base, roof, stone, trim, shade, ring, windows, ridge)
    if tower is None:
        return True
    p, depth, width, gable = tower
    square = _rect(p, axis, across, depth, width)
    if gable:
        beam = eave+rise+2.0
        corners = b.triangulate(square)
        top = _nave_roof(mesh, square, corners, p, axis, across, width, beam, .95, slate, 1.6)
    else:
        beam = eave+rise+max(3.5, width*1.85)
        top = lambda p: beam
        _spire(mesh, square, p, beam, max(3.6, 3.0*width), slate)
    for j, a in enumerate(square):
        c = square[(j+1) % 4]
        size = math.hypot(*(c-a))
        windows = [(size/2, min(.95, .44*size), beam-2.03, beam-.87, .43)] if details and size >= 1.9 else ()
        ridge = size/2 if gable else None
        _wall(mesh, a, c, eave-.18, top, stone, trim, shade, square, windows, ridge)
    return True

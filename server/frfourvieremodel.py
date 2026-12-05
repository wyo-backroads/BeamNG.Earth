"""The exterior of Lyon's Basilica of Notre-Dame de Fourvière.

The sanctuary documents the 86 m by 35 m dimensions and four 48 m towers:
https://www.fourviere.org/en/discover/notre-dame-de-fourviere/basilica-2/
The forecourt steps, three-arch portico and eastern apse follow its exterior
photographs. The octagonal masonry towers and their finials use the mapped
tower stations. The neighbouring Marian chapel is a separate building.
"""
import math

import numpy as np

from frchurches import _ring_section


_NAVE_EAVE = 26.55
_NAVE_RIDGE = 33.2
_LANDING_INSET = .07


class _Exterior:
    """Emit masonry in the basilica's local east/north axes."""

    def __init__(self, mesh, plan, looks):
        import buildings as b

        self.mesh = mesh
        self.origin = np.asarray(plan.origin, dtype=float)
        self.east = -np.asarray(plan.west, dtype=float)
        self.north = np.asarray(plan.north, dtype=float)
        self.stone = looks[b.custom_look(b.STONE, (.98, .96, .89))]
        self.trim = looks[b.custom_look(b.STONE, (1., .99, .94))]
        self.plinth = looks[b.custom_look(b.STONE, (.83, .80, .72))]
        self.granite = looks[b.custom_look(b.STONE, (.62, .66, .67))]
        self.dark = looks[b.custom_look(b.STONE, (.27, .25, .22))]
        self.glass = looks[b.custom_look('bne_fr_house_glass', (.28, .35, .41))]
        self.wood = looks[b.custom_look('bne_fr_house_wood', (.31, .27, .23))]
        self.roof = looks[b.custom_look(b.ROOF_SLATE_DARK, (.98, .98, 1.))]
        self.copper = looks[b.custom_look(b.ROOF_METAL, (.44, .63, .55))]
        self.bronze = looks[b.custom_look('bne_fr_house_metal', (.32, .38, .32))]

    def xy(self, point):
        x, y = point
        return self.origin + x*self.east + y*self.north

    def local(self, point):
        delta = np.asarray(point, dtype=float) - self.origin
        return np.column_stack((delta @ self.east, delta @ self.north))

    def face(self, points, mat, repeat=2.5):
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = points[:3]
        dx, dy, dz = bx-ax, by-ay, bz-az
        nx, ny, nz = cx-ax, cy-ay, cz-az
        normal = (abs(dy*nz-dz*ny), abs(dz*nx-dx*nz), abs(dx*ny-dy*nx))
        u, v = ((1, 2), (0, 2), (0, 1))[normal.index(max(normal))]
        ox, oy = self.origin
        ex, ey = self.east
        nx, ny = self.north
        verts = [(ox+x*ex+y*nx, oy+x*ey+y*ny, z) for x, y, z in points]
        uv = [(p[u]/repeat, p[v]/repeat) for p in points]
        for i in range(1, len(points)-1):
            self.mesh.tri(verts[0], verts[i], verts[i+1], uv[0], uv[i], uv[i+1], mat)

    def box(self, x, y, hx, hy, bottom, top, mat, along=(1., 0.)):
        import buildings as b

        axis = along[0]*self.east + along[1]*self.north
        b._box_tiled(self.mesh, self.xy((x, y)), axis, hx, hy, bottom, top, mat, b.SIDING_UV_M)

    def ring(self, lower, bottom, upper, top, mat, repeat=2.5):
        _ring_section(self.mesh, np.asarray([self.xy(p) for p in lower]), bottom,
                      np.asarray([self.xy(p) for p in upper]), top, mat, repeat)

    def cap(self, corners, z, mat):
        # Used for convex sections.
        self.face([(*p, z) for p in corners], mat)

    def arch(self, centre, along, half, sill, spring, rise, mat, *, trim=.16, depth=.07, lite=False):
        """An arched panel, with the exposed archivolt and recessed infill."""
        t = np.linspace(0., math.pi, 5 if lite else 9)
        u, v = along
        x, y = centre

        def at(p, z, outward):
            return x+u*p+v*outward, y+v*p-u*outward, z

        inner = [(half*math.cos(a), spring+rise*math.sin(a)) for a in t]
        fill = [(-half, sill), (half, sill), *inner]
        self.face([at(p, z, depth) for p, z in fill], mat)
        if trim <= 0.:
            return
        outer = [((half+trim)*math.cos(a), spring+(rise+trim)*math.sin(a)) for a in t]
        for j, ((p, z), (q, w)) in enumerate(zip(inner, inner[1:])):
            a, b = outer[j], outer[j+1]
            self.face([at(q, w, depth+.13), at(p, z, depth+.13),
                       at(*a, depth+.13), at(*b, depth+.13)], self.trim)
            self.face([at(p, z, depth), at(q, w, depth),
                       at(q, w, depth+.13), at(p, z, depth+.13)], self.plinth)
        for side in (-1., 1.):
            p, q = sorted((side*half, side*(half+trim)))
            self.face([at(p, sill, depth+.13), at(q, sill, depth+.13),
                       at(q, spring, depth+.13), at(p, spring, depth+.13)], self.trim)
        self.face([at(-half-trim, sill-.09, depth+.14), at(half+trim, sill-.09, depth+.14),
                   at(half+trim, sill+.02, depth+.14), at(-half-trim, sill+.02, depth+.14)], self.trim)


# An octagon with the long face aligned to the sides of the church.
_OCTAGON = np.array([(math.cos(t), math.sin(t)) for t in np.arange(8)*math.pi/4+math.pi/8])/math.cos(math.pi/8)


def _tower(ex, centre, bottom, ground, height, *, lite, collision):
    shaft = (
        (bottom, 4.63), (ground+.32, 4.63), (ground+.48, 4.76), (ground+.91, 4.76),
        (ground+1.30, 4.42), (ground+5.42, 4.35), (ground+5.50, 4.50), (ground+6.20, 4.50),
        (ground+6.38, 4.19), (ground+height-12., 4.04),
        (ground+height-11.85, 4.23), (ground+height-11.30, 4.23),
        (ground+height-10.98, 3.89), (ground+height-2.65, 3.89),
        (ground+height-2.39, 4.16), (ground+height-1.87, 4.46), (ground+height-.68, 4.52),
    )
    if lite or collision:
        shaft = tuple(shaft[n] for n in (0, 5, 8, 9, 12, 13, 15, 16))
    for index, ((z, radius), (top, above)) in enumerate(zip(shaft, shaft[1:])):
        material = ex.plinth if index == 0 else ex.trim if radius > 4.20 else ex.stone
        ex.ring(centre + radius*_OCTAGON, z, centre + above*_OCTAGON, top, material)
    top = ground + height
    outline = centre + 4.52*_OCTAGON
    ex.cap(outline, top-.68, ex.trim)
    if not collision:
        for p, q in zip(outline, np.roll(outline, -1, axis=0)):
            tangent = q-p
            length = float(np.linalg.norm(tangent))
            axis = tangent/length
            outward = np.array((axis[1], -axis[0]))
            for fraction in ((.22, .77) if lite else (.10, .397, .694)):
                x, y = p + fraction*tangent - .10*outward
                ex.box(x, y, .106*length, .25, top-.72, top, ex.trim, axis)
            if not lite:
                for fraction in (.12, .40, .68, .94):
                    x, y = p+fraction*tangent-.26*outward
                    ex.box(x, y, .12, .32, top-2.34, top-1.65, ex.trim, axis)
        gallery = centre + 3.89*_OCTAGON
        for p, q in zip(gallery, np.roll(gallery, -1, axis=0)):
            axis = (q-p)/np.linalg.norm(q-p)
            middle = .5*(p+q)
            ex.arch(middle, axis, .85, top-10.12, top-4.48, 1.15,
                    ex.dark, trim=0. if lite else .19, lite=lite)
            if not lite:
                x, y = p
                ex.box(x, y, .19, .22, top-10.58, top-2.66, ex.trim, axis)
                outward = np.array((axis[1], -axis[0]))
                left = middle + .11*outward - .76*axis
                right = middle + .11*outward + .76*axis
                for z in np.linspace(top-9.9, top-4.65, 8):
                    ex.face([(*left, z), (*right, z), (*right, z+.075), (*left, z+.075)], ex.bronze)
        if not lite:
            lower = centre + 4.13*_OCTAGON
            for i, (p, q) in enumerate(zip(lower, np.roll(lower, -1, axis=0))):
                if i % 2 == 0:
                    axis = (q-p)/np.linalg.norm(q-p)
                    x, y = .5*(p+q)
                    side = (axis[1], -axis[0])
                    for level in (9.35, 15.50, 21.35):
                        _oculus(ex, (x, y), axis, side, ground+level)
    # The open crowns carry slim metal finials and crosses.
    if not collision:
        courses = ((-.69, .97), (.18, .82), (1.25, .60), (1.85, .27), (4.22, .12), (4.46, .13))
        for (z, r), (w, s) in zip(courses, courses[1:]):
            ex.ring(centre+r*_OCTAGON, top+z, centre+s*_OCTAGON, top+w, ex.bronze)
        x, y = centre
        ex.box(x, y, .093, .093, top+4.40, top+5.45, ex.bronze)
        ex.box(x, y, .10, .68, top+4.93, top+5.13, ex.bronze)


def _oculus(ex, centre, axis, side, z):
    x, y = centre
    def edge(a, r, depth):
        u = r*math.cos(a)
        return x+u*axis[0]+depth*side[0], y+u*axis[1]+depth*side[1], z+r*math.sin(a)

    samples = np.arange(8)*math.pi/4
    ex.face([edge(a, .44, .14) for a in samples], ex.dark)
    for i, a in enumerate(samples):
        b = samples[(i+1) % len(samples)]
        ex.face([edge(a, .62, .29), edge(b, .62, .29),
                 edge(b, .41, .24), edge(a, .41, .24)], ex.trim)


def _roof(ex, front, east, half, eave, ridge):
    for sign in (-1., 1.):
        surface = [(front, 0., ridge), (east, 0., ridge), (east, sign*half, eave), (front, sign*half, eave)]
        ex.face(surface if sign > 0. else surface[::-1], ex.roof, 2.6)
    ex.face([(east, -half, eave), (east, half, eave), (east, 0., ridge)], ex.stone)


def _nave(ex, front, east, half, floor, ground, *, lite, collision):
    eave, ridge = ground+_NAVE_EAVE, ground+_NAVE_RIDGE
    ex.box((front+east)*.50, 0., (east-front)*.50, half, floor-.30, eave, ex.stone)
    _roof(ex, front, east, half+.19, eave, ridge)
    if collision:
        ex.face([(front, half+.19, eave), (front, -half-.19, eave), (front, 0., ridge)], ex.stone)
        return
    ex.box((front+east)*.50, 0., (east-front)*.50+.16, half+.28, eave-.63, eave-.17, ex.trim)
    ex.box((front+east)*.50, 0., (east-front)*.50-.07, half+.18, ground+13.3, ground+13.64, ex.trim)
    span = (east-front-9.0)/4.
    for sign in (-1., 1.):
        y = sign*half
        axis = (-sign, 0.)
        for i in range(4):
            x = front+4.5+(i+.5)*span
            for dx in ((0.,) if lite else (-1.43, 1.43)):
                ex.arch((x+dx, y), axis, 1.10, ground+14.9, ground+23.40, 1.40,
                        ex.glass, trim=0. if lite else .16, lite=lite)
            if not lite:
                pilaster = x+.5*span-1.05
                ex.box(pilaster, y+sign*.38, .29, .68, floor, ground+25.15, ex.stone)
                ex.box(pilaster, y+sign*.39, .51, .75, ground+24.8, ground+25.43, ex.trim)
                ex.box(pilaster, y+sign*.35, .44, .76, floor, ground+7.6, ex.trim)
                for dx in (-1.28, 1.28):
                    ex.arch((x+dx, y), axis, .50, ground+8.45, ground+10.50, .48, ex.dark,
                            trim=.11, depth=.04)


def _apse(ex, spring, tip, half, floor, ground, *, lite, collision):
    count = 8 if lite or collision else 14
    angles = np.linspace(-math.pi/2, math.pi/2, count+1)
    ellipse = np.column_stack((spring+(tip-spring)*np.cos(angles), half*np.sin(angles)))
    eave = ground+25.70
    ex.ring(ellipse, floor-.34, ellipse, eave, ex.stone)
    if not collision:
        scale = np.array((spring, 0.))
        outer = scale+(ellipse-scale)*1.025
        ex.ring(ellipse, eave-.65, outer, eave-.44, ex.trim)
        ex.ring(outer, eave-.44, outer, eave+.27, ex.trim)
        end = scale+.42*(ellipse-scale)
        for p, q, a, b in zip(outer, outer[1:], end, end[1:]):
            ex.face([(*p, eave+.26), (*q, eave+.26), (*b, eave+4.0), (*a, eave+4.0)], ex.copper)
            ex.face([(*a, eave+4.0), (*b, eave+4.0), (*scale, eave+5.35)], ex.copper)
        for j in range(0, count, 2):
            p, q = ellipse[j:j+2]
            lateral = q-p
            axis = lateral/np.linalg.norm(lateral)
            mid = .50*(p+q)
            ex.arch(mid, axis, .84 if lite else .69, ground+9.2, ground+20.8, 1.29,
                    ex.glass, trim=.18, lite=lite)
            if not lite:
                x, y = p
                ex.box(x, y, .30, .49, floor-.13, ground+23.57, ex.trim, axis)
        # Small oxidized roof figure and its raised staff are readable in silhouette.
        if not lite:
            x = spring+1.1
            z = eave+5.15
            ex.box(x, 0., .33, .33, z, z+.75, ex.copper)
            ex.ring((x, 0.)+.32*_OCTAGON, z+.75, (x, 0.)+.22*_OCTAGON, z+2.66, ex.copper)
            ex.ring((x, 0.)+.20*_OCTAGON, z+2.66, (x, 0.)+.12*_OCTAGON, z+3.0, ex.copper)
            for side in (-1., 1.):
                wing = [(x-.14, 0., z+2.29), (x-.21, side*.79, z+2.93), (x-.28, side*.51, z+1.64)]
                ex.face(wing, ex.copper)
                ex.face(wing[::-1], ex.copper)
            ex.box(x, .36, .054, .054, z+1.78, z+3.87, ex.bronze)
    else:
        for p, q in zip(ellipse, ellipse[1:]):
            ex.face([(*p, eave), (*q, eave), (spring, 0., eave+5.35)], ex.roof)


def _arcade(ex, front, half, ground, *, lite, collision):
    x = front-2.64
    floor = ground+4.55
    landing_half = (3.68-_LANDING_INSET)*.5
    ex.box(x+_LANDING_INSET+landing_half, 0., landing_half, half*1.03, ground-.10, floor, ex.plinth)
    top, spring, rise = ground+21.35, ground+16.35, 3.02
    spacing = half*.61
    arch_half = spacing*.43
    limits = (-spacing*1.50, -spacing*.50, spacing*.50, spacing*1.50)
    for i, centre in enumerate((-spacing, 0., spacing)):
        steps = np.linspace(-arch_half, arch_half, 5 if lite or collision else 11)
        edge = [(y+centre, spring+rise*math.sqrt(max(0., 1.-(y/arch_half)**2))) for y in steps]
        edge = [(limits[i], spring), *edge, (limits[i+1], spring)]
        for (a, q), (b, r) in zip(edge, edge[1:]):
            ex.face([(x, b, r), (x, a, q), (x, a, top), (x, b, top)], ex.stone)
            ex.face([(x, a, q), (x, b, r), (front+.05, b, r), (front+.05, a, q)], ex.plinth)
            if not collision:
                ex.face([(x-.18, b, r), (x-.18, a, q), (x-.18, a, q+.36), (x-.18, b, r+.36)], ex.trim)
    for y in limits:
        centre = np.array((x+.24, y))
        ex.box(*centre, .62, .60, floor, floor+.74, ex.plinth)
        ex.ring(centre+.49*_OCTAGON, floor+.74, centre+.35*_OCTAGON, spring-.48, ex.granite)
        ex.box(*centre, .69, .60, spring-.48, spring+.03, ex.trim)
    ex.box(x+1.01, 0., 1.18, half*.94, top-.13, top+.41, ex.trim)
    if collision:
        return
    for y, width in ((-spacing, 1.19), (0., 1.22), (spacing, 1.19)):
        ex.arch((front, y), (0., -1.), width, floor+.09, floor+4.68, 1.13, ex.wood, trim=.24, lite=lite)
    for y in np.linspace(-half*.72, half*.72, 7 if lite else 9):
        ex.arch((front, y), (0., -1.), .68, ground+22.48, ground+24.37, .73,
                ex.dark, trim=0. if lite else .12, lite=lite)
    eave, ridge = ground+_NAVE_EAVE, ground+_NAVE_RIDGE
    ex.box(front-.11, 0., .46, half*.97, eave-1.18, eave-.84, ex.trim)
    ex.box(front-.10, 0., .52, half*1.01, eave-.10, eave+.28, ex.trim)
    ex.face([(front-.19, half, eave), (front-.19, -half, eave), (front-.19, 0., ridge)], ex.stone)
    for sign in (-1., 1.):
        y = sign*half
        points = [(front-.32, y, eave+.24), (front-.32, y, eave+.76),
                  (front-.32, 0., ridge+.62), (front-.32, 0., ridge+.03)]
        ex.face(points if sign < 0. else points[::-1], ex.trim)
    if not lite:
        for y in np.linspace(-half*.77, half*.77, 11):
            summit = ridge-1.93-3.65*abs(y)/half
            ex.arch((front-.19, y), (0., -1.), .36, eave+.65, summit-.78, .49,
                    ex.plinth, trim=.095, depth=.10, lite=True)
    ex.box(front-.29, 0., .15, .14, ridge+.41, ridge+2.09, ex.trim)
    ex.box(front-.29, 0., .13, .54, ridge+1.52, ridge+1.79, ex.trim)


def _steps(ex, front, toe, half, ground, *, lite, collision):
    # Paired stair flights frame the doorway to the lower church.
    back = front+_LANDING_INSET
    run = back-toe
    rise = 4.55
    if collision:
        for y in (-.5*(half+1.69), .5*(half+1.69)):
            a, b = y-.5*(half-1.69), y+.5*(half-1.69)
            ex.face([(toe, a, ground), (back, a, ground+rise),
                     (back, b, ground+rise), (toe, b, ground)], ex.plinth)
        return
    n = 12 if lite else 23
    for side in (-1., 1.):
        y = side*.5*(half+1.69)
        for step in range(n):
            # Individual treads are closed prisms with a steady rise.
            at = toe+run*(step+.5)/n
            z = ground+rise*(step+1)/n
            ex.box(at, y, .50*run/n, .50*(half-1.69), ground-.08, z, ex.plinth)
        if not lite:
            skin = side*(half+.02)
            edge = [(toe-.03, skin, ground+.10), (toe-.03, skin, ground+.32),
                    (back, skin, ground+rise+.44), (back, skin, ground+rise+.11)]
            ex.face(edge if side > 0. else edge[::-1], ex.trim)
    porch = front-.49
    ex.box(porch-1.15, 0., 1.15, 1.68, ground-.18, ground+3.25, ex.plinth)
    ex.arch((porch-2.30, 0.), (0., -1.), .76, ground+.13, ground+1.88, .61,
            ex.dark, trim=.16, lite=lite)
    ex.face([(porch-2.32, 1.67, ground+3.24), (porch-2.32, -1.67, ground+3.24),
             (porch-2.32, 0., ground+4.02)], ex.trim)
    ex.box(porch-2.17, 0., .26, .26, ground+3.77, ground+4.23, ex.trim)


def draw(mesh, spec, gmin, gmax, looks, *, lite=False, collision=False):
    """Append the complete site landmark using the fit selected from its mapped body."""
    import buildings as b

    plan = spec.fr_fourviere
    if plan is None:
        return False
    ex = _Exterior(mesh, plan, looks)
    local = ex.local(spec.ring)
    ring = local
    if b._area2(ring) < 0.:
        ring = ring[::-1]
    faces = b.triangulate(ring)
    if len(faces) < len(ring)-2:
        return False
    towers = ex.local([p[:2] for p in plan.towers])
    facade = float(towers[:2, 0].mean()) + 2.0
    half = float(np.ptp(towers[:2, 1]))*.5-2.38
    toe, apse_tip = float(ring[:, 0].max())-86.0, float(ring[:, 0].max())
    east = apse_tip-13.10
    ground = b.base_z(spec, gmin, gmax)
    if spec.gring is not None and len(spec.gring) == len(ring):
        # The entrance is level with the uphill forecourt. A nave corner on
        # higher terrain must not float the steps above that terrace.
        entrance = local[:, 0] <= local[:, 0].min()+8.
        ground = float(np.median(np.asarray(spec.gring)[entrance]))
    bottom = gmin-(b.FOUNDATION_M if collision else b.SKIRT_LITE_M if lite else b.SKIRT_M)
    floor = ground+4.55
    ex.ring(ring, bottom, ring, floor, ex.plinth)
    for face in faces:
        ex.cap(ring[face], floor, ex.plinth)
    _nave(ex, facade, east, half, floor, ground, lite=lite, collision=collision)
    _apse(ex, east, apse_tip, half-.43, floor, ground, lite=lite, collision=collision)
    for centre, tower in zip(towers, plan.towers):
        # Centre heights describe the overall tower near platform grade. On
        # the downhill side the plinth adds the remaining height above grade.
        _tower(ex, centre, bottom, ground, float(tower[2])-2.5, lite=lite, collision=collision)
    _arcade(ex, facade, half, ground, lite=lite, collision=collision)
    _steps(ex, facade-2.64, toe, half*1.03, ground, lite=lite, collision=collision)
    return True

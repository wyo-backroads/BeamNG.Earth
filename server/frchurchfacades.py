"""Church joinery and close-range masonry on the native building mesh."""
from dataclasses import dataclass, replace
import math

import numpy as np

import dmath
import fast
from polygon import contains_points


MASONRY_GAP_M = .08
BUTTRESS_DEPTH_M = .42
CATHEDRAL_BUTTRESS_DEPTH_M = .54


@dataclass(frozen=True)
class Detail:
    """Use existing building material tokens for a close-range church wall."""
    kind: str
    ground: float | None
    panel: tuple
    framing: tuple
    plinth: tuple | None = None
    dressed: bool = False
    pointed: bool = False
    depth: float = .20
    relief: str = ''


def _arch(centre, half, sill, spring, rise, pointed):
    arch = [(centre+half*x, spring+rise*dmath.sqrt(1.-(abs(x) if pointed else x*x)))
            for x in (-1., -.52, 0., .52, 1.)]
    return [(centre-half, sill), (centre+half, sill), *reversed(arch)]


def _wall_surface(mesh, at, boundary, holes, material, depth, z0, tile, *, reverse=False):
    """Triangulate the whole face so each recess has a continuous boundary."""
    import buildings as b

    ring = np.asarray(boundary, np.float64)
    if holes:
        fast.require(177, 'triangulate_holes')
        points, triangles = fast._ef.triangulate_holes(ring, [np.asarray(h, np.float64) for h in holes])
    else:
        points, triangles = ring, b.triangulate(ring)
    if not len(triangles):
        return False
    if holes:
        face = points[triangles]
        dx = face[:, 1, :] - face[:, 0, :]
        dy = face[:, 2, :] - face[:, 0, :]
        covered = np.abs(dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]).sum()
        expected = abs(b._area2(ring)) - sum(abs(b._area2(np.asarray(h))) for h in holes)
        if expected <= 0. or not math.isclose(covered, expected, rel_tol=1e-7, abs_tol=1e-6):
            return False
    if reverse:
        triangles = triangles[:, ::-1]
    vertices = [at(x, z, depth) for x, z in points]
    uv = [(x/tile, (z-z0)/tile) for x, z in points]
    for a, c, d in triangles.tolist():
        mesh.tri(vertices[a], vertices[c], vertices[d], uv[a], uv[c], uv[d], material)
    return True


def _raised_member(mesh, at, x0, x1, low, high, depth, forward, slope, material, tile):
    """A small closed bar or sloping blade, entirely within its recess."""
    if x1-x0 <= .005 or high-low <= .005:
        return
    if forward <= slope+.006:
        return
    y0, y1 = depth-forward, depth-forward+slope
    side = ((low, y0), (high, y1), (high, depth))
    if not slope:
        side += ((low, depth),)
    n = len(side)
    points = [at(x, z, y) for x in (x0, x1) for z, y in side]
    uv = ((0., 0.), ((x1-x0)/tile, 0.), ((x1-x0)/tile, (high-low)/tile), (0., (high-low)/tile))
    for i in range(n):
        j = (i+1) % n
        mesh.quad(points[i], points[i+n], points[j+n], points[j], *uv, material)
    if n == 3:
        mesh.tri(*points[:3], *uv[:3], material)
        mesh.tri(points[3], points[5], points[4], *uv[:3], material)
    else:
        mesh.quad(*points[:4], *uv, material)
        mesh.quad(points[4], points[7], points[6], points[5], *uv, material)


def _joinery(mesh, at, rim, depth, shade, detail, tile):
    """Fit the wood, glazing or louvres behind the dressed stone reveal."""
    kind = detail.kind if detail else ''
    if kind == 'open_belfry':
        return
    left, sill = rim[0]
    right, _ = rim[1]
    centre, crown = rim[4]
    spring = rim[2][1]
    width, height = right-left, spring-sill
    _wall_surface(mesh, at, rim, (), detail.panel if detail else shade, depth, sill, tile)
    relief = min(.056, depth*.4)
    # Closed fittings end at the same plane as the backing.
    back = depth
    if kind == 'belfry':
        carved = detail.relief and depth >= .14
        blade_relief = min(.14, depth*.72) if carved else relief
        fractions = (.11, .265, .42, .575, .73, .885) if carved else (.18, .40, .62, .84)
        for f in fractions:
            z = sill+f*height
            blade = min(.043, height*(.057 if carved else .068))
            _raised_member(mesh, at, left+.01, right-.01, z-blade, z+blade,
                           back, blade_relief, blade_relief*.58, detail.framing, tile)
    elif kind == 'door':
        seam = min(.023, width*.06)
        _raised_member(mesh, at, centre-seam, centre+seam, sill+.013, crown-.09,
                       back, relief*.66, 0., detail.framing, tile)
        handle = min(.044, width*.12)
        for offset in (-2.7, 2.7):
            x = centre+offset*handle
            z = sill+.57*height
            _raised_member(mesh, at, x-handle*.49, x+handle*.49, z-.055, z+.055,
                           back, relief, 0., detail.framing, tile)
    elif kind == 'window':
        mullion = min(.048, width*.09)
        carved = detail.relief and depth >= .14
        mullion_relief = min(.10, depth*.58) if carved else relief
        _raised_member(mesh, at, centre-mullion, centre+mullion, sill+.01, crown-.065,
                       back, mullion_relief, 0., detail.framing, tile)
        if detail.dressed or carved:
            fractions = (.42, .73) if carved and width >= .64 else (.58,)
            for f in fractions:
                z = sill+f*height
                if carved:
                    # The crossing is under the deeper mullion, making a single bar sufficient.
                    _raised_member(mesh, at, left+.014, right-.014, z-.023, z+.023,
                                   back, mullion_relief*.65, 0., detail.framing, tile)
                else:
                    for a, b in ((left+.014, centre-mullion-.005), (centre+mullion+.005, right-.014)):
                        _raised_member(mesh, at, a, b, z-.027, z+.027,
                                       back, relief*.74, 0., detail.framing, tile)


def _stone_inlays(length, top, ground, openings, detail, trim):
    """A masonry base and exposed ashlar courses, kept inside each wall face."""
    inlays = []
    if not detail or ground is None or length < 1.1:
        return inlays
    margin = .085

    def rectangle(a, b, low, high, material):
        if b-a > .13 and min(top(a), top(b)) > high+.10:
            inlays.append(([(a, low), (b, low), (b, high), (a, high)], material))

    if detail.plinth:
        # Door recesses intersect the base course; end it against the jambs.
        start = margin
        lo, hi = ground-.23, ground+.38
        for cut in sorted(openings, key=lambda outline: outline[0][0]):
            if cut[0][1] > hi+.03:
                continue
            rectangle(start, cut[0][0]-.026, lo, hi, detail.plinth)
            start = max(start, cut[1][0]+.026)
        rectangle(start, length-margin, lo, hi, detail.plinth)
    if detail.dressed and length >= 4.5:
        for sign in (1., -1.):
            for step in range(2):
                z = ground+.56+.53*step
                width = .38 if step % 2 == 0 else .27
                a, b = (margin, width) if sign > 0. else (length-width, length-margin)
                if all(b < h[0][0]-.02 or a > h[1][0]+.02 for h in openings):
                    rectangle(a, b, z, z+.46, trim)
    return inlays


def _bounds(outline):
    xs, zs = zip(*outline)
    return min(xs), max(xs), min(zs), max(zs)


def _clear(bounds, occupied, gap=.025):
    left, right, low, high = bounds
    return all(right+gap < a or b+gap < left or high+gap < c or d+gap < low for a, b, c, d in occupied)


def _mouldings(openings, length, top, base):
    """Fit a dressing around an actual opening, with space for its full stone border."""
    bounds = [_bounds(outline) for outline, _, _ in openings]
    outer = []
    for i, (outline, depth, joinery) in enumerate(openings):
        dressing = None
        if joinery and joinery.relief and depth >= .105:
            left, sill = outline[0]
            right = outline[1][0]
            centre, crown = outline[4]
            spring = outline[2][1]
            half = (right-left)*.5
            margin = min(half*.36, .20 if joinery.kind == 'door' else .125)
            candidate = _arch(centre, half+margin, sill-margin*.43, spring,
                              crown-spring+margin*.74, joinery.pointed)
            b0, b1, lo, hi = _bounds(candidate)
            if (b0 > .06 and b1 < length-.06 and lo > base+.02
                    and min(top(b0), top(b1), top(centre)) > hi+.075
                    and _clear((b0, b1, lo, hi), bounds[:i]+bounds[i+1:])):
                dressing = candidate
                bounds[i] = (b0, b1, lo, hi)
        outer.append(dressing)
    return outer


def _ring_course(mesh, at, outer, inner, outside, inside, material, tile):
    """Build a stone slope between two face rings at different depths."""
    front = [at(x, z, outside) for x, z in outer]
    back = [at(x, z, inside) for x, z in inner]
    for i, (x, z) in enumerate(outer):
        j = (i+1) % len(outer)
        u, v = outer[j]
        ra, rb = inner[i], inner[j]
        run = math.hypot(u-x, v-z)/tile
        v0 = math.hypot(inside-outside, math.hypot(ra[0]-x, ra[1]-z))/tile
        v1 = math.hypot(inside-outside, math.hypot(rb[0]-u, rb[1]-v))/tile
        mesh.quad(front[i], front[j], back[j], back[i],
                  (0., 0.), (run, 0.), (run, v1), (0., v0), material)


def _central_glazing(length, top, light, occupied, valid_inset):
    """Fit a central rose or arch between the other openings and below the roof."""
    ground = light.ground
    height = min(top(0.), top(length)) - ground
    centre = length * .5
    rose = light.kind == 'rose'
    aspect = 1. if rose else 1.45
    cathedral = light.relief == 'cathedral'
    width = min(length * (.56 if cathedral else .42), height * .44 / aspect, 11. if cathedral else 5.4)
    desired = ground + height * .66
    margin = min(.50, max(.23, height * .027))

    for share in (1., .85, .72, .61, .52, .44, .37, .31):
        half = width * share / 2.
        if half < .39:
            break
        left, right = centre - half, centre + half
        depth = light.depth if valid_inset(left, right, light.depth) else .062
        if depth == .062 and not valid_inset(left, right, depth):
            continue
        rise = 2. * half * aspect
        cursor = ground + max(1.6, height * .28)
        upper = min(top(v) for v in np.linspace(left, right, 5)) - margin
        spans = [(low - margin, high + margin) for a, b, low, high in occupied
                 if right + margin > a and left - margin < b]
        fits = []
        for lo, hi in sorted([*spans, (upper, upper)]):
            ceiling = min(lo, upper)
            if ceiling - cursor >= rise:
                fits.append(float(np.clip(desired, cursor + rise / 2., ceiling - rise / 2.)))
            cursor = max(cursor, hi)
        if fits:
            z = min(fits, key=lambda value: abs(value - desired))
            if rose:
                angles = [k * math.tau / 12. + offset for k in range(12) for offset in (-.034, .034)]
                outline = [(centre + half * dmath.cos(angle), z + half * dmath.sin(angle)) for angle in angles]
            else:
                outline = _arch(centre, half, z - rise * .5, z + rise * .19, rise * .31, light.pointed)
            return outline, depth
    return None


def _rose_glazing(mesh, at, outline, depth, light, tile):
    """Fill the recessed circle with a continuous stone ring and twelve panes."""
    outer = np.asarray(outline)
    centre = outer.mean(axis=0)
    rim = centre + (outer - centre) * .84
    hub = centre + (outer - centre) * .19
    _ring_course(mesh, at, outer, rim, 0., depth, light.framing, tile)
    uv = ((0., 0.), (.2, 0.), (.2, .2), (0., .2))
    for i in range(len(rim)):
        j = (i + 1) % len(rim)
        material = light.panel if i % 2 else light.framing
        mesh.quad(at(*hub[i], depth), at(*rim[i], depth), at(*rim[j], depth), at(*hub[j], depth), *uv, material)
    _wall_surface(mesh, at, hub, (), light.framing, depth, centre[1], tile)


def _buttresses(length, top, base, detail, openings, clear):
    """Choose up to two clear piers between dressed openings on a nave wall."""
    if (not detail or detail.relief not in ('nave', 'cathedral') or length < 9.
            or detail.ground is None or base > detail.ground-.35 or len(openings) < 2):
        return []
    ground = detail.ground
    eave = min(top(.10), top(length-.10))
    height = eave-ground
    if height < 5.:
        return []

    apertures = sorted(_bounds(opening) for opening in openings)
    gaps = [(right[0]-left[1], (right[0]+left[1])*.5) for left, right in zip(apertures, apertures[1:])]
    foot, shoulder = base+.15, ground+height*.34
    high = min(eave-.74, ground+height*.70)
    depth = CATHEDRAL_BUTTRESS_DEPTH_M if detail.relief == 'cathedral' else BUTTRESS_DEPTH_M
    piers = []
    for width, x in sorted(gaps, reverse=True):
        left, right = x-.39, x+.39
        if (width >= 1.42 and min(top(left), top(x), top(right)) > high+.055
                and _clear((left, right, foot, high), apertures, MASONRY_GAP_M)
                and clear(left, right, depth)):
            outline = [(left, foot), (right, foot), (right, shoulder-.12), (x+.24, shoulder),
                       (x+.24, high), (x-.24, high), (x-.24, shoulder), (left, shoulder-.12)]
            piers.append((outline, depth))
            if len(piers) == 2:
                break
    return piers


def _projection_clear(p, tangent, footprint, left, right, depth):
    """Reject the pier if its padded envelope meets another edge of the mapped shell."""
    tx, ty = tangent
    xy = np.asarray(footprint)-p
    a = np.column_stack((xy[:, 0]*tx + xy[:, 1]*ty, xy[:, 0]*ty - xy[:, 1]*tx))
    b = np.roll(a, -1, axis=0)
    lo = np.array((left-.10, .004))   # ignore the host wall at depth zero
    hi = np.array((right+.10, depth+.12))
    spans = ((np.maximum(a, b) >= lo) & (np.minimum(a, b) <= hi)).all(axis=1)
    if not spans.any():
        return True
    # The box axes test the segment bounds. Its normal checks any diagonal that clears the corners.
    segment = b[spans]-a[spans]
    normal = np.column_stack((segment[:, 1], -segment[:, 0]))
    distance = np.abs(np.sum(normal*(a[spans]-(lo+hi)*.5), axis=1))
    radius = np.sum(np.abs(normal)*((hi-lo)*.5), axis=1)
    return not (distance <= radius).any()


def _facade_inlays(length, top, detail, openings, inlays, valid_inset):
    """Cut relief into mapped wall planes, leaving their original exterior and clearance intact."""
    if not detail or not detail.relief or not openings or length < 1.55:
        return ()
    occupied = [_bounds(outline) for outline in openings]
    occupied += [_bounds(outline) for outline, _ in inlays]
    carved = []

    def place(outline):
        left, right, low, high = _bounds(outline)
        if (left >= .08 and right <= length-.08 and high-low > .065 and right-left > .16
                and min(top(left), top(right), top((left+right)*.5)) > high+.055
                and _clear((left, right, low, high), occupied) and valid_inset(left, right, .102)):
            carved.append(outline)
            occupied.append((left, right, low, high))

    def rect(left, right, low, high):
        place([(left, low), (right, low), (right, high), (left, high)])

    x0, x1 = .10, length-.10
    eave = min(top(x0), top(x1))
    ground = detail.ground
    if ground is None:
        if openings:
            sill = min(_bounds(opening)[2] for opening in openings)
            rect(x0, x1, sill-.25, sill-.10)
        return carved

    height = eave-ground
    if height < 3.1:
        return carved
    rect(x0, x1, eave-.48, eave-.30)
    if detail.relief in ('fort', 'estate') and height >= 5.:
        rect(x0, x1, ground+.52, ground+.69)

    # The jambs and corner blocks are cut into the wall's own skin.
    for l, r, sill, crown in [b for b in occupied if b[2] <= ground+.11 and b[3] > ground+1.1][:1]:
        rect(l-.29, l-.07, ground+.16, crown-.36)
        rect(r+.07, r+.29, ground+.16, crown-.36)
    if detail.dressed and length >= 4.1 and height >= 4.2:
        z = ground+1.72
        rect(x0, x0+.37, z, z+.38)
        rect(x1-.37, x1, z, z+.38)

    return carved


def _carved_course(mesh, at, outline, material, shade, z0, tile):
    """A shaded bevel around the face of a stone course within the mapped wall."""
    points = np.asarray(outline, np.float64)
    centre = points.mean(0)
    rim = centre+(points-centre)*np.array((.90, .81))
    _ring_course(mesh, at, outline, rim.tolist(), 0., .055, shade, tile)
    _wall_surface(mesh, at, rim, (), material, .055, z0, tile)


def _raised_buttress(mesh, at, outline, depth, stone, trim, z0, tile):
    """Close a stepped pier, with its back embedded just inside the host wall."""
    centre = (outline[0][0]+outline[1][0])*.5
    bevel = (.035, .035, -.05, -.06, -.15, -.15, -.06, -.05)
    face = [(centre+(x-centre)*.86, z+dz) for (x, z), dz in zip(outline, bevel)]
    rear = .014
    _ring_course(mesh, at, outline, face, rear, -depth, trim, tile)
    _wall_surface(mesh, at, face, (), stone, -depth, z0, tile)
    _wall_surface(mesh, at, outline, (), stone, rear, z0, tile, reverse=True)


def wall(mesh, p, q, base, roof, masonry, trim, shade, footprint, windows=(), ridge=None, *, detail=None, breaks=(),
         central_glass=None):
    """Build a footprint-fitted wall. Openings can override its detail or role as a sixth value."""
    from buildings import SIDING_UV_M

    delta = q-p
    length = math.hypot(*delta)
    if length <= .02:
        return
    tangent = delta/length
    inward = np.array([-tangent[1], tangent[0]])
    ground = detail.ground if detail else None
    px, py = map(float, p)
    tx, ty = map(float, tangent)
    nx, ny = -ty, tx

    def at(x, z, inset=0.):
        return px + x*tx + inset*nx, py + x*ty + inset*ny, z

    def top(x):
        return roof(p+x*tangent)

    def valid_inset(left, right, depth):
        samples = p+np.linspace(left, right, 5)[:, None]*tangent
        return contains_points(footprint, samples+depth*inward).all()

    def clear_projection(left, right, depth):
        return valid_inset(left, right, .102) and _projection_clear(p, tangent, footprint, left, right, depth)

    openings = []
    bounds = []
    gap = MASONRY_GAP_M
    for opening in windows:
        centre, width, sill, spring, rise = opening[:5]
        half = width/2
        left, right = centre-half, centre+half
        crown = spring+rise
        if left <= 0. or right >= length or sill <= base or min(top(left), top(right)) < crown+.12:
            continue
        if any(left < b+gap and right > a-gap and sill < high+gap and crown > low-gap
               for a, b, low, high in bounds):
            continue
        joinery = opening[5] if len(opening) == 6 else detail
        if isinstance(joinery, str):
            joinery = replace(detail, kind=joinery) if detail else None
        depth = joinery.depth if joinery else .062
        if not valid_inset(left, right, depth-.0001):
            depth = .062
            if not valid_inset(left, right, depth):
                continue
        outline = _arch(centre, half, sill, spring, rise, joinery.pointed if joinery else True)
        openings.append((outline, depth, joinery))
        bounds.append((left, right, sill, crown))

    rose = None
    if central_glass is not None:
        fitted = _central_glazing(length, top, central_glass, bounds, valid_inset)
        if fitted:
            if central_glass.kind == 'rose':
                rose = fitted
            else:
                openings.append((*fitted, central_glass))
    dressings = _mouldings(openings, length, top, base) if detail and detail.relief else [None]*len(openings)
    dressings = [d if d is not None and valid_inset(d[0][0], d[1][0], .08) else None for d in dressings]
    apertures = [d or h for d, (h, _, _) in zip(dressings, openings)]
    if rose:
        apertures.append(rose[0])
    piers = _buttresses(length, top, base, detail, apertures, clear_projection)
    inlays = _stone_inlays(length, top, ground, apertures, detail, trim)
    carved = _facade_inlays(length, top, detail, apertures, inlays, valid_inset)
    boundary = [(0., base), (length, base), (length, top(length))]
    stations = set(breaks)
    if ridge is not None:
        stations.add(ridge)
    boundary.extend((x, top(x)) for x in sorted(stations, reverse=True) if 1e-5 < x < length-1e-5)
    boundary.append((0., top(0.)))
    tile = SIDING_UV_M
    wall_z = ground if ground is not None else base
    holes = apertures + [h for h, _ in inlays] + list(carved)
    if not _wall_surface(mesh, at, boundary, holes, masonry, 0., wall_z, tile):
        _wall_surface(mesh, at, boundary, (), masonry, 0., wall_z, tile)
        return
    for outline, material in inlays:
        _wall_surface(mesh, at, outline, (), material, 0., wall_z, tile)
    for outline in carved:
        _carved_course(mesh, at, outline, trim, detail.plinth or masonry, wall_z, tile)
    for outline, depth in piers:
        _raised_buttress(mesh, at, outline, depth, masonry, trim, wall_z, tile)
    if rose:
        _rose_glazing(mesh, at, *rose, central_glass, tile)

    for dressing, (outline, depth, joinery) in zip(dressings, openings):
        left, sill = outline[0]
        right, _ = outline[1]
        centre, crown = outline[4]
        spring = outline[2][1]
        plain = joinery is None or joinery.kind == 'open_belfry'
        bevel = 0. if plain else min(.132, (right-left)*.115)
        back_sill = sill if joinery and joinery.kind == 'door' else sill+bevel*.61
        rim = _arch(centre, (right-left)/2-bevel, back_sill, spring, crown-spring-bevel*.72,
                    joinery.pointed if joinery else True)
        start = 0.
        if dressing is not None:
            start = min(.075, depth*.46)
            if joinery.kind == 'door':
                ledge = [((x+u)*.50, (z+v)*.50) for (x,z), (u,v) in zip(dressing, outline)]
                _ring_course(mesh, at, dressing, ledge, 0., start*.35, trim, tile)
                _ring_course(mesh, at, ledge, outline, start*.35, start, joinery.plinth or masonry, tile)
            else:
                _ring_course(mesh, at, dressing, outline, 0., start, trim, tile)
        _ring_course(mesh, at, outline, rim, start, depth, trim, tile)
        _joinery(mesh, at, rim, depth, shade, joinery, tile)

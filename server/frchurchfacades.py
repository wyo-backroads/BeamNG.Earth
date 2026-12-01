"""Recessed church joinery and dressed masonry on the native building mesh."""
from dataclasses import dataclass, replace
import math

import numpy as np

import dmath
import fast
from polygon import contains_points


MASONRY_GAP_M = .08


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


def _arch(centre, half, sill, spring, rise, pointed):
    arch = [(centre+half*x, spring+rise*dmath.sqrt(1.-(abs(x) if pointed else x*x)))
            for x in (-1., -.52, 0., .52, 1.)]
    return [(centre-half, sill), (centre+half, sill), *reversed(arch)]


def _wall_surface(mesh, at, boundary, holes, material, depth, z0, tile):
    """Triangulate the whole face so each recess has a continuous boundary."""
    import buildings as b

    ring = np.asarray(boundary, np.float64)
    if holes:
        fast.require(177, 'triangulate_holes')
        points, triangles = fast._ef.triangulate_holes(ring, [np.asarray(h, np.float64) for h in holes])
    else:
        points, triangles = ring, b.triangulate(ring)
    vertices = [at(x, z, depth) for x, z in points]
    uv = [(x/tile, (z-z0)/tile) for x, z in points]
    for a, c, d in triangles.tolist():
        mesh.tri(vertices[a], vertices[c], vertices[d], uv[a], uv[c], uv[d], material)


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
        for f in (.18, .40, .62, .84):
            z = sill+f*height
            blade = min(.043, height*.068)
            _raised_member(mesh, at, left+.01, right-.01, z-blade, z+blade,
                           back, relief, relief*.60, detail.framing, tile)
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
        _raised_member(mesh, at, centre-mullion, centre+mullion, sill+.01, crown-.065,
                       back, relief, 0., detail.framing, tile)
        if detail.dressed:
            z = sill+.58*height
            for a, b in ((left+.014, centre-mullion-.005), (centre+mullion+.005, right-.014)):
                _raised_member(mesh, at, a, b, z-.027, z+.027, back, relief*.74, 0., detail.framing, tile)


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


def wall(mesh, p, q, base, roof, masonry, trim, shade, footprint, windows=(), ridge=None, *, detail=None):
    """Build a footprint-fitted wall. Openings can override its detail or role as a sixth value."""
    from buildings import SIDING_UV_M

    delta = q-p
    length = math.hypot(*delta)
    if length <= .02:
        return
    tangent = delta/length
    inward = np.array([-tangent[1], tangent[0]])
    ground = detail.ground if detail else None

    def at(x, z, inset=0.):
        a = p+x*tangent+inset*inward
        return float(a[0]), float(a[1]), z

    def top(x):
        return roof(p+x*tangent)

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
        samples = np.linspace(left, right, 5)
        inner = p+samples[:, None]*tangent
        if not contains_points(footprint, inner+(depth-.0001)*inward).all():
            depth = .062
            if not contains_points(footprint, inner+depth*inward).all():
                continue
        outline = _arch(centre, half, sill, spring, rise, joinery.pointed if joinery else True)
        openings.append((outline, depth, joinery))
        bounds.append((left, right, sill, crown))

    apertures = [h for h, _, _ in openings]
    inlays = _stone_inlays(length, top, ground, apertures, detail, trim)
    boundary = [(0., base), (length, base), (length, top(length))]
    if ridge is not None and 1e-5 < ridge < length-1e-5:
        boundary.append((ridge, top(ridge)))
    boundary.append((0., top(0.)))
    tile = SIDING_UV_M
    wall_z = ground if ground is not None else base
    holes = apertures + [h for h, _ in inlays]
    _wall_surface(mesh, at, boundary, holes, masonry, 0., wall_z, tile)
    for outline, material in inlays:
        _wall_surface(mesh, at, outline, (), material, 0., wall_z, tile)

    for outline, depth, joinery in openings:
        left, sill = outline[0]
        right, _ = outline[1]
        centre, crown = outline[4]
        spring = outline[2][1]
        plain = joinery is None or joinery.kind == 'open_belfry'
        bevel = 0. if plain else min(.132, (right-left)*.115)
        back_sill = sill if joinery and joinery.kind == 'door' else sill+bevel*.61
        rim = _arch(centre, (right-left)/2-bevel, back_sill, spring, crown-spring-bevel*.72,
                    joinery.pointed if joinery else True)
        for i, (x, z) in enumerate(outline):
            j = (i+1) % len(outline)
            u, v = outline[j]
            ra, rb = rim[i], rim[j]
            run = math.hypot(u-x, v-z)/tile
            v0 = math.hypot(depth, math.hypot(ra[0]-x, ra[1]-z))/tile
            v1 = math.hypot(depth, math.hypot(rb[0]-u, rb[1]-v))/tile
            mesh.quad(at(x, z), at(u, v), at(*rb, depth), at(*ra, depth),
                      (0., 0.), (run, 0.), (run, v1), (0., v0), trim)
        _joinery(mesh, at, rim, depth, shade, joinery, tile)

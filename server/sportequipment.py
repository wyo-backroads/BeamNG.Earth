"""Field equipment in local metres, with the mouth of each goal facing +X."""

import math

import numpy as np

from signmesh import Mesh


WHITE, METAL, ORANGE, YELLOW, RED, DARK, ROPE, DARK_ROPE, INK = range(9)
MATERIALS = (
    'bne_steel_white', 'bne_fr_play_steel', 'bne_steel_orange', 'bne_steel_yellow',
    'bne_fr_play_red', 'bne_fr_play_rubber', 'bne_fr_fence_mat_white',
    'bne_fr_fence_mat_anthracite', 'bne_sign_black',
)
NON_COLLIDING = frozenset(MATERIALS[i] for i in (ROPE, DARK_ROPE, INK))
_RIGID = np.array([name not in NON_COLLIDING for name in MATERIALS])


def _tube(mesh, start, stop, radius, mat, sides=8):
    """A closed round post or bar, including its end caps."""
    a, b = np.asarray(start, float), np.asarray(stop, float)
    axis = b - a
    length = np.linalg.norm(axis)
    if length < 1.e-6:
        return
    axis /= length
    up = (0., 0., 1.) if abs(axis[2]) < .9 else (1., 0., 0.)
    along = np.cross(up, axis)
    along /= np.linalg.norm(along)
    across = np.cross(axis, along)
    angle = np.arange(sides) * (2. * math.pi / sides)
    ring = radius * (np.cos(angle)[:, None] * along + np.sin(angle)[:, None] * across)
    lower, upper = a + ring, b + ring
    for i in range(sides):
        j = (i + 1) % sides
        mesh.face(mat, (lower[i], lower[j], upper[j], upper[i]))
    mesh.face(mat, lower[::-1])
    mesh.face(mat, upper)


def _net(mesh, bottom, top, mat, *, spacing=.25, stroke=.014):
    """Open, two-sided cord ribbons across a quadrilateral net panel."""
    a, b = np.asarray(bottom, float)
    c, d = np.asarray(top, float)
    across = max(np.linalg.norm(b - a), np.linalg.norm(d - c))
    height = max(np.linalg.norm(c - a), np.linalg.norm(d - b))
    if min(across, height) < 1.e-6:
        return

    def band(p0, p1, q0, q1):
        points = (p0, p1, q1, q0)
        mesh.face(mat, points)
        mesh.face(mat, points[::-1])

    for f in np.linspace(0., 1., math.ceil(across / spacing) + 1):
        low, high = np.clip([f - stroke / (2. * across), f + stroke / (2. * across)], 0., 1.)
        band(a + low * (b - a), a + high * (b - a), c + low * (d - c), c + high * (d - c))
    for f in np.linspace(0., 1., math.ceil(height / spacing) + 1):
        low, high = np.clip([f - stroke / (2. * height), f + stroke / (2. * height)], 0., 1.)
        band(a + low * (c - a), a + high * (c - a), b + low * (d - b), b + high * (d - b))


def _goal(mesh, floor, width, *, kind):
    width = float(np.clip(width, 1.5, 8.0))
    height = 2.0 + .44 * float(np.clip((width - 5.) / 2.32, 0., 1.))
    height = {'field_hockey_goal': 2.14, 'lacrosse_goal': 1.83}.get(kind, height)
    depth = float(np.clip(width * .28, .65, 2.0))
    radius = .049 if width <= 5. else .06
    half = width / 2. + radius
    z1, z2, b1, b2 = floor(((0., -half), (0., half), (-depth, -half), (-depth, half)))
    high = max(z1, z2) + height + radius
    a, b = (0., -half, z1 - .07), (0., half, z2 - .07)
    c, d = (0., -half, high), (0., half, high)
    if kind == 'handball_goal':
        for start, stop in ((a, c), (b, d), (c, d)):
            points = np.linspace(start, stop, math.ceil(np.linalg.norm(np.subtract(stop, start)) / .2) + 1)
            for i, (p, q) in enumerate(zip(points[:-1], points[1:])):
                _tube(mesh, p, q, radius, WHITE if i % 2 else RED, sides=4)
    else:
        for start, stop in ((a, c), (b, d), (c, d)):
            _tube(mesh, start, stop, radius, WHITE)

    rear_l, rear_r = (-depth, -half, b1 + .04), (-depth, half, b2 + .04)
    roof_l, roof_r = (-min(depth * .5, .85), -half, high), (-min(depth * .5, .85), half, high)
    for edge, p, q in ((c, roof_l, rear_l), (d, roof_r, rear_r)):
        _tube(mesh, edge, p, .022, WHITE)
        _tube(mesh, p, q, .022, WHITE)
    _net(mesh, (rear_l, rear_r), (roof_l, roof_r), ROPE, spacing=.32)
    _net(mesh, (roof_l, roof_r), (c, d), ROPE, spacing=.32)
    _net(mesh, (a, rear_l), (c, roof_l), ROPE, spacing=.27)
    _net(mesh, (rear_r, b), (roof_r, d), ROPE, spacing=.27)


def _court_net(mesh, floor, width, *, height, sag, volleyball=False):
    width = float(np.clip(width, 3., 24.))
    end = width / 2.
    z0, z1 = floor(((0., -end), (0., end)))
    h = np.maximum(z0, z1) + height
    for y, z in ((-end, z0), (end, z1)):
        _tube(mesh, (0., y, z - .08), (0., y, h + .025), .045, METAL if volleyball else DARK)

    y = np.linspace(-end, end, 9)
    top = np.column_stack((np.zeros_like(y), y, h - sag * (1. - (y / end) ** 2)))
    low = top[:, 2] - 1. if volleyball else np.linspace(z0, z1, len(y)) + .07
    bottom = np.column_stack((np.zeros_like(y), y, low))
    for i in range(len(y) - 1):
        a, b = top[i:i + 2]
        _net(mesh, bottom[i:i + 2], (a, b), DARK_ROPE, spacing=.20)
        _tube(mesh, a, b, .022, ROPE, sides=4)
    if volleyball:
        for p, q in zip(bottom[:-1], bottom[1:]):
            _tube(mesh, p, q, .015, ROPE, sides=4)


def _basket(mesh, floor, width):
    half = float(np.clip(width, 1.2, 2.0)) / 2.
    pole_x = -1.70
    bottom, = floor(((pole_x, 0.),))
    mesh.box(METAL, (pole_x, 0., (3.61 + bottom - .1) / 2.), (.075, .075, (3.71 - bottom) / 2.))
    _tube(mesh, (pole_x, 0., 3.61), (-.06, 0., 3.61), .049, METAL)
    _tube(mesh, (pole_x, 0., 2.84), (-.28, 0., 3.58), .035, METAL)
    mesh.box(WHITE, (-.026, 0., 3.425), (.026, half, .525))

    for a, b in (((.004, -.295, 3.06), (.004, .295, 3.06)),
                 ((.004, -.295, 3.51), (.004, .295, 3.51)),
                 ((.004, -.295, 3.06), (.004, -.295, 3.51)),
                 ((.004, .295, 3.06), (.004, .295, 3.51))):
        _tube(mesh, a, b, .017, INK, sides=4)

    _tube(mesh, (0., 0., 3.05), (.16, 0., 3.05), .024, ORANGE)
    theta = np.arange(24) * (2. * math.pi / 24.)
    radial = np.c_[np.cos(theta), np.sin(theta), np.zeros_like(theta)]
    centre = np.array([.375, 0., 3.05])
    # One connected torus avoids the seams and end caps of a ring made of separate rods.
    ring = [centre + (.2286 + .013 * math.cos(t)) * radial + (0., 0., .013 * math.sin(t))
            for t in np.arange(8) * (2. * math.pi / 8.)]
    for low, high in zip(ring, ring[1:] + ring[:1]):
        for i, j in zip(range(24), np.roll(np.arange(24), -1)):
            mesh.face(ORANGE, (low[i], low[j], high[j], high[i]))

    lips = centre + .225 * radial[::2] - (0., 0., .015)
    ends = centre + .12 * radial[1::2] - (0., 0., .42)
    for i, lip in enumerate(lips):
        for tip in (ends[i], ends[i - 1]):
            _tube(mesh, lip, tip, .007, ROPE, sides=4)
    for i, end in enumerate(ends):
        _tube(mesh, end, ends[i - 1], .007, ROPE, sides=4)


def _football(mesh, floor, width):
    half = float(np.clip(width, 4.5, 8.0)) / 2.
    x = -2.10
    z, = floor(((x, 0.),))
    curve = np.array([(x, 0., z - .10), (x, 0., 1.93), (-1.90, 0., 2.54),
                      (-1.43, 0., 2.93), (-.72, 0., 3.05), (0., 0., 3.05)])
    for a, b in zip(curve[:-1], curve[1:]):
        _tube(mesh, a, b, .095, YELLOW, sides=10)
    _tube(mesh, (x, 0., z), (x, 0., max(z + .1, 1.68)), .19, DARK, sides=10)
    _tube(mesh, (0., -half, 3.05), (0., half, 3.05), .058, YELLOW)
    for y in (-half, half):
        _tube(mesh, (0., y, 3.05), (0., y, 9.14), .044, YELLOW)


def _rugby(mesh, floor, width):
    half = float(np.clip(width, 4.5, 7.)) / 2.
    z0, z1 = floor(((0., -half), (0., half)))
    h = max(z0, z1) + 3.
    for y, z in ((-half, z0), (half, z1)):
        _tube(mesh, (0., y, z - .09), (0., y, h + 4.6), .07, WHITE)
        _tube(mesh, (0., y, z), (0., y, z + 1.7), .145, DARK)
    _tube(mesh, (0., -half, h), (0., half, h), .065, WHITE)


def _backstop(mesh, floor, width):
    width = float(np.clip(width, 5., 17.))
    xy = np.array([(1.9, -.5 * width), (0., -.25 * width), (0., .25 * width), (1.9, .5 * width)])
    base = np.c_[xy, floor(xy)]
    top = base + np.array([0., 0., 3.75])
    for a, b in zip(base, top):
        _tube(mesh, a - (0., 0., .08), b, .036, METAL)
    for i in range(len(base) - 1):
        _net(mesh, base[i:i + 2], top[i:i + 2], DARK_ROPE, spacing=.23)
        _tube(mesh, top[i], top[i + 1], .020, METAL)


def build(items, transform, ground, origin, *, collider_boxes=None):
    """Return `(positions, triangles, uvs, materials, triangle_materials)` or None.

    Items supply `kind, x, y` and optional `yaw` (radians from +X) and `width`.
    `transform` maps the field's local Nx2 points into world XY. `ground` samples
    absolute world heights at those points. A fixture samples its feet, then its
    crossbars and other rigid parts are built on one level at those positions.
    If supplied, collider_boxes receives each rigid fixture's bounds in world XY and Z.
    """
    built = Mesh()
    default_width = {'soccer_goal': 7.32, 'futsal_goal': 3., 'handball_goal': 3., 'field_hockey_goal': 3.66,
                     'lacrosse_goal': 1.83, 'tennis_net': 12.8, 'padel_net': 10., 'pickleball_net': 6.7,
                     'volleyball_net': 9.5, 'basketball_hoop': 1.8, 'football_goalpost': 5.64,
                     'rugby_goalpost': 5.6, 'baseball_backstop': 13.}
    net_heights = {'tennis_net': (1.07, .156), 'padel_net': (.92, .04), 'pickleball_net': (.914, .050),
                   'volleyball_net': (2.43, .075)}
    fixtures = {'basketball_hoop': _basket, 'football_goalpost': _football, 'rugby_goalpost': _rugby,
                'baseball_backstop': _backstop}
    origin = np.asarray(origin, float)
    for item in items:
        kind = item['kind']
        if kind not in default_width:
            continue
        x, y = float(item['x']), float(item['y'])
        yaw, width = float(item.get('yaw', 0.)), float(item.get('width') or default_width[kind])
        if not np.isfinite((x, y, width, yaw)).all():
            continue
        c, s = math.cos(yaw), math.sin(yaw)
        axes = np.array([[c, s], [-s, c]])

        def world(xy):
            return np.asarray(transform(np.asarray(xy, float) @ axes + (x, y)), float)

        level = float(np.asarray(ground(world(((0., 0.),)))).reshape(-1)[0])
        if not math.isfinite(level):
            continue

        def floor(xy):
            sampled = np.broadcast_to(np.asarray(ground(world(xy)), float), (len(xy),))
            return np.where(np.isfinite(sampled), np.clip(sampled - level, -1.5, 1.5), 0.)

        m = Mesh()
        if kind in net_heights:
            height, sag = net_heights[kind]
            _court_net(m, floor, width, height=height, sag=sag, volleyball=kind == 'volleyball_net')
        elif kind in fixtures:
            fixtures[kind](m, floor, width)
        else:
            _goal(m, floor, width, kind=kind)

        v = np.asarray(m.p, float)
        offset = len(built.p)
        positions = np.column_stack((world(v[:, :2]), v[:, 2] + level))
        faces = np.asarray(m.t, np.int64)
        if collider_boxes is not None:
            rigid = positions[faces[_RIGID[np.asarray(m.tm, np.int64)]].ravel()]
            if len(rigid):
                # A small margin covers the collider's lattice-breaking vertex adjustment.
                collider_boxes.append(np.round(np.r_[rigid.min(0) - .01, rigid.max(0) + .01], 3).tolist())
        built.p.extend(positions - origin)
        built.t.extend(faces + offset)
        built.tm.extend(m.tm)
        built.uv.extend(m.uv)
    if not built.t:
        return None
    return np.asarray(built.p), np.asarray(built.t), np.asarray(built.uv), list(MATERIALS), np.asarray(built.tm)


def collision(mesh):
    """The lean cdae collision tuple, containing the rigid equipment pieces."""
    if mesh is None:
        return None
    vertices, faces, _, names, face_materials = mesh
    keep = np.array([material not in NON_COLLIDING for material in names], bool)[face_materials]
    if not keep.any():
        return None
    faces = faces[keep]
    use, remapped = np.unique(faces.ravel(), return_inverse=True)
    return vertices[use], remapped.reshape(-1, 3), face_materials[keep]


def write(path, collision_path, mesh):
    """Keep the drawn equipment resident and let only its rigid collider stream near the car."""
    import cdae

    positions, faces, uvs, materials, ids = mesh
    cdae.write(path, positions, faces, uvs=uvs, material=materials, tri_materials=ids,
               object_name='sports', close=False, split_drawn=True)
    rigid = collision(mesh)
    if rigid is not None:
        positions, faces, ids = rigid
        cdae.write(collision_path, positions, faces, material=materials, tri_materials=ids,
                   close=False, collision_only=True)
    return rigid is not None
